"""
plan_utils.py — 无状态纯函数，从 PlanAgent 提取。
所有函数不依赖 self，可独立测试和复用。
"""
import copy
import json
import logging
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..tools.dataset_resolution_semantics import (
    check_physical_quantity_closure,
    infer_product_families,
)

logger = logging.getLogger(__name__)

# idea 层 prompt 用不到的 base_dataset 字段。剔除依据是全仓库无任何读取点（profiler
# 自己的类型探测不算下游消费），因此删掉它们不改变任何判断，只减少 prompt 体积。
# 这份上下文进 idea 生成、成熟化 revision/acceptance，以及经 _evidence_context 进
# Socratic 树的每次调用（实测单次会话约 470 次携带），所以单字段的体积会被放大。
#
# 只列零消费者。执行层字段（data_path / geometry / crs / time_range）和画像增量字段
# （profiled_statistics / profile_quality / portrait_summary_text）暂不剔除：它们
# grep 上也少有消费点，但模型是否在隐式使用无法靠静态检查确认，分开一轮验证。
DATASET_CONTEXT_DROP_TOP_LEVEL = ("local_arrow_unavailable_fields",)
DATASET_CONTEXT_DROP_DESCRIPTION = ("local_arrow_unavailable_fields",)
DATASET_CONTEXT_DROP_RASTER = (
    "first_band_count",
    # 仅 dataset_profiler_agent:650 的类型探测读取，下游 prompt 不需要。
    "band_data_types",
    "first_band_data_types",
)
# sample_properties / sample_runtime_properties 不整块删除：它们混装了 GEE runtime
# dump 和数据集的实质说明。实测 system:footprint 一项就占 4050 字符（坐标环），而
# SoilGrids 的 sample_properties.description（"Bulk density in cg/cm3 at 6 standard
# depths..."）是 data_grounding 判断用得上的语义。所以按键剔除 runtime 噪声，保留说明性字段。
DATASET_CONTEXT_DROP_SAMPLE_PROPERTY_KEYS = (
    "system:footprint",
    "system:index",
    "system:asset_size",
    "system:time_start",
    "system:time_end",
    "xsize",
    "ysize",
    "width",
    "height",
    "dtype",
    "declared_feature_dtype",
    "nodata",
    "num_bands",
)
DATASET_CONTEXT_SAMPLE_PROPERTY_FIELDS = (
    "sample_properties",
    "sample_runtime_properties",
)
# vector_content 不剔除 property_semantics_hint / property_keys：静态检查显示它们没有
# 代码消费者，但内容是向量属性的语义说明（如 "fatality_c: 事件报告的死亡人数"），
# data_grounding 的 target_observability 子标准正需要它来判断属性能否支撑主张。零代码消费
# 不等于零模型消费。
DATASET_CONTEXT_DROP_VECTOR: Tuple[str, ...] = ()
DATASET_CONTEXT_DROP_GEE_ASSET = ("thumbnail",)


def _drop_keys(payload: Any, keys: Tuple[str, ...]) -> None:
    if isinstance(payload, dict):
        for key in keys:
            payload.pop(key, None)


def build_idea_dataset_context(dataset_info: Dict[str, Any]) -> Dict[str, Any]:
    """构造 idea 层 prompt 使用的 base_dataset 视图。

    IdeaGenerationAgent 与 IdeaMaturationAgent 共用这一份实现：两者此前是逐字节相同的
    副本，任何一侧单独修改都会让 idea 生成与成熟化看到不同的数据集事实。
    """
    base_dataset = dataset_info.get("base_dataset", {}) if isinstance(dataset_info, dict) else {}
    if not isinstance(base_dataset, dict):
        return {"base_dataset": {}}
    sanitized = copy.deepcopy(base_dataset)
    _drop_keys(sanitized, DATASET_CONTEXT_DROP_TOP_LEVEL)
    data_description = sanitized.get("data_description")
    if isinstance(data_description, dict):
        _drop_keys(data_description, DATASET_CONTEXT_DROP_DESCRIPTION)
        raster_content = data_description.get("raster_content")
        _drop_keys(raster_content, DATASET_CONTEXT_DROP_RASTER)
        if isinstance(raster_content, dict):
            for field in DATASET_CONTEXT_SAMPLE_PROPERTY_FIELDS:
                _drop_keys(
                    raster_content.get(field),
                    DATASET_CONTEXT_DROP_SAMPLE_PROPERTY_KEYS,
                )
                # 只剩噪声键时整个字段就没有信息量了。
                if raster_content.get(field) == {}:
                    raster_content.pop(field, None)
        _drop_keys(data_description.get("vector_content"), DATASET_CONTEXT_DROP_VECTOR)
        _drop_keys(data_description.get("gee_asset"), DATASET_CONTEXT_DROP_GEE_ASSET)
        sanitized["data_description"] = data_description
    return {"base_dataset": sanitized}


# =====================================================================
# Capability Family Summary — 工具族摘要生成
# =====================================================================

# 用于详细规划 prompt 的人类可读标签
_TASK_TYPE_LABELS: Dict[str, str] = {
    "spatial_regression": "Spatial regression models",
    "spatial_autocorrelation": "Spatial autocorrelation analysis",
    "raster_band_math": "Raster band algebra and index computation",
    "raster_resample": "Raster resampling and regridding",
    "raster_clip": "Raster clipping and subsetting",
    "raster_reproject": "Raster reprojection",
    "raster_mosaic": "Raster mosaicking",
    "raster_io": "Raster read/write operations",
    "temporal_aggregation": "Time-series aggregation and resampling",
    "zonal_statistics": "Zonal statistics extraction",
    "spatial_join": "Spatial join and merge operations",
    "overlay_analysis": "Vector/raster overlay analysis",
    "point_interpolation": "Point data interpolation",
    "geometry_operation": "Geometry manipulation and measurement",
    "buffer_analysis": "Buffer and proximity analysis",
    "network_analysis": "Network and graph analysis",
    "catalog_search": "Data catalog discovery and access",
    "crs_transform": "Coordinate reference system transformation",
    "data_format_conversion": "Data format conversion",
    "data_quality_check": "Data quality and consistency checks",
    "dem_analysis": "Digital elevation model analysis",
    "visualization": "Map and chart rendering",
    "statistical_analysis": "Traditional statistical tests",
    "clustering": "Clustering and segmentation",
    "data_preprocessing": "Data preprocessing and normalization",
    "hydrology": "Hydrological analysis",
    "spectral_index": "Spectral index computation",
    "data_simulation": "Spatial data simulation",
    "general": "General-purpose geospatial utilities",
}

# 对 idea 生成阶段最重要的分析族（排除纯 I/O 和元数据操作族）
_ANALYSIS_RELEVANT_TASK_TYPES = frozenset({
    "spatial_regression",
    "spatial_autocorrelation",
    "raster_band_math",
    "raster_resample",
    "temporal_aggregation",
    "zonal_statistics",
    "spatial_join",
    "overlay_analysis",
    "point_interpolation",
    "buffer_analysis",
    "network_analysis",
    "dem_analysis",
    "statistical_analysis",
    "clustering",
    "data_preprocessing",
    "hydrology",
    "spectral_index",
    "data_simulation",
    "visualization",
})


def _load_capability_entries(cap_index_path: str) -> List[Dict[str, Any]]:
    """
    加载 geo_capability_index.json，返回 entry 列表。
    失败时返回空列表并记录警告。内部公用函数。
    """
    path = Path(cap_index_path)
    if not path.is_absolute():
        path = Path(os.getcwd()) / path

    if not path.exists():
        logger.warning("capability index not found at %s; skipping", path)
        return []

    try:
        with path.open("r", encoding="utf-8") as f:
            entries = json.load(f)
        return entries if isinstance(entries, list) else []
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("failed to load capability index: %s", exc)
        return []


def _aggregate_capability_entries(
    entries: List[Dict[str, Any]],
) -> Tuple[Dict[str, int], Dict[str, set]]:
    """
    按 task_type 聚合 entries，只保留分析相关族。
    返回 (type_counts, type_pkgs)。内部公用函数。
    """
    type_pkgs: Dict[str, set] = defaultdict(set)
    type_counts: Dict[str, int] = defaultdict(int)
    for entry in entries:
        tt = str(entry.get("task_type", "")).strip()
        if not tt or tt not in _ANALYSIS_RELEVANT_TASK_TYPES:
            continue
        type_counts[tt] += 1
        pkg = str(entry.get("package", "")).split("==")[0].split(">=")[0].strip().lower()
        if pkg:
            type_pkgs[tt].add(pkg)
    return dict(type_counts), dict(type_pkgs)


def build_capability_family_index(cap_index_path: str) -> Dict[str, List[str]]:
    """
    从 geo_capability_index.json 中按 task_type 聚合，返回结构化能力索引。

    返回值：{task_type: [pkg1, pkg2, ...]} ，只含分析相关族。
    可供程序化 reachability 判断使用（不依赖 LLM 自述）。
    失败时返回空字典。
    """
    entries = _load_capability_entries(cap_index_path)
    if not entries:
        return {}
    type_counts, type_pkgs = _aggregate_capability_entries(entries)
    return {tt: sorted(type_pkgs.get(tt, set())) for tt in type_counts}


def build_capability_family_summary(cap_index_path: str) -> str:
    """
    从 geo_capability_index.json 中按 task_type 聚合，输出紧凑的工具族摘要。

    只保留与分析相关的族（排除 catalog_search、crs_transform 等纯 I/O 操作），
    避免 prompt 过长。返回空字符串表示加载失败或无可用工具。
    """
    entries = _load_capability_entries(cap_index_path)
    if not entries:
        return ""

    type_counts, type_pkgs = _aggregate_capability_entries(entries)
    if not type_counts:
        return ""

    # 按能力条目数降序排列
    sorted_types = sorted(type_counts.keys(), key=lambda t: type_counts[t], reverse=True)

    lines = ["Available Analysis Toolkit (verified local capabilities):"]
    for tt in sorted_types:
        label = _TASK_TYPE_LABELS.get(tt, tt.replace("_", " ").title())
        pkgs = sorted(type_pkgs.get(tt, set()))
        pkg_str = ", ".join(pkgs) if pkgs else "built-in"
        lines.append(f"  - {tt}: {label} ({pkg_str}) — {type_counts[tt]} functions")

    # 附加通用基础设施包（不在索引中但确定可用）
    lines.append("")
    lines.append(
        "Also available as general infrastructure (not indexed above): "
        "numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, h5py, fiona, gdal"
    )

    return "\n".join(lines)


# ── 类常量 ──────────────────────────────────────────────────────────────
FUZZY_REQUIREMENT_PATTERNS = (
    r"\bor similar\b",
    r"\bor equivalent\b",
    r"\bor other\b",
    r"\bor proxy\b",
)

NOTES_FUZZY_SENTENCE_PATTERNS = (
    r"acceptable alternatives include[^.]*\.",
    r"alternatives include[^.]*\.",
    r"or other spatially continuous[^.]*\.",
)


# ── 文本归一化 ──────────────────────────────────────────────────────────

def normalize_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    normalized = value.strip().lower()
    normalized = re.sub(r"[_\-/]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def clean_requirement_name_text(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip())
    if not text:
        return ""
    for pattern in FUZZY_REQUIREMENT_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    text = re.sub(r"\(\s*[,;:/-]?\s*\)", "", text)
    text = re.sub(r"\(\s*or [^)]+\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"\s+([,;)])", r"\1", text)
    return text.strip(" ,;-")


def clean_requirement_notes_text(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip())
    if not text:
        return ""
    for pattern in NOTES_FUZZY_SENTENCE_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


# ── 分辨率差检测 ─────────────────────────────────────────────────────────

# 将常见分辨率描述字符串归一化为米（无法解析返回 None）
_RESOLUTION_UNIT_TO_METERS: Dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "km": 1000.0,
    "kilometer": 1000.0,
    "kilometers": 1000.0,
}


def _parse_spatial_resolution_meters(value: Any) -> Optional[float]:
    """
    把 spatial_resolution 字符串解析为米数。
    支持 "30m", "9km", "0.5km", "500 m" 等格式。
    无法解析时返回 None。
    """
    text = str(value or "").strip().lower()
    if not text:
        return None
    # 匹配数字 + 可选空格 + 单位
    m = re.match(r"^([\d.]+)\s*(m|meter|meters|km|kilometer|kilometers)\b", text)
    if not m:
        return None
    try:
        val = float(m.group(1))
        unit = m.group(2)
        return val * _RESOLUTION_UNIT_TO_METERS[unit]
    except (ValueError, KeyError):
        return None


def detect_resolution_gap(
    datasets: List[Dict[str, Any]],
    threshold_ratio: float = 10.0,
) -> List[Dict[str, Any]]:
    """
    检测 required_datasets 列表中空间分辨率差异超过 threshold_ratio 倍的数据集对。

    返回需要桥接的记录列表，每条记录包含：
    {
        "dataset_a": str,  # 分辨率更细的数据集名称
        "dataset_b": str,  # 分辨率更粗的数据集名称
        "res_a_m": float,  # dataset_a 分辨率（米）
        "res_b_m": float,  # dataset_b 分辨率（米）
        "ratio": float,    # 粗 / 细的倍数
    }

    无法解析分辨率的数据集被跳过（不产生误报）。
    """
    parsed: List[Tuple[str, float]] = []
    for ds in datasets if isinstance(datasets, list) else []:
        if not isinstance(ds, dict):
            continue
        name = str(ds.get("name") or ds.get("id") or "").strip()
        res_m = _parse_spatial_resolution_meters(ds.get("spatial_resolution"))
        if name and res_m is not None:
            parsed.append((name, res_m))

    gaps: List[Dict[str, Any]] = []
    for i in range(len(parsed)):
        for j in range(i + 1, len(parsed)):
            name_a, res_a = parsed[i]
            name_b, res_b = parsed[j]
            if res_a <= res_b:
                fine_name, fine_res, coarse_name, coarse_res = name_a, res_a, name_b, res_b
            else:
                fine_name, fine_res, coarse_name, coarse_res = name_b, res_b, name_a, res_a
            ratio = coarse_res / fine_res if fine_res > 0 else 0.0
            if ratio >= threshold_ratio:
                gaps.append({
                    "dataset_a": fine_name,
                    "dataset_b": coarse_name,
                    "res_a_m": fine_res,
                    "res_b_m": coarse_res,
                    "ratio": ratio,
                })
    return gaps


# ── 外部候选数据集物理域/尺度确定性过滤与能力边界摘要 ──────────────────────

_PHYSICAL_DOMAIN_ALIASES: Dict[str, str] = {
    "marine": "marine",
    "ocean": "marine",
    "oceanic": "marine",
    "offshore": "marine",
    "pelagic": "marine",
    "maritime": "marine",
    "terrestrial": "terrestrial",
    "land": "terrestrial",
    "urban": "urban",
    "city": "urban",
    "municipal": "urban",
    "cryosphere": "cryosphere",
    "glacier": "cryosphere",
    "atmosphere": "atmosphere",
    "atmospheric": "atmosphere",
    "meteorology": "atmosphere",
}

_MARINE_DOMAIN_RE = re.compile(
    r"\b(?:sea[\s_-]surface[\s_-]temperature|ocean(?:ic)?|marine|offshore|pelagic|"
    r"maritime|bathymetr\w*|seafloor|coral|salinity|chlorophyll[\s_-]a|argo|hycom|"
    r"aqualink|sea[\s_-]ice|nsidc-(?:0051|0079|0081|0116))\b",
    re.IGNORECASE,
)
_LAND_ONLY_DOMAIN_RE = re.compile(
    r"\b(?:era5[\s_-]?land|land[\s_-]surface[\s_-]temperature|mod11a[12](?:_\d+)?|myd11a[12](?:_\d+)?|"
    r"soil[\s_-]moisture|soilgrids|soil[\s_-]organic[\s_-]carbon|mcd12[qc]1(?:_\d+)?|"
    r"mod16a2(?:_\d+)?|myd16a2(?:_\d+)?|mod15a2h(?:_\d+)?|mcd15a[23]h(?:_\d+)?|"
    r"mod13[qa]\d(?:_\d+)?|myd13[qa]\d(?:_\d+)?|mod17a\w*|mod44b(?:_\d+)?|"
    r"mcd64a1(?:_\d+)?|mcd43a\d(?:_\d+)?|mtbs|smap|srtm|terrestrial|cropland|rangeland|"
    r"watershed|catchment|leaf[\s_-]area[\s_-]index|evapotranspiration|"
    r"vegetation[\s_-]indic\w*|land[\s_-]cover)\b",
    re.IGNORECASE,
)
_URBAN_MICROSCALE_RE = re.compile(
    r"\b(?:intra[\s_-]urban|urban[\s_-]land[\s_-]use|urban[\s_-]extent|"
    r"formal[\s_-](?:and|vs\.?)[\s_-]informal|informal[\s_-]settlement\w*|"
    r"subdivision\w*|parcel\w*|building[\s_-]footprint\w*|impervious[\s_-]surface\w*|"
    r"street[\s_-]network\w*|openstreetmap|osm)\b",
    re.IGNORECASE,
)
_CRYOSPHERE_DOMAIN_RE = re.compile(
    r"\b(?:cryosphere|ice[\s_-]sheet|ice[\s_-]shelf|glacier\w*|permafrost|"
    r"snow[\s_-]albedo|mod10a1|myd10a1|nsidc-(?:0484|0709))\b",
    re.IGNORECASE,
)
_ATMOSPHERE_DOMAIN_RE = re.compile(
    r"\b(?:atmosphere|atmospheric|merra-?2|m2t[1m]\w*|mod08\w*|myd08\w*|"
    r"mod06\w*|myd06\w*|aerosol\w*|cloud[\s_-]optical|geopotential|ceres|gpm|chirps)\b",
    re.IGNORECASE,
)
_URBAN_MASKED_PRODUCTS_RE = re.compile(r"\b(?:mod16a2|myd16a2)\b", re.IGNORECASE)
_SCALE_TOKEN = re.compile(
    r"(?<![\w./+-])(?P<number>\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*(?P<den>\d+))?"
    r"\s*-?\s*(?P<unit>deg(?:ree)?s?|°|km|kilometers?|m|meters?)(?!\w)", re.I)
_SCALE_CONTEXT = r"(?:spatial resolution|resolution|pixel size|grid spacing|cell size|gsd|SIN grid|grid|pixels?|cells?)"
_METERS_PER_DEGREE = 111000.0


_CANONICAL_CAPABILITY_OBSERVABLES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:vegetation[\s_-]indic\w*|ndvi|evi)\b", re.IGNORECASE), "vegetation_index"),
    (re.compile(r"\b(?:land[\s_-]cover|lulc)\b", re.IGNORECASE), "land_cover"),
    (re.compile(r"\b(?:evapotranspiration|latent[\s_-]heat)\b", re.IGNORECASE), "evapotranspiration"),
    (re.compile(r"\b(?:gross[\s_-]primary[\s_-]product\w*|gpp|npp)\b", re.IGNORECASE), "gross_primary_productivity"),
    (re.compile(r"\b(?:soil[\s_-]moisture)\b", re.IGNORECASE), "soil_moisture"),
    (re.compile(r"\b(?:precipitation|rainfall)\b", re.IGNORECASE), "precipitation"),
    (re.compile(r"\b(?:sea[\s_-]surface[\s_-]temperature|sst)\b", re.IGNORECASE), "sea_surface_temperature"),
    (re.compile(r"\b(?:land[\s_-]surface[\s_-]temperature|lst)\b", re.IGNORECASE), "land_surface_temperature"),
    (re.compile(r"\b(?:temperature[\s_-]anomaly|air[\s_-]temperature)\b", re.IGNORECASE), "temperature"),
    (re.compile(r"\b(?:crop[\s_-]yield|yield)\b", re.IGNORECASE), "crop_yield"),
    (re.compile(r"\b(?:species[\s_-]distribution)\b", re.IGNORECASE), "species_distribution"),
    (re.compile(r"\b(?:elevation|dem|topograph\w*)\b", re.IGNORECASE), "elevation"),
)
_NOISY_OBSERVABLE_TITLE_RE = re.compile(
    r"(?:/|\[deprecated\]|\bv\d{2,3}\b|\b\d+(?:\.\d+)?\s*(?:m|km|day)\b)",
    re.IGNORECASE,
)
_RAW_BAND_OR_ENUM_RE = re.compile(
    r"^(?:b\d+|band_?\d+|sur_refl_\w+|.*_?qa|no_?data|non_residential|open_space|"
    r"atomistic|informal_subdivision|formal_subdivision|housing_project|road_lulc|road)$",
    re.IGNORECASE,
)


def _iter_dataset_containers(payload: Any) -> List[Dict[str, Any]]:
    """Collect distinct dict containers across base_dataset, dataset_portrait, and components."""
    if not isinstance(payload, dict):
        return []
    containers: List[Dict[str, Any]] = []
    seen: set[int] = set()
    queue: List[Dict[str, Any]] = [payload]

    while queue:
        node = queue.pop(0)
        node_id = id(node)
        if node_id in seen:
            continue
        seen.add(node_id)
        containers.append(node)

        for key in (
            "base_dataset",
            "data_description",
            "enriched_data_description",
            "resolved_profile_context",
            "source_description",
            "analysis",
            "stac_metadata_summary",
            "detail",
            "portrait",
            "source_metadata",
        ):
            child = node.get(key)
            if isinstance(child, dict) and id(child) not in seen:
                queue.append(child)

        for list_key in ("dataset_components", "components", "component_portraits"):
            items = node.get(list_key)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and id(item) not in seen:
                        queue.append(item)
    return containers


def _collect_text_fragments(payload: Any, limit: int = 32) -> str:
    """Collect compact text fragments across dataset_portrait, components, and candidate cards."""
    parts: List[str] = []
    seen_texts: set[str] = set()
    text_keys = (
        "dataset_name",
        "name",
        "title",
        "topic",
        "id",
        "domain",
        "physical_domain",
        "observable",
        "product_family",
        "description",
        "keywords",
        "dataset_family",
        "required_roles",
        "short_name",
        "role",
    )

    def _add_value(value: Any) -> None:
        if len(parts) >= limit:
            return
        if isinstance(value, str):
            text = value.strip()[:400]
            if text and text not in seen_texts:
                seen_texts.add(text)
                parts.append(text)
        elif isinstance(value, list):
            for item in value[:8]:
                _add_value(item)

    for container in _iter_dataset_containers(payload):
        for key in text_keys:
            if key in container:
                _add_value(container.get(key))
        if len(parts) >= limit:
            break
    return " ".join(parts)


def infer_dataset_physical_domain(payload: Any) -> str:
    """Infer physical domain (`marine`, `terrestrial`, `urban`, `cryosphere`, `atmosphere`, or ``)."""
    if not isinstance(payload, dict):
        return ""
    for container in _iter_dataset_containers(payload):
        for key in ("physical_domain", "domain"):
            raw = container.get(key)
            if isinstance(raw, str) and raw.strip():
                normalized = _PHYSICAL_DOMAIN_ALIASES.get(raw.strip().casefold())
                if normalized:
                    return normalized

    text = _collect_text_fragments(payload)
    if not text:
        return ""
    has_marine = bool(_MARINE_DOMAIN_RE.search(text))
    has_land = bool(_LAND_ONLY_DOMAIN_RE.search(text))
    has_urban = bool(_URBAN_MICROSCALE_RE.search(text))
    has_cryo = bool(_CRYOSPHERE_DOMAIN_RE.search(text))
    has_atmo = bool(_ATMOSPHERE_DOMAIN_RE.search(text))

    if has_urban and not has_marine:
        return "urban"
    if has_marine and not has_land:
        return "marine"
    if has_land and not has_marine:
        return "terrestrial"
    if has_cryo and not has_land:
        return "cryosphere"
    if has_atmo:
        return "atmosphere"
    return ""


def _parse_any_resolution_meters(value: Any) -> Optional[float]:
    """Parse numeric meters, string `m`/`km` values, degree resolutions, or numeric lists."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    if isinstance(value, list):
        parsed = [_parse_any_resolution_meters(item) for item in value]
        positives = [v for v in parsed if v is not None and v > 0]
        return min(positives) if positives else None
    text = str(value).strip()
    if not text:
        return None
    match = _SCALE_TOKEN.fullmatch(text)
    return _scale_value(match) if match else _text_scale(text)[0]


def _scale_value(match):
    unit = match["unit"].lower()
    den = int(match["den"] or 1)
    if not den or not float(match["number"]):
        return None
    factor = _METERS_PER_DEGREE if unit.startswith(("deg", "°")) else (1000 if unit.startswith("k") else 1)
    return float(match["number"]) / den * factor


def _text_scale(text):
    for match in _SCALE_TOKEN.finditer(text):
        left, right = text[:match.start()], text[match.end():]
        if re.match(r"\s*(?:[NSEW]|north|south|east|west|latitude|longitude)\b", right, re.I):
            continue
        if (re.search(r"\b" + _SCALE_CONTEXT + r"\s*(?:(?:of|is|at|[:=])\s*)?$", left, re.I)
                or re.match(r"[\s-]*" + _SCALE_CONTEXT + r"\b", right, re.I)
                or (match["den"] and re.match(r"\s+daily\b", right, re.I))):
            return _scale_value(match), match.group()
    return None, None


def resolution_evidence(payload):
    """Keep the native value and field alongside any approximate metre conversion."""
    if not isinstance(payload, dict):
        return {}
    containers = [("", payload)] + [(k+".", payload[k]) for k in (
        "detail", "data_description", "enriched_data_description", "resolved_profile_context",
        "source_description", "analysis", "stac_metadata_summary") if isinstance(payload.get(k), dict)]
    for prefix, container in containers:
        for key in ("spatial_resolution_m", "spatial_resolution", "resolution", "gsd"):
            raw = container.get(key)
            value = _parse_any_resolution_meters(raw)
            if value:
                return dict(field=prefix+key, raw=raw, meters=value)
        bands = container.get("bands")
        if isinstance(bands, list):
            evidence = [dict(band=b.get("name"), raw=b.get("gsd"), meters=v)
                        for b in bands if isinstance(b, dict) and (v := _parse_any_resolution_meters(b.get("gsd")))]
            if evidence:
                values = {b["meters"] for b in evidence}
                return dict(field=prefix+"bands", bands=evidence, meters=values.pop() if len(values)==1 else None)
    for prefix, container in containers:
        for key in ("title", "dataset_name", "name", "topic", "description"):
            value, raw = _text_scale(str(container.get(key) or ""))
            if value:
                return dict(field=prefix+key, raw=raw, meters=value)
    return {}


def extract_dataset_resolution_meters(payload: Any) -> Optional[float]:
    return resolution_evidence(payload).get("meters")


def extract_task_resolution_bounds_meters(
    dataset_info: Optional[Dict[str, Any]],
) -> Tuple[Optional[float], Optional[float]]:
    """Return (finest_m, coarsest_m) across the base dataset and any composite components."""
    if not isinstance(dataset_info, dict):
        return None, None
    values: List[float] = []
    for item in _iter_dataset_containers(dataset_info):
        res = extract_dataset_resolution_meters(item)
        if res is not None:
            values.append(res)
    if not values:
        return None, None
    return min(values), max(values)


def _candidate_physical_quantity_text(candidate: Dict[str, Any], queries: List[str]) -> str:
    def labels(value: Any) -> List[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [label for element in value for label in labels(element)]
        if isinstance(value, dict):
            return [
                label
                for key in ("id", "name", "title", "label", "description", "observable")
                for label in labels(value.get(key))
            ]
        return []

    parts: List[str] = []
    normalized_queries = {" ".join(query.casefold().split()) for query in queries}
    for container in _iter_dataset_containers(candidate):
        for field in ("title", "dataset_name", "name", "description", "bands", "physical_variables"):
            parts.extend(labels(container.get(field)))
        for observable in labels(container.get("observable")):
            # Scout cards echo their retrieval query in the top-level observable field.
            if (
                container is candidate
                and "retrieval_axis" in candidate
                and " ".join(observable.casefold().split()) in normalized_queries
            ):
                continue
            parts.append(observable)
    return " | ".join(parts)


def _is_temporal_bridging_timeseries_candidate(candidate: Dict[str, Any]) -> bool:
    """Return True when a non-deprecated candidate supplies multi-date time-series observations."""
    title = str(candidate.get("title") or "").casefold()
    if "[deprecated]" in title:
        return False
    detail = candidate.get("detail") if isinstance(candidate.get("detail"), dict) else {}
    ctype = str(candidate.get("type") or detail.get("type") or "").strip().lower()
    cadence = candidate.get("cadence") or detail.get("cadence")
    if ctype != "image_collection" and not cadence:
        return False
    extent = candidate.get("temporal_extent") or detail.get("temporal_extent")
    if isinstance(extent, list) and len(extent) >= 2:
        s = str(extent[0] or "").strip()[:10]
        e = str(extent[1] or "").strip()[:10]
        if s and e and s == e:
            return False
    return True


def filter_candidate_datasets(
    candidates: Any,
    dataset_info: Optional[Dict[str, Any]],
    *,
    max_scale_ratio: float = 20.0,
    max_urban_resolution_m: float = 1000.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Drop explicit physical-quantity, physical-domain, or spatial-scale conflicts.

    Unknown domains or missing resolutions fail open so incomplete catalog cards
    are not discarded without positive evidence of conflict.
    """
    if not isinstance(candidates, list):
        return [], []

    task_domain = infer_dataset_physical_domain(dataset_info or {})
    task_finest_m, task_coarsest_m = extract_task_resolution_bounds_meters(dataset_info)
    kept: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        reasons: List[str] = []
        cand_domain = infer_dataset_physical_domain(candidate)
        cand_text = _collect_text_fragments(candidate, limit=12)
        cand_res_m = extract_dataset_resolution_meters(candidate)

        queries = [
            candidate[key] for key in ("retrieval_query", "query")
            if isinstance(candidate.get(key), str) and candidate[key].strip()
        ]
        if queries:
            unclosed = check_physical_quantity_closure(
                " | ".join(queries), _candidate_physical_quantity_text(candidate, queries)
            )
            reasons.extend(f"physical_quantity_semantic_unclosed:{quantity}" for quantity in unclosed)

        if task_domain == "marine":
            if cand_domain in {"terrestrial", "urban"} or _LAND_ONLY_DOMAIN_RE.search(cand_text):
                reasons.append("physical_domain_mismatch:marine_task_rejects_land_dataset")
        elif task_domain == "terrestrial":
            if cand_domain == "marine":
                reasons.append("physical_domain_mismatch:terrestrial_task_rejects_marine_dataset")
        elif task_domain == "urban":
            if cand_domain == "marine":
                reasons.append("physical_domain_mismatch:urban_task_rejects_marine_dataset")
            if _URBAN_MASKED_PRODUCTS_RE.search(cand_text):
                reasons.append("physical_domain_mismatch:urban_task_rejects_urban_masked_product")
            if cand_res_m is not None and cand_res_m > max_urban_resolution_m:
                reasons.append(
                    f"spatial_scale_mismatch:urban_resolution_{cand_res_m:g}m_exceeds_{max_urban_resolution_m:g}m"
                )

        if (
            task_finest_m is not None
            and task_coarsest_m is not None
            and cand_res_m is not None
        ):
            ratio_limit = 10.0 if task_finest_m <= 100.0 else max_scale_ratio
            ratio = cand_res_m / task_coarsest_m  # Finer inputs can be aggregated.
            allows_temporal_bridge = (
                task_domain != "urban"
                and cand_res_m > task_coarsest_m
                and cand_res_m <= 30000.0
                and _is_temporal_bridging_timeseries_candidate(candidate)
            )
            if ratio > ratio_limit and not allows_temporal_bridge:
                reasons.append(
                    f"spatial_scale_mismatch:ratio_{ratio:.1f}x_exceeds_{ratio_limit:.1f}x"
                )

        if reasons:
            rejected.append({
                "id": str(candidate.get("id") or ""),
                "title": str(candidate.get("title") or ""),
                "reasons": reasons,
            })
        else:
            kept.append(candidate)

    return kept, rejected


def _format_cadence_summary(cadence: Any) -> str:
    if isinstance(cadence, dict):
        unit = str(cadence.get("unit") or "").strip()
        interval = cadence.get("interval")
        if unit and interval is not None:
            return f"{interval} {unit}".strip()
        return unit
    return str(cadence or "").strip()


def _extract_base_dataset_tokens(dataset_info: Optional[Dict[str, Any]]) -> set[str]:
    """Collect short product codes / catalog IDs belonging to the base dataset itself."""
    tokens: set[str] = set()
    if not isinstance(dataset_info, dict):
        return tokens
    for container in _iter_dataset_containers(dataset_info):
        for key in ("dataset_id", "id", "short_name", "source", "data_path"):
            raw = str(container.get(key) or "").strip()
            if not raw or raw.startswith("COMPOSITE:"):
                continue
            low = raw.casefold()
            tokens.add(low)
            for part in re.split(r"[:/]", low):
                part = part.strip()
                if not part or part in {"nasa_cmr", "gee_official", "gee_community", "gee"}:
                    continue
                tokens.add(part)
                stem = re.sub(r"_\d{3}$", "", part)
                if len(stem) >= 4:
                    tokens.add(stem)
    return tokens


def _is_base_dataset_candidate(candidate: Dict[str, Any], base_tokens: set[str]) -> bool:
    """Return True when a candidate entry duplicates the base dataset rather than external data."""
    axis = str(candidate.get("retrieval_axis") or "").strip()
    axes = [str(a).strip() for a in (candidate.get("retrieval_axes") or []) if str(a).strip()]
    if axis == "base_dataset" and (not axes or set(axes) <= {"base_dataset", "observable_component", "validation_reference"}):
        # 只有显式是底座检索命中（且命中 id/title 匹配底座产品，或完全只有 base_dataset 轴）时才视为底座占位
        if not axes or set(axes) == {"base_dataset"}:
            return True
    if not base_tokens:
        return False
    cand_id = str(candidate.get("id") or "").strip().casefold()
    cand_title = str(candidate.get("title") or "").strip().casefold()
    for tok in base_tokens:
        if len(tok) < 4:
            continue
        if cand_id == tok or cand_id.endswith("/" + tok) or cand_id.startswith(tok + "/"):
            return True
        if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", cand_title):
            return True
    return False


def _normalize_capability_observable(raw_label: Any) -> str:
    """Keep high-level physical variables; drop raw band codes, enum subclasses, and product titles."""
    label = str(raw_label or "").strip()
    if not label or _RAW_BAND_OR_ENUM_RE.match(label):
        return ""
    is_noisy = bool(_NOISY_OBSERVABLE_TITLE_RE.search(label)) or len(label.split()) > 4
    if is_noisy:
        for pattern, canonical in _CANONICAL_CAPABILITY_OBSERVABLES:
            if pattern.search(label):
                return canonical
        return ""
    return label


def build_candidate_capability_summary(
    candidates: Any,
    dataset_info: Optional[Dict[str, Any]],
    *,
    max_observables: int = 24,
) -> Dict[str, Any]:
    """Aggregate filtered external dataset affordances without exposing catalog IDs/titles.

    Used at idea generation time so models stay aware of verifiable external
    capabilities and scale/domain bounds without shopping from a product catalog.
    """
    kept, rejected = filter_candidate_datasets(candidates, dataset_info)
    if not kept and not rejected:
        return {}

    base_tokens = _extract_base_dataset_tokens(dataset_info)
    external_kept = [
        item for item in kept if not _is_base_dataset_candidate(item, base_tokens)
    ]

    domains: set[str] = set()
    observables: List[str] = []
    seen_obs: set[str] = set()
    resolutions_m: List[float] = []
    cadences: set[str] = set()
    starts: List[str] = []
    ends: List[str] = []

    for item in external_kept:
        domain = infer_dataset_physical_domain(item)
        if domain:
            domains.add(domain)
        res_m = extract_dataset_resolution_meters(item)
        if res_m is not None:
            resolutions_m.append(res_m)

        detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
        cadence_str = _format_cadence_summary(item.get("cadence") or detail.get("cadence"))
        if cadence_str:
            cadences.add(cadence_str)
        extent = item.get("temporal_extent") or detail.get("temporal_extent")
        if isinstance(extent, list) and len(extent) >= 2:
            if isinstance(extent[0], str) and extent[0].strip():
                starts.append(extent[0].strip()[:10])
            if isinstance(extent[1], str) and extent[1].strip():
                ends.append(extent[1].strip()[:10])

        raw_obs: List[Any] = []
        for field in ("observable", "physical_variables", "physical_domain_variables"):
            val = item.get(field) or detail.get(field)
            if isinstance(val, list):
                raw_obs.extend(val)
            elif val:
                raw_obs.append(val)
        for obs in raw_obs:
            label = _normalize_capability_observable(obs)
            key = label.casefold()
            if label and key not in seen_obs and len(observables) < max_observables:
                seen_obs.add(key)
                observables.append(label)

    summary: Dict[str, Any] = {
        "eligible_candidate_count": len(external_kept),
        "filtered_out_count": len(rejected),
        "allowed_scientific_roles": [
            "confound_control",
            "mechanism_discriminator",
            "bridge_table",
        ],
    }
    if domains:
        summary["physical_domains"] = sorted(domains)
    if observables:
        summary["available_observables"] = observables
    if resolutions_m:
        summary["spatial_resolution_range_m"] = [min(resolutions_m), max(resolutions_m)]
    if cadences:
        summary["available_cadences"] = sorted(cadences)
    if starts or ends:
        summary["temporal_coverage_span"] = [
            min(starts) if starts else "",
            max(ends) if ends else "",
        ]
    return summary


# ── 算法可达性 deterministic 检测 ────────────────────────────────────────

# 自定义物理模型和不可复现方法的黑名单词汇（正则，词边界匹配）
_UNREACHABLE_METHOD_PATTERNS: Tuple[str, ...] = (
    r"\bcustom\s+(fire[\s-]spread|flood[\s-]inundation|wildfire[\s-]propagation)\s+model\b",
    r"\bbespoke\s+(solver|model|algorithm|framework)\b",
    r"\bproprietary\s+(model|algorithm|tool|software)\b",
    r"\bhand[\s-]coded\s+(PDE|ODE|solver|simulation)\b",
    r"\bcustom\s+physics[\s-]based\s+model\b",
    r"\bnumerical\s+(PDE|ODE)\s+solver\b",
    r"\bfinite[\s-](element|difference|volume)\s+(method|solver|simulation)\b",
    r"\bcellular\s+automaton\s+(fire|flood|spread)\b",
)


def detect_unreachable_method_claims(
    text: str,
    capability_index: Optional[Dict[str, List[str]]] = None,
) -> List[str]:
    """
    对 approach_description 等文本做最小 deterministic 匹配，
    检测声称使用了标准 Python 工具族无法实现的方法。

    返回命中的黑名单模式列表（空列表表示未检测到风险）。
    capability_index 当前未使用（保留接口，供后续扩展正向白名单匹配）。
    """
    if not text:
        return []
    text_low = text.lower()
    hits: List[str] = []
    for pattern in _UNREACHABLE_METHOD_PATTERNS:
        if re.search(pattern, text_low):
            hits.append(pattern)
    return hits


# ── 合约归一化 ──────────────────────────────────────────────────────────

def normalize_execution_requirement_level(value: Any) -> str:
    """
    缺失或非法值不归一为 required（避免静默当成硬门槛），默认 recommended，
    仅显式 required/optional/recommended 生效。
    """
    level = str(value or "").strip().lower()
    if level in {"required", "recommended", "optional"}:
        return level
    return "recommended"


def normalize_binding_notes(value: Any) -> str:
    return clean_requirement_notes_text(value)


def normalize_research_justification(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def upgrade_legacy_required_dataset_contract(entry: Any) -> Dict[str, Any]:
    """
    单一边界兼容：notes -> binding_notes 等，并删除已废弃的数据角色字段。
    非法或缺失的执行层级别在此置空，由 normalize_execution_requirement_level 单独归一（默认 recommended）。
    """
    if not isinstance(entry, dict):
        return {}
    upgraded = dict(entry)
    level = str(upgraded.get("execution_requirement_level") or "").strip().lower()
    if level not in {"required", "recommended", "optional"}:
        upgraded["execution_requirement_level"] = ""
    if upgraded.get("binding_notes") is None:
        upgraded["binding_notes"] = ""
    if not upgraded.get("binding_notes") and upgraded.get("notes"):
        upgraded["binding_notes"] = upgraded.get("notes")
    if upgraded.get("research_justification") is None:
        upgraded["research_justification"] = ""
    upgraded.pop("research_role", None)
    upgraded.pop("question_role", None)
    frozen_constraints = upgraded.get("frozen_constraints")
    if isinstance(frozen_constraints, dict):
        frozen_constraints = dict(frozen_constraints)
        frozen_constraints.pop("research_role", None)
        frozen_constraints.pop("question_role", None)
        upgraded["frozen_constraints"] = frozen_constraints
    return upgraded


def normalize_required_dataset_contract(entry: Dict[str, Any]) -> Dict[str, Any]:
    normalized = upgrade_legacy_required_dataset_contract(entry or {})
    normalized["execution_requirement_level"] = normalize_execution_requirement_level(
        normalized.get("execution_requirement_level"),
    )
    normalized["binding_notes"] = normalize_binding_notes(normalized.get("binding_notes"))
    normalized["research_justification"] = normalize_research_justification(
        normalized.get("research_justification")
    )
    return normalized


def derive_requirement_aliases(entry: Dict[str, Any]) -> List[str]:
    aliases = entry.get("aliases") or []
    if isinstance(aliases, str):
        aliases = [aliases]
    derived_aliases: List[str] = [str(alias).strip() for alias in aliases if str(alias).strip()]
    notes = str(entry.get("binding_notes") or "")
    for pattern in [
        r"\bNLCD\b.*?\bNational Land Cover Database\b",
        r"\bNational Land Cover Database\b",
        r"\bUSGS NLCD\b",
        r"\bESA WorldCover\b",
        r"\bTerraClimate\b",
        r"\bgridMET\b",
        r"\bPRISM\b",
        r"\bMODIS\b",
        r"\bNASADEM\b",
        r"\bSRTM\b",
        r"\bCopernicus DEM\b",
        r"\bGLO-30\b",
        r"\bGLO30\b",
        r"\bCopernicus GLO30\b",
        r"\bCopernicus DEM GLO-30\b",
        r"\bDAYMET\b",
        r"\bDAYMET V4\b",
        r"\bUSGS Ecoregions\b",
        r"\bEPA Ecoregions\b",
        r"\bEcoregions\b",
    ]:
        for match in re.findall(pattern, notes, flags=re.IGNORECASE):
            cleaned = re.sub(r"\s+", " ", str(match).strip())
            if cleaned and cleaned not in derived_aliases:
                derived_aliases.append(cleaned)
    return derived_aliases


def derive_frozen_constraints(entry: Dict[str, Any]) -> Dict[str, Any]:
    frozen = dict(entry.get("frozen_constraints", {}) or {})
    frozen.pop("research_role", None)
    frozen.pop("question_role", None)
    modality = str(entry.get("modality", "") or "").strip()
    region = str(
        frozen.get("region")
        or entry.get("region")
        or entry.get("region_name")
        or ""
    ).strip()
    if region:
        frozen["region"] = region
    if modality:
        frozen["modality"] = modality
    if "candidate_type" not in frozen:
        if modality in {"remote_sensing", "gridded_climate"}:
            frozen["candidate_type"] = ["image", "image_collection"]
        elif modality == "vector":
            frozen["candidate_type"] = ["table"]
        elif modality == "tabular":
            frozen["candidate_type"] = ["table"]
    return frozen


def derive_soft_constraints(entry: Dict[str, Any]) -> Dict[str, Any]:
    soft = dict(entry.get("soft_constraints", {}) or {})
    if entry.get("spatial_resolution") and "spatial_resolution" not in soft:
        soft["spatial_resolution"] = entry.get("spatial_resolution")
    if entry.get("temporal_resolution") and "temporal_alignment" not in soft:
        soft["temporal_alignment"] = entry.get("temporal_resolution")
    if entry.get("temporal_coverage") and "temporal_coverage" not in soft:
        soft["temporal_coverage"] = entry.get("temporal_coverage")
    return soft


def normalize_dataset_identity(value: Any) -> str:
    """规范化数据集身份标识：去 GEE: 前缀、去首尾引号/空白、小写。

    供 base canonical_id 派生与 base 识别共用，保证两侧规范化规则一致。
    """
    normalized = str(value or "").strip()
    if not normalized:
        return ""
    normalized = re.sub(r"^GEE\s*:\s*", "", normalized, flags=re.IGNORECASE)
    normalized = normalized.strip().strip("\"'")
    return normalized.lower()


def derive_base_canonical_id(base_dataset: Dict[str, Any]) -> str:
    """从 base_dataset 派生稳定的 canonical_id，作为 base 身份的唯一真相源。

    优先用 GEE 资产 id（gee_id/ee_id），其次本地 data_path 的 basename，
    最后回退 source 字段。该 id 由代码从 prompt.json 派生，不受 LLM 生成的
    简称或伪造身份影响。返回带来源前缀的稳定标识，如
    'gee:copernicus/s2_sr_harmonized' / 'local:cabuar_dataset'；
    无法派生时返回空串。
    """
    if not isinstance(base_dataset, dict):
        return ""
    normalized_gee = normalize_dataset_identity(
        base_dataset.get("gee_id") or base_dataset.get("ee_id")
    )
    if normalized_gee:
        return f"gee:{normalized_gee}"
    data_path = str(base_dataset.get("data_path") or "").strip()
    if data_path:
        basename = os.path.basename(data_path.rstrip("/\\"))
        normalized_path = normalize_dataset_identity(basename)
        if normalized_path:
            return f"local:{normalized_path}"
    return normalize_dataset_identity(base_dataset.get("source"))


def is_base_dataset_requirement(
    entry: Dict[str, Any],
    dataset_info: Dict[str, Any],
) -> bool:
    def _collect_identities(payload: Any) -> set[str]:
        identities: set[str] = set()
        if not isinstance(payload, dict):
            return identities

        direct_candidates = [
            payload.get("ee_id"),
            payload.get("gee_id"),
            payload.get("source"),
            payload.get("data_path"),
            payload.get("path"),
            payload.get("id"),
            payload.get("asset_id"),
            payload.get("canonical_id"),
        ]
        for value in direct_candidates:
            normalized = normalize_dataset_identity(value)
            if normalized:
                identities.add(normalized)

        data_description = payload.get("data_description")
        if isinstance(data_description, dict):
            raster_content = data_description.get("raster_content")
            if isinstance(raster_content, dict):
                normalized = normalize_dataset_identity(raster_content.get("gee_asset_id"))
                if normalized:
                    identities.add(normalized)
            gee_asset = data_description.get("gee_asset")
            if isinstance(gee_asset, dict):
                normalized = normalize_dataset_identity(gee_asset.get("id"))
                if normalized:
                    identities.add(normalized)
        return identities

    if not isinstance(entry, dict):
        return False

    base_dataset = dataset_info.get("base_dataset") or {}

    # 判据①（最强）：canonical_id 精确匹配。base_canonical 由代码派生（唯一真相），
    # entry 侧 canonical 标记来自代码盖章（strip_base_from_required_datasets），
    # 不受 LLM 伪造身份影响。
    base_canonical = str(
        base_dataset.get("canonical_id") or derive_base_canonical_id(base_dataset) or ""
    ).strip().lower()
    if base_canonical:
        entry_canonicals = {
            str(entry.get("canonical_id") or "").strip().lower(),
            str(entry.get("base_canonical_id") or "").strip().lower(),
        }
        entry_canonicals.discard("")
        if base_canonical in entry_canonicals:
            return True
        base_canonical_bare = base_canonical.split(":", 1)[-1]
        if base_canonical_bare and base_canonical_bare in _collect_identities(entry):
            return True

    # 判据②：显式 binding_notes 标记
    notes = str(entry.get("binding_notes") or "").lower()
    if "base dataset already available" in notes or "base dataset already available locally" in notes:
        return True

    # 判据③：identity 交集（对携带真实身份的 entry 有效）
    base_identities = _collect_identities(base_dataset)
    base_identities.update(_collect_identities(dataset_info))
    entry_identities = _collect_identities(entry)
    if base_identities and entry_identities and base_identities & entry_identities:
        return True

    # 判据④：name token 兜底。识别 LLM 用简称 + 伪造身份写回的 base 条目。
    GENERIC_TOKENS = frozenset({
        "digital", "elevation", "model", "data", "dataset", "global",
        "version", "collection", "product", "imagery", "satellite",
        "resolution", "level", "analysis", "ready", "surface", "terrain",
    })

    base_name = str(
        base_dataset.get("name")
        or dataset_info.get("name")
        or ""
    ).strip()
    entry_name = str(entry.get("name") or "").strip()
    if not base_name or not entry_name:
        return False

    base_tokens = {
        token for token in re.findall(r"[a-z0-9]+", base_name.lower())
        if token and token not in GENERIC_TOKENS
    }
    entry_tokens = {
        token for token in re.findall(r"[a-z0-9]+", entry_name.lower())
        if token and token not in GENERIC_TOKENS
    }
    if not base_tokens or not entry_tokens:
        return False
    overlap = len(base_tokens & entry_tokens)

    # 严格判据：token 重叠 ≥3，无需附加条件
    if overlap >= min(3, len(entry_tokens)) and overlap >= min(3, len(base_tokens)):
        return True

    return False


def strip_base_from_required_datasets(
    required_datasets: Any,
    dataset_info: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """从 required_datasets 剥离 base dataset 条目，返回 (kept, removed)。

    base 真相独立存在于 dataset_info.base_dataset；required_datasets 契约上只装
    外部数据。此函数用统一的 is_base_dataset_requirement 识别并剔除泄漏/重复的
    base 条目，供 idea 生成与成熟化 writeback 两处复用（贯穿契约）。
    """
    kept: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    for item in (required_datasets if isinstance(required_datasets, list) else []):
        if isinstance(item, dict) and is_base_dataset_requirement(item, dataset_info):
            removed.append(item)
        else:
            kept.append(item)
    return kept, removed


# ── dataset ID / plan entry ─────────────────────────────────────────────

def get_required_dataset_id(item: Any) -> str:
    if not isinstance(item, dict):
        return str(item or "").strip()
    dataset_id = str(item.get("id", "") or "").strip()
    if dataset_id:
        return dataset_id
    return str(item.get("name", "") or "").strip()


def build_application_idea_id(name: str, priority: int) -> str:
    normalized = normalize_text(name)
    slug = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    slug = slug or f"application_{priority}"
    return f"app_{priority:02d}_{slug}"


def build_application_plan_entry(
    scenario: Dict[str, Any],
    idx: int,
    plan_result: Dict[str, Any],
    anchored_steps: List[Dict[str, Any]],
    extra_fields: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    priority = int(scenario.get("priority", idx + 1))
    application_name = (
        plan_result.get("application_name")
        or scenario.get("name")
        or f"Application {idx + 1}"
    )
    entry = {
        "idea_id": build_application_idea_id(application_name, priority),
        "application_id": idx + 1,
        "application_name": application_name,
        "application_description": (
            plan_result.get("application_description")
            or scenario.get("description", "")
        ),
        "application_context": scenario.get("context", ""),
        "approach_description": (
            plan_result.get("approach_description", "")
            or scenario.get("approach_description", "")
            or scenario.get("proposed_method", "")
        ),
        "priority": priority,
        "datasets": plan_result.get("datasets", []),
        "required_datasets": plan_result.get("required_datasets", []),
        "task_plan": anchored_steps,
        "rationale": plan_result.get("rationale", ""),
    }
    if extra_fields:
        entry.update(extra_fields)
    return entry


# ── 时间范围 / 数据描述 ──────────────────────────────────────────────────

def format_time_range_for_prompt(time_range: Any) -> str:
    if time_range is None:
        return ""
    if isinstance(time_range, str):
        return time_range.strip()
    if isinstance(time_range, dict):
        start = time_range.get("start") or ""
        end = time_range.get("end") or ""
        granularity = time_range.get("granularity") or ""
        parts = []
        if start:
            parts.append(f"start={start}")
        if end:
            parts.append(f"end={end}")
        if granularity:
            parts.append(f"granularity={granularity}")
        return "; ".join(parts)
    return str(time_range).strip()


def stringify_data_description(data_description: Any) -> str:
    if isinstance(data_description, str):
        return data_description.strip()
    if isinstance(data_description, (dict, list)):
        return json.dumps(data_description, ensure_ascii=False)
    return str(data_description or "").strip()


def extract_data_description_payload(dataset_info: Dict[str, Any]) -> Any:
    if not isinstance(dataset_info, dict):
        return ""
    base_dataset = dataset_info.get("base_dataset", {})
    if isinstance(base_dataset, dict) and base_dataset.get("type") == "composite_dataset":
        description = copy.deepcopy(base_dataset.get("data_description") or {})
        if not isinstance(description, dict):
            description = {"description": str(description)}
        description["dataset_name"] = base_dataset.get("name") or description.get("dataset_name") or "Composite observation"
        description["data_type"] = "Composite multi-dataset observation"
        description["anchor_asset_type"] = "composite_observation"
        components = []
        for component in base_dataset.get("dataset_components") or []:
            if not isinstance(component, dict):
                continue
            components.append({
                "role": component.get("role"),
                "dataset_name": component.get("name"),
                "data_path": component.get("source") or component.get("data_path"),
                "data_description": copy.deepcopy(component.get("data_description") or {}),
            })
        if components:
            description["components"] = components
        contract = base_dataset.get("combination_contract")
        if isinstance(contract, dict) and contract:
            description["combination_contract"] = copy.deepcopy(contract)
        return description
    if isinstance(base_dataset, dict) and base_dataset.get("data_description") not in (None, ""):
        return base_dataset.get("data_description")
    return dataset_info.get("data_description", "")


def build_compact_dataset_description(dataset_info: Dict[str, Any]) -> str:
    """
    仅保留原始数据事实层字段，避免把画像结果重复注入到 Dataset Description。
    """
    if not isinstance(dataset_info, dict):
        return ""

    base_dataset = dataset_info.get("base_dataset", {})
    if not isinstance(base_dataset, dict):
        base_dataset = {}

    data_description = extract_data_description_payload(dataset_info)
    if isinstance(data_description, str):
        return data_description.strip()
    if not isinstance(data_description, dict):
        return stringify_data_description(data_description)

    spatial_coverage = data_description.get("spatial_coverage", {}) or {}
    raster_content = data_description.get("raster_content", {}) or {}
    pixel_values = raster_content.get("pixel_values", {}) or {}

    allowed_keys = (
        "dataset_name",
        "source_dataset_capability",
        "dataset_features",
        "dataset_claim_assessments",
        "dataset_feature_contract",
        "idea_generation_constraint",
        "temporal_coverage",
        "data_type",
        "data_format",
        "spatial_resolution",
        "coordinate_system",
        "temporal_unit",
        "total_years",
        "records",
        "data_type_numeric",
        "total_samples",
        "total_size",
        "data_source",
        "reference",
        "anchor_asset_type",
        "components",
        "combination_contract",
    )
    compact: Dict[str, Any] = {
        key: data_description.get(key)
        for key in allowed_keys
        if data_description.get(key) not in (None, "", [], {})
    }

    region_name = spatial_coverage.get("region_name") or base_dataset.get("region_name")
    if region_name:
        compact["region_name"] = region_name
    if spatial_coverage:
        compact["spatial_coverage"] = {
            key: spatial_coverage.get(key)
            for key in ("region_name", "lon", "lat")
            if spatial_coverage.get(key) not in (None, "")
        }
    if raster_content.get("classification_type"):
        compact["classification_type"] = raster_content.get("classification_type")
    if pixel_values:
        compact["pixel_values"] = pixel_values

    return json.dumps(compact, ensure_ascii=False)



def resolve_dataset_portrait(
    context: Dict[str, Any],
    dataset_info: Dict[str, Any],
) -> Dict[str, Any]:
    portrait = context.get("dataset_portrait", {}) if isinstance(context, dict) else {}
    if isinstance(portrait, dict) and portrait:
        return portrait
    data_description = extract_data_description_payload(dataset_info)
    if isinstance(data_description, dict):
        portrait_text = str(data_description.get("portrait_summary_text") or "").strip()
        if portrait_text:
            return {"portrait_text": portrait_text}
    return {}


def resolve_enriched_data_description(
    dataset_info: Dict[str, Any],
    dataset_portrait: Dict[str, Any],
) -> Any:
    if isinstance(dataset_portrait, dict) and dataset_portrait.get("enriched_data_description") not in (None, ""):
        return dataset_portrait.get("enriched_data_description")
    return extract_data_description_payload(dataset_info)


def normalize_dataset_info_with_enriched_description(
    dataset_info: Dict[str, Any],
    enriched_data_description: Any,
) -> Dict[str, Any]:
    if not isinstance(dataset_info, dict):
        return {}
    normalized = dict(dataset_info)
    if enriched_data_description not in (None, ""):
        normalized["dataset_portrait_enriched_description"] = enriched_data_description
        base_dataset = normalized.get("base_dataset")
        if isinstance(base_dataset, dict):
            normalized_base_dataset = dict(base_dataset)
            normalized_base_dataset["data_description"] = enriched_data_description
            normalized["base_dataset"] = normalized_base_dataset
        else:
            normalized["data_description"] = enriched_data_description
    return normalized


def build_dataset_portrait_prompt_block(dataset_portrait: Dict[str, Any]) -> str:
    if not isinstance(dataset_portrait, dict) or not dataset_portrait:
        return ""

    axes = dataset_portrait.get("candidate_question_axes", []) or []
    hooks = dataset_portrait.get("suggested_research_hooks", []) or []
    portrait_text = str(dataset_portrait.get("portrait_text", "") or "").strip()

    parts: List[str] = []
    if portrait_text:
        parts.append(f"portrait_summary: {portrait_text}")
    if axes:
        parts.append(f"candidate_question_axes: {axes[:5]}")
    if hooks:
        parts.append(f"data_driven_research_hooks: {hooks[:5]}")
    return "\n".join(parts).strip()


def build_compact_dataset_portrait_prompt_block(dataset_portrait: Dict[str, Any]) -> str:
    """
    仅保留画像中的问题轴和启发层信息，不重复注入长篇 portrait_summary。
    """
    if not isinstance(dataset_portrait, dict) or not dataset_portrait:
        return ""

    axes = dataset_portrait.get("candidate_question_axes", []) or []
    hooks = dataset_portrait.get("suggested_research_hooks", []) or []

    parts: List[str] = []
    if axes:
        parts.append(f"candidate_question_axes: {axes[:3]}")
    if hooks:
        parts.append(f"data_driven_research_hooks: {hooks[:3]}")
    return "\n".join(parts).strip()




def build_dataset_observability_context(dataset_info: Dict[str, Any]) -> str:
    base_dataset = dataset_info.get("base_dataset", {}) if isinstance(dataset_info, dict) else {}
    if not isinstance(base_dataset, dict):
        base_dataset = {}

    data_description = extract_data_description_payload(dataset_info)
    dataset_portrait = resolve_dataset_portrait({}, dataset_info)
    portrait_text_block = build_dataset_portrait_prompt_block(dataset_portrait)

    region_name = str(
        (base_dataset.get("region_name") or "")
        or ((data_description.get("spatial_coverage") or {}).get("region_name") if isinstance(data_description, dict) else "")
    ).strip()
    time_range = format_time_range_for_prompt(
        (data_description.get("temporal_coverage") if isinstance(data_description, dict) else None)
        or base_dataset.get("time_range")
        or base_dataset.get("temporal_coverage")
    )
    modality = str(base_dataset.get("modality") or "").strip()
    data_desc_text = stringify_data_description(data_description)

    parts = [
        f"region_name: {region_name or 'Unknown'}",
        f"time_range: {time_range or 'Unknown'}",
        f"modality: {modality or 'Unknown'}",
        f"observability_hint (from data_description): {data_desc_text or 'Unknown'}",
    ]
    if portrait_text_block:
        parts.append(portrait_text_block)
    return "\n".join(parts).strip()


# ── forbidden title ─────────────────────────────────────────────────────

def collect_forbidden_title_fragments(domain_knowledge: Dict[str, Any]) -> List[str]:
    forbidden: List[str] = []
    gaps = domain_knowledge.get("gaps", []) if isinstance(domain_knowledge, dict) else []
    if isinstance(gaps, list):
        for g in gaps:
            if isinstance(g, dict):
                mc = str(g.get("missing_combination") or "").strip()
                if mc:
                    forbidden.append(mc)

    clusters = (domain_knowledge.get("clusters") or {}) if isinstance(domain_knowledge, dict) else {}
    applications = clusters.get("applications", {}) if isinstance(clusters, dict) else {}
    if isinstance(applications, dict):
        for theme_key in applications.keys():
            if isinstance(theme_key, str) and theme_key.strip():
                forbidden.append(theme_key)

    suggestions = domain_knowledge.get("suggestions", []) if isinstance(domain_knowledge, dict) else []
    if isinstance(suggestions, list):
        for s in suggestions:
            if isinstance(s, dict):
                rq = str(s.get("research_question") or "").strip()
                if rq:
                    forbidden.append(rq)

    # 去重（按归一化）
    seen = set()
    out: List[str] = []
    for t in forbidden:
        t = str(t or "").strip()
        if not t:
            continue
        k = normalize_text(t)
        if k and k not in seen:
            seen.add(k)
            out.append(t)
    return out


def violates_forbidden_title(title: str, forbidden_fragments: List[str]) -> bool:
    title_norm = normalize_text(title)
    if not title_norm:
        return True
    for frag in forbidden_fragments:
        frag_norm = normalize_text(frag)
        if not frag_norm:
            continue
        # 精确归一化相等（最严格）
        if title_norm == frag_norm:
            return True
        # 若片段很长，允许用子串检测避免"几乎原句"
        if len(frag_norm) >= 15 and frag_norm in title_norm:
            return True
    return False


# ── combination essential signal texts ───────────────────────────────────

def collect_combination_essential_signal_texts(
    dataset_portrait: Optional[Dict[str, Any]],
) -> List[str]:
    if not isinstance(dataset_portrait, dict):
        return []

    collected: List[str] = []
    for key in ("candidate_question_axes", "suggested_research_hooks", "data_driven_research_hooks"):
        values = dataset_portrait.get(key, []) or []
        if not isinstance(values, list):
            continue
        for value in values:
            if isinstance(value, str):
                text_value = value.strip()
            elif isinstance(value, dict):
                text_value = str(
                    value.get("name")
                    or value.get("title")
                    or value.get("question")
                    or value.get("hook")
                    or value.get("description")
                    or ""
                ).strip()
            else:
                text_value = str(value or "").strip()
            if text_value:
                collected.append(text_value)
    return collected


# ── region extraction / scoring ──────────────────────────────────────────

def extract_region_tokens(region_name: str) -> List[str]:
    """
    从 region_name 中提取可匹配的 token，支持中英文地名。
    """
    if not region_name:
        return []

    # 常见地名的中英文映射
    region_mapping = {
        "texas": ["texas", "得克萨斯", "德克萨斯", "德州"],
        "california": ["california", "加利福尼亚", "加州"],
        "florida": ["florida", "佛罗里达", "佛州"],
        "new york": ["new york", "纽约"],
        "montana": ["montana", "蒙大拿"],
        "idaho": ["idaho", "爱达荷"],
        "washington": ["washington", "华盛顿"],
        "oregon": ["oregon", "俄勒冈"],
        "colorado": ["colorado", "科罗拉多"],
        "arizona": ["arizona", "亚利桑那"],
    }

    tokens = []
    region_lower = region_name.lower()

    # 检查是否匹配已知地名
    for eng_name, variants in region_mapping.items():
        if eng_name in region_lower:
            tokens.extend(variants)
            break

    # 如果没有匹配到，使用原始 region_name 的 token
    if not tokens:
        # 分割并清理
        parts = region_name.lower().replace(",", " ").split()
        tokens = [p.strip() for p in parts if p.strip() and len(p.strip()) >= 3]

    return tokens


def extract_target_region_signals(
    dataset_info: Optional[Dict[str, Any]],
    context: Optional[Dict[str, Any]],
) -> List[str]:
    dataset_info = dataset_info if isinstance(dataset_info, dict) else {}
    context = context if isinstance(context, dict) else {}

    base_dataset = dataset_info.get("base_dataset", {})
    geometry = base_dataset.get("geometry", {}) if isinstance(base_dataset, dict) else {}
    raw_values = [
        dataset_info.get("region_name"),
        base_dataset.get("region_name") if isinstance(base_dataset, dict) else None,
        geometry.get("region_name") if isinstance(geometry, dict) else None,
        base_dataset.get("name") if isinstance(base_dataset, dict) else None,
        context.get("task_name"),
        context.get("goal"),
    ]

    generic_tokens = {
        "mtbs", "burn", "severity", "mosaics", "mosaic", "dataset", "discovery",
        "geospatial", "analysis", "wildfire", "fire", "prediction", "model",
        "casual", "usa", "state", "task",
    }
    signals: List[str] = []
    seen: set = set()
    for raw in raw_values:
        normalized = normalize_text(raw)
        if not normalized:
            continue
        candidates = [normalized]
        candidates.extend(
            part.strip() for part in re.split(r"[(),]", normalized)
            if isinstance(part, str) and part.strip()
        )
        candidates.extend(
            token.strip() for token in normalized.split()
            if token.strip() and token.strip() not in generic_tokens and len(token.strip()) >= 4
        )
        for candidate in candidates:
            if candidate and candidate not in seen:
                seen.add(candidate)
                signals.append(candidate)
    return signals


def score_region_match(text: str, target_region_signals: List[str]) -> int:
    normalized_text = normalize_text(text)
    if not normalized_text or not target_region_signals:
        return 0

    exact_matches = [
        signal for signal in target_region_signals
        if len(signal) >= 4 and signal in normalized_text
    ]
    if exact_matches:
        return 3

    text_tokens = set(normalized_text.split())
    for signal in target_region_signals:
        signal_tokens = {
            token for token in signal.split()
            if len(token) >= 4 and token not in {"north", "south", "east", "west"}
        }
        if signal_tokens and signal_tokens.issubset(text_tokens):
            return 2
    return 0


# ── scenario builders ───────────────────────────────────────────────────

def build_gap_scenario(
    gap: Dict[str, Any],
    gap_index: int,
    target_region_signals: List[str],
) -> Optional[Dict[str, Any]]:
    if not isinstance(gap, dict):
        return None

    description = str(gap.get("description") or "").strip()
    missing_combination = str(gap.get("missing_combination") or "").strip()
    potential_impact = str(gap.get("potential_impact") or "").strip()
    cited_papers = gap.get("cited_papers", []) or []
    if not description and not missing_combination:
        return None

    name = missing_combination or description.split("，")[0].split(".")[0].strip()
    candidate_text = " ".join(
        part for part in [name, description, missing_combination, potential_impact] if part
    )
    region_match_score = score_region_match(candidate_text, target_region_signals)
    context_lines = [
        f"Scenario source: research gap #{gap_index + 1}.",
        f"Gap description: {description or missing_combination}",
    ]
    if missing_combination:
        context_lines.append(f"Missing combination: {missing_combination}")
    if potential_impact:
        context_lines.append(f"Potential impact: {potential_impact}")
    if cited_papers:
        context_lines.append(f"Supporting papers: {len(cited_papers)}")
    if region_match_score > 0:
        context_lines.append("Target-region match detected in the gap statement.")

    gap_id = str(gap.get("id") or "").strip() or f"gap_{gap_index + 1}"

    return {
        "name": name,
        "description": description or missing_combination,
        "context": " ".join(context_lines),
        "candidate_source": "gap",
        "source_rank": 0,
        "support_size": len(cited_papers),
        "region_match_score": region_match_score,
        "gap_id": gap_id,
        "priority": 0,
    }


def build_suggestion_scenario(
    suggestion: Dict[str, Any],
    suggestion_index: int,
    linked_gap: Optional[Dict[str, Any]],
    linked_gap_id: str,
    target_region_signals: List[str],
) -> Optional[Dict[str, Any]]:
    if not isinstance(suggestion, dict):
        return None

    research_question = str(suggestion.get("research_question") or "").strip()
    hypothesis = str(suggestion.get("hypothesis") or "").strip()
    proposed_method = str(suggestion.get("proposed_method") or "").strip()
    rationale = str(suggestion.get("rationale") or "").strip()
    data_requirements = str(suggestion.get("data_requirements") or "").strip()
    if not research_question and not proposed_method:
        return None

    linked_gap_description = ""
    linked_gap_support = 0
    linked_gap_id = str(linked_gap_id or "").strip()
    if isinstance(linked_gap, dict):
        linked_gap_description = str(
            linked_gap.get("description") or linked_gap.get("missing_combination") or ""
        ).strip()
        linked_gap_support = len(linked_gap.get("cited_papers", []) or [])
        if not linked_gap_id:
            linked_gap_id = str(linked_gap.get("id") or "").strip()

    name = research_question or proposed_method
    description = research_question or rationale or proposed_method
    candidate_text = " ".join(
        part for part in [
            name, description, hypothesis, proposed_method, rationale,
            data_requirements, linked_gap_description,
        ] if part
    )
    region_match_score = score_region_match(candidate_text, target_region_signals)
    context_lines = [
        f"Scenario source: suggestion #{suggestion_index + 1}.",
        f"Operationalized research question: {research_question or proposed_method}",
    ]
    if linked_gap_id:
        context_lines.append(f"Linked gap id: {linked_gap_id}")
    if linked_gap_description:
        context_lines.append(f"Operationalizes gap: {linked_gap_description}")
    if hypothesis:
        context_lines.append(f"Hypothesis: {hypothesis}")
    if proposed_method:
        context_lines.append(f"Proposed method: {proposed_method}")
    if data_requirements:
        context_lines.append(f"Data requirements: {data_requirements}")
    if rationale:
        context_lines.append(f"Rationale: {rationale}")
    if region_match_score > 0:
        context_lines.append("Target-region match detected in the suggestion.")

    return {
        "name": name,
        "description": description,
        "context": " ".join(context_lines),
        "approach_description": proposed_method,
        "candidate_source": "suggestion",
        "source_rank": 1,
        "support_size": linked_gap_support,
        "region_match_score": region_match_score,
        "gap_id": linked_gap_id,
        "priority": 0,
    }


def build_cluster_scenario(
    theme: str,
    support: int,
    target_region_signals: List[str],
) -> Optional[Dict[str, Any]]:
    theme = str(theme or "").strip()
    if not theme:
        return None

    region_match_score = score_region_match(theme, target_region_signals)
    context = f"Scenario source: literature application cluster. Theme support in literature cluster: {support} related papers."
    if region_match_score > 0:
        context += " Target-region match detected in the cluster theme."

    return {
        "name": theme,
        "description": f"Study the application theme: {theme} (fallback from domain knowledge clustering).",
        "context": context,
        "candidate_source": "cluster",
        "source_rank": 2,
        "support_size": support,
        "region_match_score": region_match_score,
        "priority": 0,
    }


def build_scenarios_from_domain_knowledge(
    domain_knowledge: Any,
    count: int,
    dataset_info: Optional[Dict[str, Any]] = None,
    context: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    基于 DomainKnowledge 生成候选场景，采用 gap-first 策略：
    1. 优先从 gaps 中提取候选研究场景；
    2. 其次使用 suggestions 将 gap 落成可执行问题；
    3. 最后才使用 clusters.applications 作为 fallback。
    """
    if not isinstance(domain_knowledge, dict):
        return []

    def _support_size(v: Any) -> int:
        if isinstance(v, list):
            return len(v)
        if isinstance(v, dict):
            return len(v)
        return 0

    count = max(0, int(count))
    if count <= 0:
        return []

    clusters = domain_knowledge.get("clusters", {})
    applications = clusters.get("applications", {}) if isinstance(clusters, dict) else {}
    gaps = domain_knowledge.get("gaps", [])
    suggestions = domain_knowledge.get("suggestions", [])
    target_region_signals = extract_target_region_signals(dataset_info, context)

    scenario_candidates: List[Dict[str, Any]] = []

    if isinstance(gaps, list):
        for gap_index, gap in enumerate(gaps):
            gap_scenario = build_gap_scenario(gap, gap_index, target_region_signals)
            if gap_scenario:
                scenario_candidates.append(gap_scenario)

    gap_map: Dict[str, Dict[str, Any]] = {}
    if isinstance(gaps, list):
        for gap_index, gap in enumerate(gaps):
            if not isinstance(gap, dict):
                continue
            gap_id = str(gap.get("id") or "").strip() or f"gap_{gap_index + 1}"
            gap_map[gap_id] = gap

    if isinstance(suggestions, list):
        for suggestion_index, suggestion in enumerate(suggestions):
            suggestion_gap_id = ""
            if isinstance(suggestion, dict):
                suggestion_gap_id = str(suggestion.get("gap_id") or "").strip()
            if not suggestion_gap_id:
                logger.warning(
                    "skipping suggestion without explicit gap_id at index %s",
                    suggestion_index,
                )
                continue
            linked_gap = gap_map.get(suggestion_gap_id)
            if linked_gap is None:
                logger.warning(
                    "skipping suggestion with unknown gap_id=%s at index %s",
                    suggestion_gap_id,
                    suggestion_index,
                )
                continue
            suggestion_scenario = build_suggestion_scenario(
                suggestion=suggestion,
                suggestion_index=suggestion_index,
                linked_gap=linked_gap,
                linked_gap_id=suggestion_gap_id,
                target_region_signals=target_region_signals,
            )
            if suggestion_scenario:
                scenario_candidates.append(suggestion_scenario)

    if isinstance(applications, dict):
        ranked_clusters = sorted(
            [
                (theme, _support_size(support))
                for theme, support in applications.items()
                if isinstance(theme, str) and theme.strip()
            ],
            key=lambda item: item[1],
            reverse=True,
        )
        for theme, support in ranked_clusters:
            cluster_scenario = build_cluster_scenario(
                theme=theme,
                support=support,
                target_region_signals=target_region_signals,
            )
            if cluster_scenario:
                scenario_candidates.append(cluster_scenario)

    if not scenario_candidates:
        return []

    scenario_candidates.sort(
        key=lambda item: (
            item.get("source_rank", 99),
            -item.get("region_match_score", 0),
            -item.get("support_size", 0),
            item.get("name", ""),
        )
    )

    scenarios: List[Dict[str, Any]] = []
    seen_names: set = set()
    for candidate in scenario_candidates:
        scenario_name = str(candidate.get("name", "")).strip()
        if not scenario_name:
            continue
        dedupe_key = normalize_text(scenario_name)
        if dedupe_key in seen_names:
            continue
        seen_names.add(dedupe_key)

        scenario = dict(candidate)
        # 统一语义：priority 越大越优先
        scenario["priority"] = max(1, int(count) - int(len(scenarios)))
        scenarios.append(scenario)
        if len(scenarios) >= count:
            break

    return scenarios


# ── feedback action id ──────────────────────────────────────────────────

def get_feedback_dataset_action_id(action: Any) -> str:
    if not isinstance(action, dict):
        return ""
    return str(
        action.get("dataset_id")
        or action.get("requirement_id")
        or ""
    ).strip()


# ── replan validation ──────────────────────────────────────────────────

def required_dataset_signature(item: Any) -> str:
    if not isinstance(item, dict):
        return ""
    signature_fields = [
        item.get("name", ""),
        item.get("modality", ""),
        item.get("source_preference", ""),
        item.get("retrieval_hint", ""),
        item.get("temporal_requirement_level", ""),
        json.dumps(item.get("allowed_product_families", []) or [], ensure_ascii=False),
        json.dumps(item.get("aliases", []) or [], ensure_ascii=False),
        item.get("spatial_resolution", ""),
        json.dumps(
            item.get("temporal_coverage", {}) or {},
            ensure_ascii=False,
            sort_keys=True,
        ),
        json.dumps(
            item.get("temporal_resolution", {}) or {},
            ensure_ascii=False,
            sort_keys=True,
        ),
        item.get("execution_requirement_level", ""),
        item.get("binding_notes", item.get("notes", "")),
    ]
    normalized = [
        " ".join(re.findall(r"[a-z0-9]+", str(value or "").lower()))
        for value in signature_fields
    ]
    return "|".join(normalized)


def validate_replan_resolution(result: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    plan_refinement_feedback = context.get("plan_refinement_feedback") or {}
    resource_check_feedback = context.get("resource_check_feedback") or {}
    application_patch = result.get("application_patch") or {}
    task_plan = result.get("task_plan", []) or []
    required_datasets = result.get("required_datasets", []) or []
    if isinstance(application_patch, dict):
        task_plan = application_patch.get("task_plan", task_plan) or []
        required_datasets = application_patch.get("required_datasets", required_datasets) or []

    if not plan_refinement_feedback and not resource_check_feedback:
        return {"checked": False, "passed": True, "issues": []}

    issues: List[str] = []
    previous_task_plan = context.get("previous_task_plan") or []
    if previous_task_plan and task_plan == previous_task_plan:
        issues.append("task_plan unchanged after replanning feedback")

    step_failures = resource_check_feedback.get("step_failures", []) or []
    for failure in step_failures:
        if not isinstance(failure, dict):
            continue
        step_id = failure.get("step_id")
        suggested_task_type = failure.get("suggested_task_type") or resource_check_feedback.get("suggested_task_type")
        suggested_conversion_task = failure.get("suggested_conversion_task") or resource_check_feedback.get("suggested_conversion_task")
        matching_steps = [
            step for step in task_plan
            if isinstance(step, dict) and str(step.get("id")) == str(step_id)
        ]
        if suggested_task_type and matching_steps:
            matched_types = {step.get("task_type") for step in matching_steps}
            if suggested_task_type not in matched_types:
                issues.append(f"step {step_id} missing suggested_task_type={suggested_task_type}")
        if suggested_conversion_task:
            has_conversion = any(
                isinstance(step, dict) and step.get("task_type") == suggested_conversion_task
                for step in task_plan
            )
            if not has_conversion:
                issues.append(f"missing suggested_conversion_task={suggested_conversion_task}")

    weakest_step_id = resource_check_feedback.get("weakest_step_id")
    if weakest_step_id is not None:
        weakest_present = any(
            isinstance(step, dict) and str(step.get("id")) == str(weakest_step_id)
            for step in task_plan
        )
        if not weakest_present and not step_failures:
            issues.append(f"weakest_step_id={weakest_step_id} unresolved in replanned task_plan")

    dataset_actions = plan_refinement_feedback.get("dataset_actions", []) or []
    previous_required_datasets = context.get("previous_required_datasets") or []
    previous_required_lookup = {
        get_required_dataset_id(item): item
        for item in previous_required_datasets
        if isinstance(item, dict)
    }
    current_required_lookup = {
        get_required_dataset_id(item): item
        for item in required_datasets
        if isinstance(item, dict)
    }
    dataset_resolution_failures = resource_check_feedback.get("dataset_resolution_failures", []) or []
    for failure in dataset_resolution_failures:
        if not isinstance(failure, dict):
            continue
        dataset_id = str(failure.get("requirement_id", "")).strip()
        if not dataset_id:
            continue
        current_item = current_required_lookup.get(dataset_id)
        previous_item = previous_required_lookup.get(dataset_id, {})
        if not isinstance(current_item, dict):
            continue
        blocking_reasons = [
            str(reason).strip()
            for reason in (failure.get("blocking_reasons", []) or [])
            if str(reason).strip()
        ]
        previous_sig = required_dataset_signature(previous_item)
        current_sig = required_dataset_signature(current_item)
        if "region_conflict" in blocking_reasons and previous_sig and previous_sig == current_sig:
            issues.append(
                f"required_dataset {dataset_id} unchanged after region_conflict feedback"
            )
        if (
            any(
                reason.startswith(("family_", "time_", "region_"))
                or reason == "region_conflict"
                for reason in blocking_reasons
            )
            and previous_sig
            and previous_sig == current_sig
        ):
            issues.append(
                f"required_dataset {dataset_id} did not write family/time/region constraints back into structured fields"
            )
    for action in dataset_actions:
        if not isinstance(action, dict):
            continue
        dataset_id = str(action.get("dataset_id", "")).strip()
        if not dataset_id:
            continue
        current_item = current_required_lookup.get(dataset_id)
        if current_item is None:
            issues.append(f"required_dataset {dataset_id} missing after replanning feedback")
            continue
        if action.get("action") == "replace_with_correct_dataset":
            previous_item = previous_required_lookup.get(dataset_id, {})
            previous_sig = required_dataset_signature(previous_item)
            current_sig = required_dataset_signature(current_item)
            if previous_sig and previous_sig == current_sig:
                issues.append(
                    f"required_dataset {dataset_id} unchanged after replace_with_correct_dataset feedback"
                )

    if not issues:
        return {"checked": True, "passed": True, "issues": []}

    dataset_missing_issues = [i for i in issues if "missing after replanning feedback" in i]
    other_issues = [i for i in issues if "missing after replanning feedback" not in i]
    if not other_issues and dataset_missing_issues:
        logger.warning(
            "validate_replan_resolution: degrading on dataset_id_missing issues: %s",
            dataset_missing_issues,
        )
        return {"checked": True, "passed": True, "degraded": True, "issues": issues}

    return {"checked": True, "passed": False, "issues": issues}


# ── 科学检验设计、时空尺度适配、循环代理与禁降格通用检查 ─────────────────────

_CONTENT_STOPWORDS = frozenset({
    "about", "above", "across", "after", "against", "along", "also", "among",
    "analysis", "apply", "applying", "assess", "based", "because", "before",
    "between", "both", "calculate", "check", "checking", "compare", "comparing",
    "compute", "computing", "condition", "confirm", "data", "dataset", "datasets",
    "define", "defined", "derive", "derived", "describe", "design", "determine",
    "does", "during", "each", "effect", "ensure", "evaluate", "evaluating",
    "evidence", "examine", "expected", "explicit", "extract", "field", "fields",
    "final", "from", "given", "group", "groups", "have", "high", "hypothesis",
    "identify", "input", "inputs", "into", "item", "layer", "level", "Load",
    "load", "loading", "make", "measure", "measured", "method", "model", "more",
    "must", "name", "need", "needed", "node", "nodes", "null", "observed",
    "only", "operation", "other", "outcome", "output", "outputs", "over",
    "perform", "plan", "predict", "prediction", "predictions", "primary",
    "produce", "produced", "provide", "provided", "record", "records", "region",
    "relationship", "report", "required", "result", "results", "role", "rule",
    "same", "scale", "select", "selected", "series", "should", "signal", "source",
    "spatial", "specify", "state", "stated", "step", "steps", "study", "such",
    "support", "table", "target", "task", "temporal", "test", "testing", "than",
    "that", "their", "them", "then", "there", "these", "this", "those", "through",
    "time", "tool", "tools", "trace", "type", "unit", "units", "used", "using",
    "valid", "validate", "validation", "value", "values", "variable", "variables",
    "verify", "versus", "when", "where", "whether", "which", "while", "with",
    "within", "without", "would",
})

_STATIC_PHYSIOGRAPHIC_RE = re.compile(
    r"\b(?:srtm|merit[\s_-]?hydro|hydrosheds|aster[\s_-]?gdem|copernicus[\s_-]?dem|"
    r"nasadem|alos[\s_-]?dsm|elevation|digital[\s_-]+elevation|topograph\w*|"
    r"terrain[\s_-]+slope|bathymetr\w*|soilgrids|litholog\w*|bedrock|geolog\w*|"
    r"watershed[\s_-]+boundar\w*|basin[\s_-]+boundar\w*|catchment[\s_-]+boundar\w*|"
    r"administrative[\s_-]+boundar\w*|coastline)\b",
    re.IGNORECASE,
)

_YEAR_OR_ISO_DATE_RE = re.compile(
    r"\b((?:19|20)\d{2})(?:-(0[1-9]|1[0-2])(?:-([0-2]\d|3[01]))?)?\b"
)
_PRESENT_TOKEN_RE = re.compile(r"\b(?:present|current|now|ongoing)\b", re.IGNORECASE)

_CADENCE_UNIT_DAYS: Dict[str, float] = {
    "hour": 1.0 / 24.0,
    "hours": 1.0 / 24.0,
    "hourly": 1.0 / 24.0,
    "day": 1.0,
    "days": 1.0,
    "daily": 1.0,
    "month": 30.0,
    "months": 30.0,
    "monthly": 30.0,
    "year": 365.25,
    "years": 365.25,
    "yearly": 365.25,
    "annual": 365.25,
}

_QUANTILE_STRATIFY_RE = re.compile(
    r"(?:top|bottom|upper|lower|high|low)?\s*(?:\d+(?:st|nd|rd|th))?\s*"
    r"(?:percentile|quartile|tercile|decile|quantile|median\s+split|threshold\s+split)s?"
    r"\s*(?:\([^)]*\))?\s*of\s+"
    r"([a-z0-9_][a-z0-9_\-\s]{1,45}?)(?=[.,;)\]]|\s+(?:and|or|within|across|for|to|as|in)\b|$)",
    re.IGNORECASE,
)
_OUTCOME_COMPARE_RE = re.compile(
    r"\b(?:compare|comparing|t-test|two-sample|mann-whitney|wilcoxon|anova|kruskal|"
    r"test(?:ing)?\s+(?:whether|the\s+mean|difference\s+in)|difference\s+in|regress(?:ing)?)\s+"
    r"([^.;\n]+?)(?=\s+\b(?:across|between|among|against|vs\.?|versus|by|on)\b|[.;\n]|$)",
    re.IGNORECASE,
)
_SELF_REFERENTIAL_PROXY_VALIDATION_RE = re.compile(
    r"\b(?:validat\w*|verif\w*|confirm\w*|establish\w*|judg\w*)\b[^.;\n]{0,90}\bproxy\b[^.;\n]{0,90}"
    r"\b(?:(?:by\s+whether|whether|if|when)\s+(?:the\s+)?(?:(?:main|primary|core|downstream)\s+)?"
    r"(?:hypothesis(?:\s+test)?|claim(?:\s+test)?|main\s+test)\b|"
    r"(?:via|by|using|from|through)\s+(?:the\s+)?(?:significant\s+|significance\s+of\s+(?:the\s+)?)?"
    r"(?:(?:main|primary|core|downstream)\s+)?(?:hypothesis\s+test|main\s+test)\b|"
    r"if\s+p\s*<\s*0\.0?\d+\s+in\s+(?:the\s+)?(?:main|primary|hypothesis)\s+test\b|"
    r"(?:by|via|if|when)\s+significant\s+(?:correlation|association|regression)\s+with\s+(?:the\s+)?"
    r"(?:target|dependent|test|evaluated)\s+(?:outcome|variable|response)\b)|"
    r"\b(?:hypothesis\s+test\s+significance|significant\s+(?:main|hypothesis)\s+test(?:\s+result)?)\b"
    r"[^.;\n]{0,70}\b(?:validates?|confirms?|verifies?|establishes?)\s+(?:the\s+)?proxy\b",
    re.IGNORECASE,
)
_SAME_SAMPLE_PROXY_LEAKAGE_RE = re.compile(
    r"\b(?:calibrat\w*|fit(?:ting)?|train(?:ing)?|construct\w*|defin\w*|tune|tuning)\b[^.;\n]{0,90}"
    r"\bproxy\b[^.;\n]{0,90}\b(?:using|against|from|on|to)\s+(?:the\s+)?"
    r"(?:full|entire|same|unsplit|all|whole)\s+(?:test\s+|evaluation\s+|target\s+)?"
    r"(?:outcome|target|response|sample|dataset|observations)\b|"
    r"\bproxy\s+(?:is|was|be)\s+(?:calibrated|fitted|fit|trained|tuned)\b[^.;\n]{0,90}"
    r"\b(?:using|against|from|on|to)\s+(?:the\s+)?(?:full|entire|same|unsplit|all|whole)\s+"
    r"(?:test\s+|evaluation\s+|target\s+)?(?:outcome|target|response|sample|dataset|observations)\b",
    re.IGNORECASE,
)
_DERIVED_FROM_TARGET_PROXY_RE = re.compile(
    r"\b(?:defin\w*|construct\w*|comput\w*|deriv\w*|build\w*|calculat\w*|form\w*)\b[^.;\n]{0,80}"
    r"\bproxy\b[^.;\n]{0,80}\b(?:directly\s+from|from|as\s+a\s+(?:function|transformation|ratio|rescaling|combination)\s+of|"
    r"by\s+(?:rescaling|normalizing|standardizing|transforming)|as\s+(?:normalized|rescaled|standardized)|"
    r"from\s+(?:quantiles|percentiles|residuals|thresholds)\s+of)\s+(?:the\s+)?"
    r"(?:(?:target|dependent|test|evaluated)\s+(?:outcome|variable|response|series)|outcome\s+variable)\b|"
    r"\bproxy\s+(?:is|was|be)\s+(?:defined|constructed|computed|derived|built|calculated|rescaled|normalized)\b"
    r"[^.;\n]{0,80}\b(?:directly\s+from|from|as\s+a\s+(?:function|transformation|ratio|rescaling)\s+of|"
    r"by\s+(?:rescaling|normalizing|standardizing|transforming))\s+(?:the\s+)?"
    r"(?:(?:target|dependent|test|evaluated)\s+(?:outcome|variable|response|series)|outcome\s+variable)\b",
    re.IGNORECASE,
)
_OUT_OF_SAMPLE_SPLIT_RE = re.compile(
    r"\b(?:held[\s_-]?out|hold[\s_-]?out|out[\s_-]?of[\s_-]?(?:sample|fold)|cross[\s_-]?valid\w*|"
    r"leave[\s_-]?one[\s_-]?out|train[\s/\-]+test\s+split|calibration[\s/\-]+validation\s+split|"
    r"spatial\s+block\s+split|disjoint\s+(?:period|window|sample|subset|sites?|stations?)|"
    r"independent\s+(?:reference|stations?|sites?|gauges?|towers?|validation|subset|sample|channel|band|sensor)|"
    r"separate\s+(?:calibration|validation|held[\s_-]?out))\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"[.;\n!?]+|\b(?:instead(?:\s+of)?|rather\s+than|whereas|but\s+(?:instead|rather)?)\b",
    re.IGNORECASE,
)
_CLAUSE_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|neither|nor|cannot|can't|don't|doesn't|mustn't|shouldn't|won't|didn't|isn't|aren't|"
    r"without|avoid\w*|forbid\w*|prohibit\w*|reject\w*|exclud\w*|prevent\w*|refus\w*|refrain\w*|"
    r"independent\s+of|separate\s+from|other\s+than)\b",
    re.IGNORECASE,
)
_INDEPENDENT_CHANNEL_RE = re.compile(
    r"\b(?:(?:independent|orthogonal|separate|distinct|different)\s+"
    r"(?:band|channel|sensor|spectral\s+band|wavelength|instrument|variable|radiometric\s+channel)|"
    r"qa\s+(?:bitmask|band|flag|layer))\b",
    re.IGNORECASE,
)


def _has_affirmative_match(pattern: re.Pattern[str], text: str) -> bool:
    """Return True only when `pattern` matches in a clause without explicit negation."""
    if not text:
        return False
    for clause in _CLAUSE_SPLIT_RE.split(text):
        clause_stripped = clause.strip()
        if not clause_stripped:
            continue
        for match in pattern.finditer(clause_stripped):
            prefix = clause_stripped[max(0, match.start() - 80) : match.start()]
            # Also check negation inside the leading predicate of the match (e.g. 'proxy is not validated by...')
            matched_text = match.group(0)
            pivot = re.search(r"\b(?:by|via|using|from|against|on|if|when|whether|as)\b", matched_text, re.IGNORECASE)
            predicate_head = matched_text[: pivot.start()] if pivot else matched_text[:40]
            if _CLAUSE_NEGATION_RE.search(prefix) or _CLAUSE_NEGATION_RE.search(predicate_head):
                continue
            return True
    return False
_EXPLICIT_CLAIM_DOWNGRADE_RE = re.compile(
    r"\b(?:downgrad(?:e|ing)\s+(?:the\s+)?(?:(?:causal|mechanistic|accepted)\s+)?(?:claim|hypothesis|inference)|"
    r"weaken(?:ing)?\s+(?:the\s+)?(?:claim|hypothesis|causal)|"
    r"narrow(?:ing)?\s+(?:the\s+)?(?:claim|hypothesis)\s+to\s+(?:a\s+)?(?:purely\s+)?descriptive|"
    r"replace\s+(?:the\s+)?(?:mechanistic|causal|accepted)\s+(?:claim|hypothesis|test)\s+with\s+(?:a\s+)?descriptive|"
    r"coarsen(?:ing)?\s+(?:the\s+)?(?:target\s+scale|claim\s+scale|study\s+scale)\s+to\s+(?:match|fit|accommodate)|"
    r"abandon(?:ing)?\s+(?:the\s+)?(?:mechanism|causal\s+claim|falsification)|"
    r"substitute\s+(?:a\s+)?weaker\s+(?:surrogate|descriptive)\s+claim|"
    r"cannot\s+test\s+the\s+accepted\s+hypothesis[,\s]+so\s+(?:instead\s+)?(?:report|summarize|describe))\b",
    re.IGNORECASE,
)


def normalize_content_stem(token: str) -> str:
    word = token.strip().lower()
    for suffix in ("ization", "isation", "ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def extract_content_tokens(value: Any, *, min_len: int = 4) -> set[str]:
    """Extract normalized domain-agnostic content stems from text or structured JSON."""
    if value is None:
        return set()
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    tokens: set[str] = set()
    for raw in re.findall(r"[a-zA-Z][a-zA-Z0-9_]{2,}", value.lower()):
        for part in raw.split("_"):
            if len(part) < min_len or part in _CONTENT_STOPWORDS:
                continue
            stem = normalize_content_stem(part)
            if len(stem) >= 3 and stem not in _CONTENT_STOPWORDS:
                tokens.add(stem)
    return tokens


def compute_dag_ancestors(steps: Any) -> Dict[int, set[int]]:
    """Return {step_id: {upstream_step_ids_including_self}} over explicit step_output edges."""
    if not isinstance(steps, list):
        return {}
    producer_by_output: Dict[str, int] = {}
    valid_ids: set[int] = set()
    for step in steps:
        if not isinstance(step, dict):
            continue
        sid = step.get("id")
        if not isinstance(sid, int) or isinstance(sid, bool):
            continue
        valid_ids.add(sid)
        for out in step.get("outputs") or []:
            if isinstance(out, dict) and str(out.get("id") or "").strip():
                producer_by_output[str(out["id"]).strip()] = sid

    parents: Dict[int, set[int]] = {sid: set() for sid in valid_ids}
    for step in steps:
        if not isinstance(step, dict):
            continue
        sid = step.get("id")
        if not isinstance(sid, int) or isinstance(sid, bool) or sid not in valid_ids:
            continue
        for inp in step.get("inputs") or []:
            if not isinstance(inp, dict) or inp.get("source_kind") != "step_output":
                continue
            prod = producer_by_output.get(str(inp.get("source_id") or "").strip())
            if prod is not None and prod != sid:
                parents[sid].add(prod)

    ancestors: Dict[int, set[int]] = {}
    for sid in valid_ids:
        visited: set[int] = {sid}
        stack = list(parents.get(sid, ()))
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(parents.get(cur, ()))
        ancestors[sid] = visited
    return ancestors


def _normalize_date_bound(raw: Any, *, is_end: bool) -> Optional[str]:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if not text:
        return None
    if is_end and _PRESENT_TOKEN_RE.fullmatch(text):
        return "2099-12-31"
    m = _YEAR_OR_ISO_DATE_RE.search(text)
    if not m:
        return None
    year = m.group(1)
    month = m.group(2) or ("12" if is_end else "01")
    if m.group(3):
        day = m.group(3)
    elif is_end:
        day = "28" if month == "02" else ("30" if month in {"04", "06", "09", "11"} else "31")
    else:
        day = "01"
    return f"{year}-{month}-{day}"


def _parse_temporal_value(value: Any) -> Optional[Tuple[str, str]]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, dict):
        start = _normalize_date_bound(
            value.get("start") or value.get("start_date") or value.get("begin"),
            is_end=False,
        )
        end_raw = value.get("end") or value.get("end_date") or value.get("finish")
        end = (
            "2099-12-31"
            if end_raw is None and start is not None and _PRESENT_TOKEN_RE.search(json.dumps(value))
            else _normalize_date_bound(end_raw, is_end=True)
        )
        if start and end and start <= end:
            return (start, end)
        interval = value.get("interval")
        if isinstance(interval, list) and interval:
            inner = interval[0] if isinstance(interval[0], list) else interval
            return _parse_temporal_value(inner)
        return None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        start = _normalize_date_bound(value[0], is_end=False)
        end = "2099-12-31" if value[1] is None and start else _normalize_date_bound(value[1], is_end=True)
        if start and end and start <= end:
            return (start, end)
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        matches = list(_YEAR_OR_ISO_DATE_RE.finditer(text))
        has_present = bool(_PRESENT_TOKEN_RE.search(text))
        if len(matches) >= 2:
            start = _normalize_date_bound(matches[0].group(0), is_end=False)
            end = "2099-12-31" if has_present else _normalize_date_bound(matches[-1].group(0), is_end=True)
            if start and end and start <= end:
                return (start, end)
        elif len(matches) == 1 and has_present:
            start = _normalize_date_bound(matches[0].group(0), is_end=False)
            if start:
                return (start, "2099-12-31")
        elif len(matches) == 1 and re.fullmatch(r"(?:19|20)\d{2}", text):
            start = _normalize_date_bound(text, is_end=False)
            end = _normalize_date_bound(text, is_end=True)
            if start and end:
                return (start, end)
    return None


def extract_temporal_interval(payload: Any) -> Optional[Tuple[str, str]]:
    """Extract normalized (YYYY-MM-DD, YYYY-MM-DD) temporal coverage from a dataset or card."""
    if not isinstance(payload, dict):
        return _parse_temporal_value(payload)
    keys = (
        "temporal_coverage",
        "temporal_extent",
        "time_range",
        "temporal_range",
        "date_range",
        "period",
    )
    for container in _iter_dataset_containers(payload):
        for key in keys:
            if key in container:
                parsed = _parse_temporal_value(container.get(key))
                if parsed is not None:
                    return parsed
        if "start_date" in container or "end_date" in container:
            parsed = _parse_temporal_value({
                "start": container.get("start_date"),
                "end": container.get("end_date"),
            })
            if parsed is not None:
                return parsed
    return None


def intervals_overlap(
    interval_a: Optional[Tuple[str, str]],
    interval_b: Optional[Tuple[str, str]],
) -> bool:
    """Return False only when both intervals are known and strictly disjoint."""
    if interval_a is None or interval_b is None:
        return True
    return interval_a[0] <= interval_b[1] and interval_b[0] <= interval_a[1]


def is_static_physiographic_dataset(payload: Any) -> bool:
    """Return whether a dataset represents static terrain/substrate/boundary structure."""
    if not isinstance(payload, dict):
        return False
    for container in _iter_dataset_containers(payload):
        if container.get("is_static") is True:
            return True
        modality = str(container.get("modality") or container.get("type") or "").lower()
        if "timeseries" in modality or "time_series" in modality:
            return False
    text = _collect_text_fragments(payload, limit=16)
    return bool(text and _STATIC_PHYSIOGRAPHIC_RE.search(text))


def _parse_bbox_value(value: Any) -> Optional[Tuple[float, float, float, float]]:
    if isinstance(value, dict):
        if "coordinates" in value:
            inner = _parse_bbox_value(value.get("coordinates"))
            if inner is not None:
                return inner
        if "bbox" in value:
            inner = _parse_bbox_value(value.get("bbox"))
            if inner is not None:
                return inner
        key_sets = (
            ("min_lon", "min_lat", "max_lon", "max_lat"),
            ("west", "south", "east", "north"),
            ("xmin", "ymin", "xmax", "ymax"),
        )
        for k_w, k_s, k_e, k_n in key_sets:
            if all(k in value for k in (k_w, k_s, k_e, k_n)):
                try:
                    w, s, e, n = (
                        float(value[k_w]),
                        float(value[k_s]),
                        float(value[k_e]),
                        float(value[k_n]),
                    )
                    if -180.0 <= w <= e <= 180.0 and -90.0 <= s <= n <= 90.0:
                        return (w, s, e, n)
                except (TypeError, ValueError):
                    pass
        return None
    if isinstance(value, (list, tuple)):
        if len(value) == 1 and isinstance(value[0], (list, tuple)):
            return _parse_bbox_value(value[0])
        if len(value) == 4 and not any(isinstance(v, bool) for v in value):
            try:
                w, s, e, n = (float(value[0]), float(value[1]), float(value[2]), float(value[3]))
                if -180.0 <= w <= e <= 180.0 and -90.0 <= s <= n <= 90.0:
                    return (w, s, e, n)
            except (TypeError, ValueError):
                return None
    return None


def extract_spatial_bbox(payload: Any) -> Optional[Tuple[float, float, float, float]]:
    """Extract geographic bounding box (west, south, east, north) in degrees when available."""
    if not isinstance(payload, dict):
        return _parse_bbox_value(payload)
    keys = ("spatial_bbox", "bbox", "spatial_coverage", "spatial_extent", "bounds")
    for container in _iter_dataset_containers(payload):
        for key in keys:
            if key in container:
                parsed = _parse_bbox_value(container.get(key))
                if parsed is not None:
                    return parsed
    return None


def bboxes_overlap(
    bbox_a: Optional[Tuple[float, float, float, float]],
    bbox_b: Optional[Tuple[float, float, float, float]],
) -> bool:
    """Return False only when both geographic bounding boxes are known and disjoint."""
    if bbox_a is None or bbox_b is None:
        return True
    return (
        bbox_a[0] <= bbox_b[2]
        and bbox_b[0] <= bbox_a[2]
        and bbox_a[1] <= bbox_b[3]
        and bbox_b[1] <= bbox_a[3]
    )


def extract_dataset_cadence_days(payload: Any) -> Optional[float]:
    """Extract temporal cadence in days from temporal_resolution or detail.cadence."""
    if not isinstance(payload, dict):
        return None
    for container in _iter_dataset_containers(payload):
        for key in ("temporal_resolution", "cadence", "temporal_unit"):
            raw = container.get(key)
            if isinstance(raw, dict):
                unit = str(raw.get("unit") or "").strip().lower()
                interval = raw.get("interval", 1)
                if unit in _CADENCE_UNIT_DAYS and isinstance(interval, (int, float)) and not isinstance(interval, bool) and interval > 0:
                    return float(interval) * _CADENCE_UNIT_DAYS[unit]
            elif isinstance(raw, str) and raw.strip():
                text = raw.strip().lower()
                if text in _CADENCE_UNIT_DAYS:
                    return _CADENCE_UNIT_DAYS[text]
                m = re.match(r"^([\d.]+)\s*[-\s]?(hour|hours|day|days|month|months|year|years)\b", text)
                if m:
                    return float(m.group(1)) * _CADENCE_UNIT_DAYS[m.group(2)]
    return None


def _normalize_asset_identifier(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    text = re.sub(r"^(?:GEE|LOCAL|NASA_CMR|STAC|API|PLANETARY_COMPUTER|EARTH_SEARCH):", "", text, flags=re.IGNORECASE)
    return text.strip().casefold()


def extract_base_asset_identifiers(dataset_info: Any) -> set[str]:
    """Collect normalized asset IDs and data paths belonging to the task's base dataset."""
    if not isinstance(dataset_info, dict):
        return set()
    # Exclude required_datasets / resolved_datasets so we only inspect the base asset.
    base_only = {
        k: v for k, v in dataset_info.items()
        if k not in {"required_datasets", "resolved_datasets", "retrieved_datasets"}
    }
    ids: set[str] = set()
    for container in _iter_dataset_containers(base_only):
        for key in ("gee_asset_id", "anchor_asset_id", "dataset_id", "data_path", "source", "ee_id", "id"):
            val = container.get(key)
            if isinstance(val, str):
                norm = _normalize_asset_identifier(val)
                if norm and norm not in {"base_dataset", "primary_dataset"}:
                    ids.add(norm)
        raster_content = container.get("raster_content")
        if isinstance(raster_content, dict):
            norm = _normalize_asset_identifier(raster_content.get("gee_asset_id"))
            if norm:
                ids.add(norm)
    return ids


def base_band_unit_evidence(dataset_info: Any) -> str:
    """Supplement missing STAC units only for exact catalog product and native band matches."""
    from ..tools.dataset_detail_enricher import DatasetDetailEnricher, DEFAULT_OFFICIAL_DIR

    ids = extract_base_asset_identifiers(dataset_info)
    evidence = {}
    units_file = Path(__file__).resolve().parents[1] / "data" / "verified_band_units.json"
    for asset, entry in json.loads(units_file.read_text(encoding="utf-8")).items():
        if asset.casefold() not in ids:
            continue
        path = DEFAULT_OFFICIAL_DIR / DatasetDetailEnricher.official_filename(asset)
        if not path.is_file():
            continue
        catalog = json.loads(path.read_text(encoding="utf-8"))
        if catalog.get("id") != asset:
            continue
        summaries = catalog.get("summaries") or {}
        native = {key for key, value in summaries.items() if isinstance(value, dict)
                  and ("minimum" in value or "maximum" in value)}
        native.update(band.get("name") for band in summaries.get("eo:bands", []) if isinstance(band, dict))
        fields = {name: unit for unit, names in entry["units"].items() for name in names if name in native}
        if fields:
            evidence[asset] = {"source": entry["source"], "units": fields}
    if not evidence:
        return ""
    return ("\nVerified base band units (partial). Check suggested replacements against these "
            "units. Equal units alone do not imply the same physical quantity.\n"
            + json.dumps(evidence, separators=(",", ":")) + "\n")


def infer_canonical_observables(text: Any) -> set[str]:
    """Infer canonical observable categories mentioned affirmatively in text."""
    raw = str(text or "").strip()
    if not raw:
        return set()
    matched: set[str] = set()
    for pattern, canonical in _CANONICAL_CAPABILITY_OBSERVABLES:
        if _has_affirmative_match(pattern, raw):
            matched.add(canonical)
    return matched


def evaluate_bound_dataset_fit(
    *,
    requirement: Dict[str, Any],
    resolved_dataset: Optional[Dict[str, Any]],
    dataset_info: Optional[Dict[str, Any]] = None,
    manifest_entry: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Independently check whether an actual bound dataset fits role, spatiotemporal overlap, and resolution."""
    if not isinstance(requirement, dict):
        return []
    req_id = str(requirement.get("id") or "unknown").strip()
    role = str(requirement.get("scientific_role") or "").strip()
    bound: Dict[str, Any] = {}
    if isinstance(resolved_dataset, dict) and resolved_dataset:
        bound = resolved_dataset
    elif isinstance(requirement.get("resolved_dataset"), dict) and requirement.get("resolved_dataset"):
        bound = requirement["resolved_dataset"]
    elif isinstance((requirement.get("dataset_binding_proof") or {}).get("resolved_dataset"), dict):
        bound = requirement["dataset_binding_proof"]["resolved_dataset"]
    elif isinstance(manifest_entry, dict) and manifest_entry:
        bound = manifest_entry

    if not bound:
        return []

    bound_id = str(bound.get("id") or bound.get("ee_id") or bound.get("source") or "").strip()
    norm_bound_id = _normalize_asset_identifier(bound_id)
    issues: List[Dict[str, Any]] = []

    # 1. Circular base-dataset duplication for independent observation / calibration reference
    # Allow legitimate multi-band / multi-channel orthogonal observations or independent held-out sample/period splits.
    base_ids = extract_base_asset_identifiers(dataset_info)
    if (
        norm_bound_id
        and norm_bound_id in base_ids
        and role in {"independent_observation", "calibration_reference"}
    ):
        req_context_text = " ".join(
            str(requirement.get(k) or "")
            for k in ("name", "research_justification", "binding_notes")
        )
        has_independent_split_or_channel = bool(
            _OUT_OF_SAMPLE_SPLIT_RE.search(req_context_text)
            or _INDEPENDENT_CHANNEL_RE.search(req_context_text)
        )
        if not has_independent_split_or_channel and isinstance(dataset_info, dict):
            base_primary_var = str(
                (dataset_info.get("base_dataset") or {}).get("primary_variable")
                or (dataset_info.get("base_dataset") or {}).get("target_variable")
                or dataset_info.get("primary_variable")
                or ""
            ).strip()
            req_frozen_obs = (requirement.get("frozen_constraints") or {}).get("observable")
            if base_primary_var and req_frozen_obs:
                base_var_tokens = extract_content_tokens(base_primary_var, min_len=3)
                req_obs_tokens = extract_content_tokens(req_frozen_obs, min_len=3)
                if base_var_tokens and req_obs_tokens and base_var_tokens.isdisjoint(req_obs_tokens):
                    has_independent_split_or_channel = True
        if not has_independent_split_or_channel:
            issues.append({
                "code": "circular_duplicate_base_dataset",
                "requirement_id": req_id,
                "rejected_dataset_id": bound_id,
                "scientific_role": role,
                "message": (
                    f"Requirement {req_id} ({role}) is bound to {bound_id}, which duplicates "
                    "the base dataset without an orthogonal observation channel or independent held-out split."
                ),
            })

    # 2. Observable / physical-quantity closure against actual bound metadata
    req_claim_text = str(requirement.get("name") or "")
    req_notes_text = str(requirement.get("binding_notes") or "")
    req_frozen_obs = (requirement.get("frozen_constraints") or {}).get("observable")
    bound_obs_text = _candidate_physical_quantity_text(bound, [])
    if bound_obs_text:
        unclosed = check_physical_quantity_closure(
            req_claim_text,
            bound_obs_text,
            binding_notes=req_notes_text,
        )
        if unclosed:
            issues.append({
                "code": "observable_role_mismatch",
                "requirement_id": req_id,
                "rejected_dataset_id": bound_id,
                "scientific_role": role,
                "message": (
                    f"Bound dataset {bound_id} for {req_id} ({role}) does not close claimed "
                    f"physical quantity {unclosed} in actual product metadata."
                ),
            })
        else:
            req_canon = infer_canonical_observables(
                f"{req_claim_text} {json.dumps(req_frozen_obs, ensure_ascii=False) if req_frozen_obs else ''}"
            )
            bound_canon = infer_canonical_observables(bound_obs_text)
            if req_canon and bound_canon and req_canon.isdisjoint(bound_canon):
                issues.append({
                    "code": "observable_role_mismatch",
                    "requirement_id": req_id,
                    "rejected_dataset_id": bound_id,
                    "scientific_role": role,
                    "message": (
                        f"Bound dataset {bound_id} measures {sorted(bound_canon)}, which mismatches "
                        f"required observable {sorted(req_canon)} for {req_id} ({role})."
                    ),
                })

    # 3. Temporal overlap check (skip static terrain/substrate when temporal_requirement_level=not_required)
    base_only = (
        {k: v for k, v in dataset_info.items() if k not in {"required_datasets", "resolved_datasets"}}
        if isinstance(dataset_info, dict)
        else {}
    )
    base_interval = extract_temporal_interval(base_only)
    req_interval = _parse_temporal_value(requirement.get("temporal_coverage"))
    target_interval = req_interval or base_interval
    # A contemporaneous independent observation must also intersect the
    # study period. A historical baseline or held-out split need not.
    if (role == "independent_observation" and base_interval and req_interval
            and not intervals_overlap(req_interval, base_interval)
            and not _OUT_OF_SAMPLE_SPLIT_RE.search(f"{req_claim_text} {req_notes_text}")):
        target_interval = base_interval
    bound_interval = extract_temporal_interval(bound) or _parse_temporal_value(
        (bound.get("constraint_report") or {}).get("catalog_window")
    )
    temporal_level = str(requirement.get("temporal_requirement_level") or "").strip()
    is_static = is_static_physiographic_dataset(bound) and temporal_level == "not_required"
    if target_interval and bound_interval and not is_static and not intervals_overlap(target_interval, bound_interval):
        issues.append({
            "code": "temporal_no_overlap",
            "requirement_id": req_id,
            "rejected_dataset_id": bound_id,
            "scientific_role": role,
            "required_temporal_overlap": f"{target_interval[0]}..{target_interval[1]}",
            "message": (
                f"Bound dataset {bound_id} for {req_id} covers {bound_interval[0]}..{bound_interval[1]}, "
                f"which does not overlap required analysis period {target_interval[0]}..{target_interval[1]}."
            ),
        })

    # 4. Spatial bbox / region / physical-domain fit
    base_bbox = extract_spatial_bbox(base_only)
    bound_bbox = extract_spatial_bbox(bound)
    if base_bbox and bound_bbox and not bboxes_overlap(base_bbox, bound_bbox):
        issues.append({
            "code": "spatial_no_overlap",
            "requirement_id": req_id,
            "rejected_dataset_id": bound_id,
            "scientific_role": role,
            "required_spatial_overlap": json.dumps(list(base_bbox)),
            "message": (
                f"Bound dataset {bound_id} spatial extent {list(bound_bbox)} is disjoint "
                f"from study spatial extent {list(base_bbox)}."
            ),
        })
    constraint_report = (
        bound.get("constraint_report")
        or (manifest_entry or {}).get("constraint_report")
        or {}
    )
    if isinstance(constraint_report, dict) and str(constraint_report.get("region_match") or "").lower() == "conflict":
        issues.append({
            "code": "spatial_region_conflict",
            "requirement_id": req_id,
            "rejected_dataset_id": bound_id,
            "scientific_role": role,
            "message": f"Bound dataset {bound_id} has a geographic region conflict with {req_id}.",
        })

    if role != "bridge_table" and base_only:
        _, rejected = filter_candidate_datasets([bound], base_only)
        if rejected:
            for reason in rejected[0].get("reasons", []):
                if reason.startswith("physical_domain_mismatch:"):
                    issues.append({
                        "code": "physical_domain_mismatch",
                        "requirement_id": req_id,
                        "rejected_dataset_id": bound_id,
                        "scientific_role": role,
                        "message": f"Bound dataset {bound_id} fails physical domain check ({reason}).",
                    })

    # A candidate/base ratio is a search heuristic, not an analysis grid.
    # Only compare the bound product against the observation's own scale.
    # Temporal cadence compatibility
    req_cadence = extract_dataset_cadence_days(requirement)
    bound_cadence = extract_dataset_cadence_days(bound)
    if (
        temporal_level == "coverage_and_resolution"
        and req_cadence is not None
        and bound_cadence is not None
        and bound_cadence > req_cadence * 1.5
    ):
        issues.append({
            "code": "temporal_resolution_mismatch",
            "requirement_id": req_id,
            "rejected_dataset_id": bound_id,
            "scientific_role": role,
            "message": (
                f"Bound dataset {bound_id} temporal cadence (~{bound_cadence:g}d) is coarser "
                f"than required cadence (~{req_cadence:g}d)."
            ),
        })

    return issues


def collect_rejected_dataset_identifiers(
    plan_refinement_feedback: Optional[Dict[str, Any]],
    previous_required_datasets: Optional[List[Dict[str, Any]]] = None,
) -> set[str]:
    """Collect normalized product/asset identifiers rejected by Refinement dataset_actions."""
    if not isinstance(plan_refinement_feedback, dict):
        return set()
    actions = plan_refinement_feedback.get("dataset_actions") or []
    if not isinstance(actions, list) or not actions:
        return set()

    rejected: set[str] = set()
    targeted_req_ids: set[str] = set()
    replace_re = re.compile(
        r"^\s*(?:please\s+)?(?:remove|drop|delete|replace|swap|substitute|change|modify|update|revise|reselect)(?![a-z0-9])",
        re.IGNORECASE,
    )
    for action in actions:
        if not isinstance(action, dict):
            continue
        for key in ("rejected_dataset_id", "rejected_id"):
            norm = _normalize_asset_identifier(action.get(key))
            if norm:
                rejected.add(norm)
        for key in ("requirement_id", "dataset_id", "id"):
            val = str(action.get(key) or "").strip().casefold()
            if val:
                targeted_req_ids.add(val)
        intent = str(action.get("action") or "")
        match = replace_re.search(intent)
        if match:
            target_span = re.split(
                r"\s+(?:with|using|to|by|instead of|for\s+a)\s+",
                intent[match.end():],
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            for prev in previous_required_datasets or []:
                if not isinstance(prev, dict):
                    continue
                prev_id = str(prev.get("id") or "").strip()
                resolved = prev.get("resolved_dataset") or (prev.get("dataset_binding_proof") or {}).get("resolved_dataset") or {}
                res_id = str(resolved.get("id") or resolved.get("ee_id") or "").strip()
                for token in (prev_id, res_id, str(prev.get("name") or "").strip()):
                    if token and re.search(rf"(?<![\w/]){re.escape(token)}(?![\w/])", target_span, re.IGNORECASE):
                        if prev_id:
                            targeted_req_ids.add(prev_id.casefold())
                        if res_id:
                            rejected.add(_normalize_asset_identifier(res_id))

    for prev in previous_required_datasets or []:
        if not isinstance(prev, dict):
            continue
        prev_id = str(prev.get("id") or "").strip().casefold()
        if prev_id and prev_id in targeted_req_ids:
            resolved = prev.get("resolved_dataset") or (prev.get("dataset_binding_proof") or {}).get("resolved_dataset") or {}
            if isinstance(resolved, dict):
                norm = _normalize_asset_identifier(resolved.get("id") or resolved.get("ee_id"))
                if norm:
                    rejected.add(norm)
    return rejected


def filter_reselection_candidates(
    candidates: Any,
    dataset_info: Optional[Dict[str, Any]] = None,
    *,
    plan_refinement_feedback: Optional[Dict[str, Any]] = None,
    previous_required_datasets: Optional[List[Dict[str, Any]]] = None,
    preserve_order: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Filter and rank candidate datasets by rejected IDs, role/observable, spatiotemporal overlap, and resolution."""
    kept, rejected = filter_candidate_datasets(candidates, dataset_info)
    if not kept:
        return [], rejected

    rejected_ids = collect_rejected_dataset_identifiers(
        plan_refinement_feedback,
        previous_required_datasets,
    )
    base_only = (
        {k: v for k, v in dataset_info.items() if k not in {"required_datasets", "resolved_datasets"}}
        if isinstance(dataset_info, dict)
        else {}
    )
    base_interval = extract_temporal_interval(base_only)
    base_bbox = extract_spatial_bbox(base_only)

    actions = (
        (plan_refinement_feedback or {}).get("dataset_actions") or []
        if isinstance(plan_refinement_feedback, dict)
        else []
    )
    action_intervals = [
        parsed
        for item in actions
        if isinstance(item, dict)
        and (parsed := _parse_temporal_value(item.get("required_temporal_overlap"))) is not None
    ]
    action_max_res_list = [
        res
        for item in actions
        if isinstance(item, dict)
        and (res := _parse_any_resolution_meters(item.get("required_spatial_resolution"))) is not None
    ]
    max_requested_res_m = min(action_max_res_list) if action_max_res_list else None
    action_tokens = extract_content_tokens([
        (
            item.get("action"),
            item.get("reason"),
            item.get("scientific_role"),
            item.get("search_queries"),
        )
        for item in actions
        if isinstance(item, dict)
    ])

    final_kept: List[Tuple[Tuple[int, int, int], int, Dict[str, Any]]] = []
    for idx, cand in enumerate(kept):
        cand_id = str(cand.get("id") or cand.get("ee_id") or "").strip()
        norm_id = _normalize_asset_identifier(cand_id)
        reasons: List[str] = []
        if norm_id and norm_id in rejected_ids:
            reasons.append("rejected_by_refinement_feedback")

        cand_interval = extract_temporal_interval(cand)
        is_static = is_static_physiographic_dataset(cand)
        required_intervals = action_intervals or ([base_interval] if base_interval else [])
        if cand_interval and required_intervals and not is_static:
            if not any(intervals_overlap(req_iv, cand_interval) for req_iv in required_intervals):
                reasons.append(f"temporal_no_overlap:{cand_interval[0]}..{cand_interval[1]}")

        cand_bbox = extract_spatial_bbox(cand)
        if base_bbox and cand_bbox and not bboxes_overlap(base_bbox, cand_bbox):
            reasons.append("spatial_bbox_no_overlap")

        cand_res_m = extract_dataset_resolution_meters(cand)
        if (
            max_requested_res_m is not None
            and cand_res_m is not None
            and cand_res_m > max(max_requested_res_m * 2.0, max_requested_res_m + 100.0)
        ):
            reasons.append(
                f"spatial_resolution_exceeds_requested:{cand_res_m:g}m>{max_requested_res_m:g}m"
            )

        if reasons:
            rejected.append({
                "id": cand_id,
                "title": str(cand.get("title") or ""),
                "reasons": reasons,
            })
            continue

        cand_tokens = extract_content_tokens(_collect_text_fragments(cand, limit=16))
        token_score = len(cand_tokens & action_tokens) if action_tokens else 0
        temporal_verified = 1 if (cand_interval and required_intervals and any(intervals_overlap(r, cand_interval) for r in required_intervals)) else 0
        res_verified = 1 if cand_res_m is not None else 0
        final_kept.append(((1 if token_score > 0 else 0, temporal_verified + res_verified, token_score), -idx, cand))

    if actions and not preserve_order:
        final_kept.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [row[2] for row in final_kept], rejected


def _detect_circular_proxy_lineage_issues(
    steps: List[Dict[str, Any]],
    scientific_test_design: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Trace actual step_output DAG lineage for circular proxy calibration or validation."""
    issues: List[Dict[str, Any]] = []
    ancestors = compute_dag_ancestors(steps)
    step_by_id: Dict[int, Dict[str, Any]] = {}
    hypothesis_test_ids: set[int] = set()
    split_step_ids: set[int] = set()
    outcome_only_step_ids: set[int] = set()
    proxy_build_step_ids: set[int] = set()

    for step in steps:
        if not isinstance(step, dict):
            continue
        sid = step.get("id")
        if not isinstance(sid, int) or isinstance(sid, bool):
            continue
        step_by_id[sid] = step
        outputs = step.get("outputs") or []
        out_role = outputs[0].get("role") if outputs and isinstance(outputs[0], dict) else ""
        out_id = str(outputs[0].get("id") or "").lower() if outputs and isinstance(outputs[0], dict) else ""
        text = f"{step.get('step_name') or ''} {step.get('description') or ''}"
        if out_role == "hypothesis_test":
            hypothesis_test_ids.add(sid)
        if _OUT_OF_SAMPLE_SPLIT_RE.search(text):
            split_step_ids.add(sid)
        if (
            re.search(r"(?:^|_)(?:target_outcome|dependent_variable|outcome_series|response_target)(?:_|$)", out_id)
            and not re.search(r"(?:^|_)(?:train|calib\w*|split|fold)(?:_|$)", out_id)
        ):
            outcome_only_step_ids.add(sid)
        if (
            re.search(r"(?:^|_)(?:proxy|surrogate_index)(?:_|$)", out_id)
            or re.search(r"\b(?:construct|calibrate|fit|compute|derive)\s+(?:the\s+)?proxy\b", text, re.IGNORECASE)
        ):
            proxy_build_step_ids.add(sid)

    design_m_ids: set[int] = set()
    design_t_ids: set[int] = set()
    if isinstance(scientific_test_design, dict):
        m_design = scientific_test_design.get("measurement_design") or {}
        h_test = scientific_test_design.get("hypothesis_test") or {}
        design_m_ids = {s for s in (m_design.get("measurement_step_ids") or []) if isinstance(s, int) and not isinstance(s, bool)}
        design_t_ids = {s for s in (h_test.get("test_step_ids") or []) if isinstance(s, int) and not isinstance(s, bool)}

    all_test_ids = hypothesis_test_ids | (design_t_ids & set(step_by_id))

    # Lineage cycle 1: a proxy validation / measurement step consumes the hypothesis_test output artifact
    for sid, step in step_by_id.items():
        if sid in hypothesis_test_ids:
            continue
        ups = ancestors.get(sid, set()) - {sid}
        consumed_tests = sorted(ups & hypothesis_test_ids)
        if not consumed_tests:
            continue
        outputs = step.get("outputs") or []
        out_role = outputs[0].get("role") if outputs and isinstance(outputs[0], dict) else ""
        text = f"{step.get('step_name') or ''} {step.get('description') or ''}"
        claims_proxy_validation = (
            sid in design_m_ids
            or (
                out_role == "validation"
                and re.search(r"\b(?:validat\w*|verif\w*|calibrat\w*|confirm\w*)\s+(?:the\s+)?proxy\b", text, re.IGNORECASE)
                and not _CLAUSE_NEGATION_RE.search(text)
            )
        )
        if claims_proxy_validation:
            issues.append({
                "code": "circular_proxy_self_validation",
                "step_id": sid,
                "source_step_id": consumed_tests[0],
                "message": (
                    f"step {sid} claims to validate/calibrate the proxy while consuming "
                    f"hypothesis_test output from step {consumed_tests[0]} in its input lineage. Move proxy verification upstream using independent observations or a held-out split. Feed the verified measurement into the test, not the reverse."
                ),
            })

    # Lineage cycle 2: unsplit target-outcome artifact feeds proxy construction, and both feed the same hypothesis test
    for p_sid in sorted(proxy_build_step_ids):
        p_anc = ancestors.get(p_sid, set())
        if p_anc & split_step_ids:
            continue
        leaked_outcomes = sorted((p_anc - {p_sid}) & outcome_only_step_ids)
        if not leaked_outcomes:
            continue
        for t_sid in sorted(all_test_ids):
            t_anc = ancestors.get(t_sid, set())
            if p_sid in t_anc and leaked_outcomes[0] in t_anc and not (t_anc & split_step_ids):
                issues.append({
                    "code": "circular_proxy_definition",
                    "step_id": p_sid,
                    "source_step_id": leaked_outcomes[0],
                    "message": (
                        f"step {p_sid} constructs/calibrates a proxy from target outcome step "
                        f"{leaked_outcomes[0]} without a held-out split, and both feed test step {t_sid}."
                    ),
                })
                break

    return issues


def detect_circular_proxy_and_grouping_issues(
    steps: Any,
    *,
    scientific_test_design: Optional[Dict[str, Any]] = None,
    required_datasets: Optional[List[Dict[str, Any]]] = None,
    dataset_info: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Detect circular outcome-quantile grouping, outcome-derived/same-sample-calibrated proxies, and self-referential proxy validation."""
    issues: List[Dict[str, Any]] = []

    # 1. Check structured scientific_test_design measurement_design (negation-safe)
    if isinstance(scientific_test_design, dict):
        m_design = scientific_test_design.get("measurement_design")
        if isinstance(m_design, dict):
            m_steps = [s for s in (m_design.get("measurement_step_ids") or []) if isinstance(s, int) and not isinstance(s, bool)]
            m_sid = m_steps[0] if m_steps else None
            ind_ver = str(m_design.get("independent_verification") or "")
            decisive_obs = str(m_design.get("decisive_observable") or "")
            risk_text = str(m_design.get("error_and_circularity_risk") or "")
            design_combined = ". ".join(part for part in (decisive_obs, ind_ver, risk_text) if part)

            if _has_affirmative_match(_SELF_REFERENTIAL_PROXY_VALIDATION_RE, design_combined):
                issues.append({
                    "code": "circular_proxy_self_validation",
                    "step_id": m_sid,
                    "message": (
                        "measurement_design validates the proxy using the main hypothesis test "
                        "outcome itself; specify an independent reference, calibration split, "
                        "orthogonal channel, or QA/error sensitivity check."
                    ),
                })
            if _has_affirmative_match(_DERIVED_FROM_TARGET_PROXY_RE, design_combined) and not _OUT_OF_SAMPLE_SPLIT_RE.search(design_combined):
                issues.append({
                    "code": "circular_proxy_definition",
                    "step_id": m_sid,
                    "message": (
                        "measurement_design defines or constructs the proxy directly from the "
                        "target outcome variable on the evaluated sample."
                    ),
                })
            elif _has_affirmative_match(_SAME_SAMPLE_PROXY_LEAKAGE_RE, design_combined) and not _OUT_OF_SAMPLE_SPLIT_RE.search(design_combined):
                issues.append({
                    "code": "circular_proxy_calibration_leakage",
                    "step_id": m_sid,
                    "message": (
                        "measurement_design calibrates/fits the proxy against the target outcome "
                        "on the full unsplit evaluation sample without a held-out split."
                    ),
                })

    # 2. Check required_datasets independent_observation / calibration_reference duplicating base_dataset
    for req in required_datasets or []:
        if not isinstance(req, dict):
            continue
        for fit_issue in evaluate_bound_dataset_fit(
            requirement=req,
            resolved_dataset=None,
            dataset_info=dataset_info,
        ):
            if fit_issue["code"] == "circular_duplicate_base_dataset":
                issues.append(fit_issue)

    if not isinstance(steps, list):
        return issues

    # # 3. Actual step descriptions & DAG input lineage checks
    # issues.extend(_detect_circular_proxy_lineage_issues(steps, scientific_test_design))

    quantile_vars_by_step: List[Tuple[Any, set[str]]] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        sid = step.get("id")
        desc = str(step.get("description") or "")
        if not desc:
            continue
        if _has_affirmative_match(_SELF_REFERENTIAL_PROXY_VALIDATION_RE, desc):
            issues.append({
                "code": "circular_proxy_self_validation",
                "step_id": sid,
                "message": (
                    f"step {sid} validates a proxy using the main hypothesis test result itself; "
                    "keep proxy calibration/validation independent of hypothesis acceptance."
                ),
            })
        if (
            (_has_affirmative_match(_SAME_SAMPLE_PROXY_LEAKAGE_RE, desc) or _has_affirmative_match(_DERIVED_FROM_TARGET_PROXY_RE, desc))
            and not _OUT_OF_SAMPLE_SPLIT_RE.search(desc)
        ):
            issues.append({
                "code": "circular_proxy_definition",
                "step_id": sid,
                "message": (
                    f"step {sid} defines or calibrates a proxy directly from the target outcome "
                    "on the unsplit evaluation sample; use an independent predictor, held-out "
                    "calibration split, orthogonal channel, or external reference."
                ),
            })

        vars_found: set[str] = set()
        for match in _QUANTILE_STRATIFY_RE.finditer(desc):
            prefix = desc[max(0, match.start() - 60) : match.start()]
            if _CLAUSE_NEGATION_RE.search(prefix):
                continue
            phrase = match.group(1).strip().lower()
            tokens = [t for t in re.findall(r"[a-z0-9_]+", phrase) if len(t) >= 3]
            if tokens:
                vars_found.add(tokens[-1].rstrip("s"))
        if vars_found:
            quantile_vars_by_step.append((sid, vars_found))

    if quantile_vars_by_step:
        for step in steps:
            if not isinstance(step, dict):
                continue
            outputs = step.get("outputs") or []
            is_test_step = any(
                isinstance(out, dict) and out.get("role") in {"hypothesis_test", "validation"}
                for out in outputs
            )
            if not is_test_step:
                continue
            desc = str(step.get("description") or "")
            if not desc:
                continue
            compared_spans = [m.group(1) for m in _OUTCOME_COMPARE_RE.finditer(desc)]
            if not compared_spans:
                continue
            compared_tokens = {
                t.rstrip("s")
                for span in compared_spans
                for t in re.findall(r"[a-z0-9_]+", span.lower())
                if len(t) >= 3
            }
            for src_id, vars_found in quantile_vars_by_step:
                overlap = sorted(vars_found & compared_tokens)
                if overlap:
                    issues.append({
                        "code": "circular_outcome_quantile_grouping",
                        "step_id": step.get("id"),
                        "source_step_id": src_id,
                        "message": (
                            f"step {step.get('id')} compares outcome term(s) {overlap} across groups "
                            f"defined by quantiles of the same variable (from step {src_id}); "
                            "group by independent predictors or pre-existing conditions instead"
                        ),
                    })
                    break
    return issues


def is_mechanistic_or_causal_idea(idea: Any) -> bool:
    """Return whether the accepted idea asserts a mechanism/directional effect rather than pure description."""
    if not isinstance(idea, dict) or not idea:
        return False
    idea_type = str(idea.get("idea_type") or "").strip().lower()
    if any(tok in idea_type for tok in ("descriptive", "characterization", "inventory")):
        return False
    mech = idea.get("theoretical_mechanism")
    hyp = idea.get("core_hypothesis")
    mech_chain = ""
    if isinstance(mech, dict):
        mech_chain = str(mech.get("mechanism_chain") or "").strip()
    elif isinstance(mech, str):
        mech_chain = mech.strip()
    competing = ""
    if isinstance(hyp, dict):
        competing = str(hyp.get("competing_prediction") or "").strip()
    if any(tok in idea_type for tok in ("mechanism", "causal", "process", "cross_domain")):
        return bool(mech_chain or competing)
    return bool(mech_chain and ("->" in mech_chain or "→" in mech_chain or competing))


def detect_claim_downgrade_issues(
    idea: Any,
    *,
    scientific_test_design: Optional[Dict[str, Any]] = None,
    steps: Any = None,
) -> List[Dict[str, Any]]:
    """Reject plans or designs that downgrade the accepted claim/scale to pretend a gap is solved."""
    issues: List[Dict[str, Any]] = []
    if isinstance(scientific_test_design, dict):
        anchor = scientific_test_design.get("claim_anchor")
        if isinstance(anchor, dict):
            claim_stmt = str(anchor.get("claim_statement") or "")
            target_scale = str(anchor.get("target_scale") or "")
            claim_type = str(anchor.get("claim_type") or "").strip().lower()
            if _has_affirmative_match(_EXPLICIT_CLAIM_DOWNGRADE_RE, f"{claim_stmt} {target_scale}"):
                issues.append({
                    "code": "scientific_design_claim_downgrade",
                    "message": (
                        "scientific_test_design.claim_anchor downgrades the accepted hypothesis or "
                        "coarsens its target scale instead of testing the anchored claim."
                    ),
                })
            elif claim_type == "descriptive" and is_mechanistic_or_causal_idea(idea):
                issues.append({
                    "code": "scientific_design_claim_type_downgrade",
                    "message": (
                        "scientific_test_design.claim_anchor downgrades a mechanistic/directional "
                        "accepted idea to claim_type='descriptive'; preserve the accepted claim "
                        "strength or fail explicitly if required observations are unavailable."
                    ),
                })

    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            text = f"{step.get('step_name') or ''} {step.get('description') or ''}"
            if _has_affirmative_match(_EXPLICIT_CLAIM_DOWNGRADE_RE, text):
                issues.append({
                    "code": "step_claim_downgrade",
                    "step_id": step.get("id"),
                    "message": (
                        f"step {step.get('id')} attempts to downgrade or replace the accepted "
                        "scientific claim/scale with a weaker descriptive surrogate."
                    ),
                })
    return issues


_STEP_PROXY_CHECK_OPERATION_RE = re.compile(
    r"\b(?:calibrat\w*|sensitiv\w*|perturbat\w*|placebo|uncertaint\w*|error[\s_-]+propagat\w*|"
    r"qa[\s_-]*(?:mask\w*|filter\w*|flag\w*|bit\w*|check\w*)|quality[\s_-]+(?:control|mask\w*|filter\w*|flag\w*)|"
    r"cloud[\s_-]+mask\w*|radiometric|residual[\s_-]+diagnostic\w*|robustness|null[\s_-]+(?:model|baseline)|"
    r"referenc[\s_-]+(?:check|compar\w*|validat\w*))\b",
    re.IGNORECASE,
)


def audit_proxy_verification_from_step_lineage(
    steps: Any,
    *,
    is_proxy: bool,
    required_datasets: Optional[List[Dict[str, Any]]] = None,
    dataset_info: Optional[Dict[str, Any]] = None,
    target_step_ids: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """Verify proxy checking from actual DAG inputs and step operations rather than self-reported prose."""
    if not is_proxy or not isinstance(steps, list) or not steps:
        return []
    # Only enforce on structured DAG plans with inputs/outputs
    if not any(isinstance(s, dict) and isinstance(s.get("inputs"), list) and isinstance(s.get("outputs"), list) for s in steps):
        return []

    # A control can discriminate mechanisms without measuring the proxy target.
    # A reused source needs an actual split or distinct channel in the steps.
    base_ids = extract_base_asset_identifiers(dataset_info)
    external_refs = set()
    for req in required_datasets or []:
        if not isinstance(req, dict) or req.get("scientific_role") not in {
            "independent_observation", "calibration_reference"
        }:
            continue
        bound = req.get("resolved_dataset") or (req.get("dataset_binding_proof") or {}).get("resolved_dataset") or {}
        asset = _normalize_asset_identifier(bound.get("id") or bound.get("ee_id") or bound.get("source"))
        if asset and asset not in base_ids and bound.get("resolution_source") != "primary_dataset":
            external_refs.add(req.get("id"))

    if target_step_ids:
        ancestors = compute_dag_ancestors(steps)
        relevant = set().union(*(ancestors.get(sid, set()) for sid in target_step_ids))
        steps = [step for step in steps if isinstance(step, dict) and step.get("id") in relevant]

    has_external_reference_lineage = False
    base_roles_seen: set[str] = set()
    has_split_in_steps = False
    has_orthogonal_channel_in_steps = False
    has_error_or_sensitivity_step = False

    for step in steps:
        if not isinstance(step, dict):
            continue
        for inp in step.get("inputs") or []:
            if not isinstance(inp, dict):
                continue
            sk = str(inp.get("source_kind") or "").strip()
            sid = str(inp.get("source_id") or "").strip()
            irole = str(inp.get("role") or "").strip().lower()
            if sk == "required_dataset" and sid in external_refs:
                has_external_reference_lineage = True
            elif sk == "base_dataset" and irole:
                base_roles_seen.add(irole)

        text = f"{step.get('step_name') or ''} {step.get('description') or ''}"
        if _OUT_OF_SAMPLE_SPLIT_RE.search(text):
            has_split_in_steps = True
        if _INDEPENDENT_CHANNEL_RE.search(text):
            has_orthogonal_channel_in_steps = True
        if _STEP_PROXY_CHECK_OPERATION_RE.search(text):
            has_error_or_sensitivity_step = True

    if len(base_roles_seen) >= 2 and any(
        any(tok in r for tok in ("reference", "calibration", "validation", "qa", "control", "thermal", "optical", "independent"))
        for r in base_roles_seen
    ):
        has_orthogonal_channel_in_steps = True

    if (
        has_external_reference_lineage
        or has_split_in_steps
        or has_orthogonal_channel_in_steps
        or has_error_or_sensitivity_step
    ):
        return []

    fallback_sid = (
        target_step_ids[0]
        if target_step_ids
        else next((s.get("id") for s in steps if isinstance(s, dict) and isinstance(s.get("id"), int)), None)
    )
    return [{
        "code": "unbacked_proxy_verification_in_steps",
        "step_id": fallback_sid,
        "message": (
            f"step {fallback_sid}: proxy measurement has no actual independent reference input, "
            "orthogonal channel/QA extraction, held-out calibration split, or sensitivity/error "
            "check in the executable step lineage (self-declared verification prose alone is insufficient)."
        ),
    }]

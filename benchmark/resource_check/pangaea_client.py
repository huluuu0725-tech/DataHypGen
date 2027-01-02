"""PANGAEA search and DOI metadata access, independent of the local catalog.

Search parameters follow the official pangaeapy PanQuery client. DataCite
relations retain their direction and type; they do not assert empirical use.
"""

import asyncio
from contextlib import asynccontextmanager
from html import unescape
import logging
import random
import re
import weakref
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import aiohttp

SEARCH_URL = "https://www.pangaea.de/advanced/search.php"
NS = {"d": "http://datacite.org/schema/kernel-4"}
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_MAX_RETRIES = 5
RETRY_BASE_DELAY_SECONDS = 1.0
MAX_CONCURRENT_REQUESTS = 2
DEFAULT_HEADERS = {"User-Agent": "DataHypGen-PangaeaClient/1.0"}
logger = logging.getLogger(__name__)

_REAL_CLIENT_SESSION = aiohttp.ClientSession
_LOOP_SEMAPHORES: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()
_LOOP_SESSIONS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, aiohttp.ClientSession]" = weakref.WeakKeyDictionary()


def _get_loop_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _LOOP_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
        _LOOP_SEMAPHORES[loop] = sem
    return sem


@asynccontextmanager
async def _pangaea_session():
    # If tests monkeypatch aiohttp.ClientSession, honor the patched factory directly.
    if aiohttp.ClientSession is not _REAL_CLIENT_SESSION:
        async with aiohttp.ClientSession(
            trust_env=True,
            headers=DEFAULT_HEADERS,
            timeout=aiohttp.ClientTimeout(total=45),
        ) as session:
            yield session
        return

    loop = asyncio.get_running_loop()
    session = _LOOP_SESSIONS.get(loop)
    if session is None or session.closed:
        connector = aiohttp.TCPConnector(limit=4, limit_per_host=MAX_CONCURRENT_REQUESTS, ttl_dns_cache=300)
        session = aiohttp.ClientSession(
            connector=connector,
            trust_env=True,
            headers=DEFAULT_HEADERS,
            timeout=aiohttp.ClientTimeout(total=45),
        )
        _LOOP_SESSIONS[loop] = session
    yield session


def normalize_pangaea_doi(value: str) -> str:
    value = re.sub(r"^(?:PANGAEA:|doi:|https?://(?:doi\.org|doi\.pangaea\.de)/)", "", value.strip(), flags=re.I)
    if value.isdigit():
        value = f"10.1594/PANGAEA.{value}"
    if not re.fullmatch(r"10\.1594/PANGAEA\.\d+", value, re.I):
        raise ValueError("Expected a PANGAEA dataset DOI or numeric dataset ID")
    return "10.1594/PANGAEA." + value.rsplit(".", 1)[1]


def parse_pangaea_metadata(xml: str) -> Dict[str, Any]:
    root = ET.fromstring(xml)
    def text(path):
        return (root.findtext(path, default="", namespaces=NS)).strip()
    doi = normalize_pangaea_doi(text("d:identifier"))
    relations = [
        {"source": doi, "relation_type": node.get("relationType", ""),
         "target": (node.text or "").strip(),
         "target_identifier_type": node.get("relatedIdentifierType", ""),
         "target_resource_type": node.get("resourceTypeGeneral", ""),
         "provenance": "PANGAEA DataCite metadata"}
        for node in root.findall("d:relatedIdentifiers/d:relatedIdentifier", NS)
    ]
    subjects = root.findall("d:subjects/d:subject", NS)
    boxes = []
    for node in root.findall("d:geoLocations/d:geoLocation/d:geoLocationBox", NS):
        values = [node.findtext("d:" + key, namespaces=NS) for key in
                  ("westBoundLongitude", "southBoundLatitude", "eastBoundLongitude", "northBoundLatitude")]
        if all(value is not None for value in values):
            boxes.append([float(value) for value in values])
    for node in root.findall("d:geoLocations/d:geoLocation/d:geoLocationPoint", NS):
        lon, lat = node.findtext("d:pointLongitude", namespaces=NS), node.findtext("d:pointLatitude", namespaces=NS)
        if lon is not None and lat is not None:
            boxes.append([float(lon), float(lat), float(lon), float(lat)])
    bbox = [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None
    collected = [node.text.strip() for node in root.findall("d:dates/d:date", NS)
                 if node.get("dateType") == "Collected" and node.text]
    intervals = [value.split("/", 1) for value in collected]
    rights = root.find("d:rightsList/d:rights", NS)
    url = f"https://doi.pangaea.de/{doi}"
    resource = root.find("d:resourceType", NS)
    resource_type = (resource.text or "").strip() if resource is not None else ""
    is_collection = "series" in resource_type.lower() or any(r["relation_type"] == "HasPart" for r in relations)
    formats = [(node.text or "").strip() for node in root.findall("d:formats/d:format", NS)]
    return {
        "id": doi, "doi": doi, "source": "PANGAEA",
        "type": "table" if "text/tab-separated-values" in formats else "dataset",
        "title": text("d:titles/d:title"), "provider": text("d:publisher"),
        "description": "\n".join(" ".join(node.itertext()).strip() for node in
                                    root.findall("d:descriptions/d:description", NS)),
        "tags": list(dict.fromkeys((node.text or "").strip() for node in subjects if node.text)),
        "parameters": [(node.text or "").strip() for node in subjects if node.get("subjectScheme") == "Parameter"],
        "bbox": bbox,
        "region_name": "; ".join((node.text or "").strip() for node in root.findall("d:geoLocations/d:geoLocation/d:geoLocationPlace", NS)),
        # Collection dates are not necessarily the time represented by the data.
        "start_date": "", "end_date": "",
        "collected_start": min((v[0] for v in intervals), default=""),
        "collected_end": max((v[-1] for v in intervals), default=""),
        "license": rights.get("rightsIdentifier", "") if rights is not None else "",
        "terms_of_use": rights.get("rightsURI", "") if rights is not None else "",
        "docs": url, "metadata_url": url + "?format=metadata_datacite4",
        "data_url": url + "?format=textfile" if not is_collection and "text/tab-separated-values" in formats else "",
        "is_collection": is_collection,
        "resource_type": resource_type, "formats": formats,
        "relations": relations,
        "access_note": "Data access must be verified separately; a DOI or metadata response does not establish unrestricted download access.",
    }


def sanitize_pangaea_query(query: str) -> str:
    """Strip Lucene syntax operators that trigger HTTP 500 on PANGAEA search.php."""
    cleaned = re.sub(r"[:()\[\]{}^~!*?\"\\]+", " ", str(query or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"^(?:(?:and|or|not)\b\s*)+", "", cleaned, flags=re.I)
    cleaned = re.sub(r"(?:\s*\b(?:and|or|not))+$", "", cleaned, flags=re.I)
    return cleaned.strip()


def _strip_html(fragment: str) -> str:
    with_breaks = re.sub(r"<br\s*/?>", "\n", str(fragment or ""), flags=re.I)
    without_tags = re.sub(r"<[^>]+>", " ", with_breaks)
    lines = [re.sub(r"\s+", " ", line).strip() for line in unescape(without_tags).splitlines()]
    return "\n".join(line for line in lines if line)


def parse_pangaea_search_hit(hit: Dict[str, Any]) -> Dict[str, Any]:
    """Build a degraded PANGAEA record from search.php hit payload when DOI metadata 503s."""
    doi = normalize_pangaea_doi(str(hit.get("URI") or ""))
    html_snippet = str(hit.get("html") or "")
    title = doi
    citation_match = re.search(
        r'<div\s+class="citation"[^>]*>.*?<a[^>]*>(.*?)</a>',
        html_snippet,
        flags=re.I | re.S,
    )
    if citation_match:
        citation_inner = citation_match.group(1)
        if "</strong>" in citation_inner.lower():
            parts = re.split(r"</strong>", citation_inner, maxsplit=1, flags=re.I)
            candidate_title = _strip_html(parts[-1])
        else:
            candidate_title = _strip_html(citation_inner)
        if candidate_title:
            title = candidate_title

    description = ""
    abstract_match = re.search(
        r'<td\s+class="title"[^>]*>\s*Abstract:\s*</td>\s*<td\s+class="content"[^>]*>(.*?)</td>',
        html_snippet,
        flags=re.I | re.S,
    )
    if abstract_match:
        description = _strip_html(abstract_match.group(1))

    url = f"https://doi.pangaea.de/{doi}"
    return {
        "id": doi,
        "doi": doi,
        "source": "PANGAEA",
        "type": "dataset",
        "title": title,
        "provider": "PANGAEA",
        "description": description,
        "tags": [],
        "parameters": [],
        "bbox": None,
        "region_name": "",
        "start_date": "",
        "end_date": "",
        "collected_start": "",
        "collected_end": "",
        "license": "",
        "terms_of_use": "",
        "docs": url,
        "metadata_url": url + "?format=metadata_datacite4",
        "data_url": "",
        "is_collection": False,
        "resource_type": "Dataset",
        "formats": [],
        "relations": [],
        "metadata_degraded": True,
        "access_note": (
            "Degraded from PANGAEA search snippet after DOI metadata endpoint failure; "
            "data access and full metadata must be verified separately."
        ),
    }


async def _get_with_retry(
    session: aiohttp.ClientSession,
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    as_json: bool = False,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> Any:
    last_exc: Optional[Exception] = None
    sem = _get_loop_semaphore()
    for attempt in range(1, max_retries + 1):
        delay = RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1)) * random.uniform(0.8, 1.25)
        retry_status = False
        try:
            async with sem:
                async with session.get(url, params=params) as response:
                    if (
                        response.status in RETRYABLE_STATUS_CODES
                        and attempt < max_retries
                    ):
                        retry_status = True
                    else:
                        response.raise_for_status()
                        if as_json:
                            return await response.json(content_type=None)
                        return await response.text()
        except aiohttp.ClientResponseError as exc:
            last_exc = exc
            if exc.status not in RETRYABLE_STATUS_CODES or attempt >= max_retries:
                raise
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
        if retry_status or attempt < max_retries:
            await asyncio.sleep(delay)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"PANGAEA request failed without exception: {url}")


async def _metadata(session, doi, *, max_retries: int = DEFAULT_MAX_RETRIES):
    normalized_doi = normalize_pangaea_doi(doi)
    url = f"https://doi.pangaea.de/{normalized_doi}"
    xml_text = await _get_with_retry(
        session,
        url,
        params={"format": "metadata_datacite4"},
        as_json=False,
        max_retries=max_retries,
    )
    record = parse_pangaea_metadata(xml_text)
    if record["doi"] != normalized_doi:
        raise ValueError("PANGAEA metadata returned a different dataset DOI")
    try:
        linked = await _get_with_retry(
            session,
            url,
            params={"format": "metadata_jsonld"},
            as_json=True,
            max_retries=max_retries,
        )
    except Exception as exc:
        logger.warning(
            "PANGAEA JSON-LD enrichment failed for %s (%s); keeping DataCite record",
            normalized_doi,
            exc,
        )
        return record
    return enrich_pangaea_links(record, linked)


def enrich_pangaea_links(record: Dict[str, Any], linked: Dict[str, Any]) -> Dict[str, Any]:
    def objects(value):
        if isinstance(value, list):
            return value
        return [value] if value is not None else []
    record["distributions"] = [
        {"url": item["contentUrl"], "format": item.get("encodingFormat", "")}
        for item in objects(linked.get("distribution"))
        if isinstance(item, dict) and isinstance(item.get("contentUrl"), str)
    ]
    record["data_url"] = record["distributions"][0]["url"] if record["distributions"] else ""
    record["conditions_of_access"] = linked.get("conditionsOfAccess", "")
    record["is_accessible_for_free"] = linked.get("isAccessibleForFree")
    for key, relation_type in (("hasPart", "HasPart"), ("isPartOf", "IsPartOf")):
        for item in objects(linked.get(key)):
            target = item.get("@id", item.get("identifier", item.get("url", ""))) if isinstance(item, dict) else item
            if isinstance(target, str) and target:
                record["relations"].append({
                    "source": record["doi"], "relation_type": relation_type,
                    "target": target, "target_identifier_type": "URL",
                    "target_resource_type": "", "provenance": "PANGAEA JSON-LD metadata",
                })
    if any(r["relation_type"] == "HasPart" for r in record["relations"]):
        record["is_collection"] = True
    return record


async def query_pangaea(dataset_id: str) -> Dict[str, Any]:
    async with _pangaea_session() as session:
        record = await _metadata(session, dataset_id)
    return {"source": "PANGAEA", "dataset_id": record["id"], "record": record,
            "title": record["title"], "description": record["description"],
            "relations": record["relations"], "metadata_url": record["metadata_url"]}


async def search_pangaea(
    query: str,
    *,
    limit: int = 5,
    bbox=None,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> List[Dict[str, Any]]:
    if not query.strip():
        return []
    if not 1 <= limit <= 500:
        raise ValueError("PANGAEA search limit must be between 1 and 500")
    async with _pangaea_session() as session:
        if re.fullmatch(r"(?:https?://(?:doi\.org|doi\.pangaea\.de)/|doi:|PANGAEA:)?(?:10\.1594/PANGAEA\.)?\d+", query.strip(), re.I):
            return [await _metadata(session, query, max_retries=max_retries)]
        sanitized_query = sanitize_pangaea_query(query)
        if not sanitized_query:
            return []
        params = {"q": sanitized_query, "count": limit, "offset": 0}
        if bbox is not None:
            if len(bbox) != 4:
                raise ValueError("PANGAEA bbox requires west, south, east, north")
            params.update(dict(zip(("minlon", "minlat", "maxlon", "maxlat"), bbox)))
        payload = await _get_with_retry(
            session,
            SEARCH_URL,
            params=params,
            as_json=True,
            max_retries=max_retries,
        )
        if not isinstance(payload.get("results"), list):
            raise ValueError("Invalid PANGAEA search response: missing results")
        # Bound metadata enrichment concurrency to avoid 503 throttling on doi.pangaea.de.
        semaphore = asyncio.Semaphore(2)
        async def enrich(hit):
            async with semaphore:
                return await _metadata(session, hit["URI"], max_retries=max_retries)
        hits = payload["results"][:limit]
        results = await asyncio.gather(*(enrich(hit) for hit in hits), return_exceptions=True)
        records = []
        for hit, result in zip(hits, results):
            if isinstance(result, Exception):
                logger.warning(
                    "PANGAEA metadata enrichment failed for %s: %s; falling back to search hit summary",
                    hit.get("URI"),
                    result,
                )
                try:
                    records.append(parse_pangaea_search_hit(hit))
                except Exception as fallback_exc:
                    logger.warning(
                        "PANGAEA search hit fallback failed for %s: %s",
                        hit.get("URI"),
                        fallback_exc,
                    )
            else:
                records.append(result)
        if results and not records:
            raise RuntimeError("PANGAEA search succeeded but all dataset metadata requests failed")
        return records

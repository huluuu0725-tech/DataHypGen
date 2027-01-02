#!/usr/bin/env python3
"""Blind per-hypothesis assessment. Verify products once, then judge the
same ranked references and research plan independently across rounds."""


from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import re
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from dataclasses import replace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env", override=False)

from resource_check.roles import POLICY
from admission import (
    load_admitted_portfolio,
    project_idea_fields,
)
from depth_evaluation import (
    PLAN_PROJECTION_VERSION, project_research_plan,
    DEPTH_FINGERPRINT, RUBRIC_VERSION, SCHEMA_VERSION,
    build_depth_prompt, build_research_scheme, normalize_depth_response,
)
from benchmark_layout import (
    canonical_task_ids,
    grouped_task_dir,
    require_canonical_task_id,
)
from semantic_reference_retrieval import (
    FULL_MATCH_STATUSES,
    REFERENCE_DIRECTION_POLICY,
    RetrievalConfig,
    apply_alignment,
    batched,
    build_query_components,
    collect_embedding_texts,
    embed_texts,
    evaluate_mapping,
    initial_candidate_pairs,
    load_retrieval_config,
    propose_expansion_pairs,
    scope_graph_for_task,
    validate_graph_freshness,
    validate_pair_reviews,
)


BENCHMARK_DIR = ROOT
SYSTEM_OUTPUTS_DIR: Path
TASK_INPUTS_DIR = BENCHMARK_DIR / "dataset" / "task_inputs"
DEFAULT_GRAPH = BENCHMARK_DIR / "graph/grouped_reference_graph_v2.json"
ALIGNMENT_EVALUATION_FILENAME = "alignment_depth_evaluation.json"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_BASE_URL_ENV = "OPENAI_API_BASE_URL"
# Embeddings may be served from a different endpoint than the chat judges.
DEFAULT_EMBEDDING_API_KEY_ENV = DEFAULT_API_KEY_ENV
DEFAULT_EMBEDDING_BASE_URL_ENV = DEFAULT_BASE_URL_ENV

DIMENSIONS = (
    "research_question",
    "hypothesis_mechanism",
    "variables_usage",
    "method_paradigm",
)


logger = logging.getLogger("semantic_alignment_scoring")
DEFAULT_WIRE_API = "responses"


def model_endpoint(client: Any) -> str:
    url = urlsplit(str(getattr(client, "base_url", "")))
    return f"{url.scheme}://{url.hostname}{':' + str(url.port) if url.port else ''}{url.path}"


def exception_chain_types(exc: Exception) -> str:
    names: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        names.append(type(current).__name__)
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return " -> ".join(names)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _join_values(value: Any) -> str:
    if isinstance(value, list):
        return " | ".join(_as_text(item) for item in value)
    return _as_text(value)


def extract_idea_fields(document: dict[str, Any]) -> dict[str, str]:
    idea = document.get("idea")
    if not isinstance(idea, dict):
        idea = document.get("system_idea")
    if not isinstance(idea, dict):
        idea = document
    key_variables = idea.get("key_variables")
    if not isinstance(key_variables, dict):
        key_variables = {}
    return {
        "research_question": _as_text(idea.get("research_question")),
        "hypothesis_mechanism": " | ".join(
            item for item in (_as_text(idea.get("hypothesis")), _as_text(idea.get("mechanism"))) if item
        ),
        "variables_usage": " | ".join(
            item
            for item in (
                f"target={_as_text(key_variables.get('target'))}" if key_variables.get("target") is not None else "",
                f"predictors={_join_values(key_variables.get('predictors'))}" if key_variables.get("predictors") is not None else "",
                f"contrast={_as_text(key_variables.get('contrast'))}" if key_variables.get("contrast") else "",
                f"proxy_claim={_as_text(key_variables.get('proxy_claim'))}" if key_variables.get("proxy_claim") else "",
                f"data_sources={_join_values(idea.get('data_sources'))}" if idea.get("data_sources") is not None else "",
            )
            if item
        ),
        "method_paradigm": " | ".join(
            item for item in (_as_text(idea.get("analytical_approach")), _as_text(idea.get("method_paradigm"))) if item
        ),
    }


def project_alignment_idea(application: dict[str, Any]) -> dict[str, Any]:
    projected = dict(application)
    projected["task_plan"] = project_research_plan(application.get("task_plan"))
    result = project_idea_fields(projected)
    candidate = application.get("idea_candidate")
    if isinstance(candidate, dict):
        computability = candidate.get("computability_and_falsifiability")
        hypothesis = candidate.get("core_hypothesis")
        if isinstance(computability, dict):
            if computability.get("observable_variable"):
                result["key_variables"]["target"] = _as_text(computability["observable_variable"])
            result["key_variables"]["contrast"] = _as_text(computability.get("mechanism_relevant_contrast"))
            if computability.get("falsification_condition"):
                result["falsification_condition"] = _as_text(computability["falsification_condition"])
        if isinstance(hypothesis, dict):
            result["hypothesis"] = _as_text(hypothesis.get("directional_statement"))
            result["key_variables"]["proxy_claim"] = _as_text(hypothesis.get("proxy_or_inference_claim"))
    return result




def load_task_portfolio(task_id: str) -> tuple[dict[str, Any], list[tuple[int, dict[str, Any]]], Path]:
    """全部 admitted application（含原始下标）与源产物路径；不经 best_idea.json。"""
    path = grouped_task_dir(SYSTEM_OUTPUTS_DIR, task_id) / "full_output.json"
    if not path.exists():
        raise FileNotFoundError(f"{task_id}: {path} not found")
    output, admitted = load_admitted_portfolio(path)
    return output, admitted, path


def list_task_ids() -> list[str]:
    return [
        task_id
        for task_id in canonical_task_ids(BENCHMARK_DIR)
        if (grouped_task_dir(SYSTEM_OUTPUTS_DIR, task_id) / "full_output.json").is_file()
    ]


def make_client(api_key_env: str, base_url_env: str):
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("The openai package is required for non-dry semantic evaluation") from exc
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing required API key environment variable: {api_key_env}")
    kwargs: dict[str, Any] = {"api_key": api_key}
    base_url = os.environ.get(base_url_env)
    if base_url:
        kwargs["base_url"] = base_url
    # 503 超时重试扩展到 20 分钟，避免上游短暂服务中断时批量放弃
    kwargs["timeout"] = 1200.0
    kwargs["max_retries"] = 0
    client = OpenAI(**kwargs)
    logger.info("Model client endpoint=%s key_env=%s timeout=%s sdk_max_retries=%s",
                model_endpoint(client), api_key_env, client.timeout, client.max_retries)
    return client


def parse_json_response(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("model response does not contain a JSON object")
    payload = text[start : end + 1]
    try:
        value = json.loads(payload)
    except json.JSONDecodeError as exc:
        # 模型偶尔在字符串值里直接输出换行/制表等控制字符；strict=False 仅放宽这一点，不改变合法 JSON 的解析结果
        if "control character" not in str(exc):
            raise
        value = json.loads(payload, strict=False)
    if not isinstance(value, dict):
        raise ValueError("model response JSON root must be an object")
    return value


def model_retry_delay(exc: Exception, attempt: int) -> float:
    # 503 服务不可用时延长等待，避免快速重试耗尽配额
    if getattr(exc, "status_code", None) == 503:
        base_seconds = 60.0
    elif getattr(exc, "status_code", None) == 524:
        base_seconds = 120.0
    else:
        base_seconds = 5.0
    hints: list[Any] = []
    response = getattr(exc, "response", None)
    if response is not None:
        hints.append(response.headers.get("retry-after"))
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        hints.append(body.get("retry_after"))
    for hint in hints:
        if isinstance(hint, bool):
            continue
        try:
            seconds = float(hint)
        except (TypeError, ValueError):
            continue
        if 0 < seconds < float("inf"):
            base_seconds = max(base_seconds, seconds)
    return base_seconds * 2 ** (attempt - 1)


def _responses_output_text(response: Any) -> str | None:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text
    parts = []
    for item in getattr(response, "output", None) or []:
        for part in getattr(item, "content", None) or []:
            value = getattr(part, "text", None)
            if isinstance(value, str):
                parts.append(value)
    return "".join(parts) if parts else text


def call_chat(client: Any, model: str, prompt: str, retries: int, validator=None,
              failure_context=None, failure_dir: Path | None = None,
              cache: PromptCache | None = None,
              wire_api: str = DEFAULT_WIRE_API) -> tuple[Any, int]:
    if cache is None:
        return _call_chat_uncached(client, model, prompt, retries, validator, failure_context,
                                   failure_dir, wire_api=wire_api)
    cached = cache.get(model, prompt)
    if cached is not None:
        logger.info("Prompt cache hit model=%s prompt_chars=%d", model, len(prompt))
        return cached, 0
    with cache.lock_for(model, prompt):
        cached = cache.get(model, prompt)
        if cached is not None:
            logger.info("Prompt cache hit model=%s prompt_chars=%d after wait", model, len(prompt))
            return cached, 0
        parsed, attempts = _call_chat_uncached(
            client, model, prompt, retries, validator, failure_context, failure_dir, wire_api=wire_api)
        cache.put(model, prompt, parsed)
        return parsed, attempts


def _call_chat_uncached(client: Any, model: str, prompt: str, retries: int, validator=None,
                        failure_context=None, failure_dir: Path | None = None,
                        wire_api: str = DEFAULT_WIRE_API) -> tuple[Any, int]:
    client = client.with_options(max_retries=0)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        started = time.monotonic()
        request_id = None
        content = None
        logger.info("Model request start endpoint=%s model=%s wire_api=%s attempt=%d/%d prompt_chars=%d stream=False",
                    model_endpoint(client), model, wire_api, attempt, retries, len(prompt))
        try:
            if wire_api == "responses":
                response = client.responses.create(model=model, input=prompt, temperature=0.1)
                request_id = getattr(response, "_request_id", None)
                returned_model = getattr(response, "model", None)
                finish_reason = getattr(response, "status", None)
                refusal_present = False
                content = _responses_output_text(response)
            else:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    stream=False,
                )
                request_id = getattr(response, "_request_id", None)
                if not response.choices:
                    raise ValueError("model returned no choices")
                choice = response.choices[0]
                returned_model = getattr(response, "model", None)
                finish_reason = getattr(choice, "finish_reason", None)
                refusal_present = bool(getattr(choice.message, "refusal", None))
                content = choice.message.content
            logger.info("Model response model=%s returned_model=%s attempt=%d elapsed=%.3fs "
                        "finish_reason=%s request_id=%s response_chars=%d refusal_present=%s",
                        model, returned_model, attempt, time.monotonic() - started,
                        finish_reason, request_id,
                        len(content) if isinstance(content, str) else 0, refusal_present)
            if content is None or not content.strip():
                raise ValueError("model returned an empty response")
            parsed = parse_json_response(content)
            if validator is not None:
                parsed = validator(parsed)
            logger.info("Model request success model=%s attempt=%d elapsed=%.3fs response_chars=%d",
                        model, attempt, time.monotonic() - started, len(content))
            return parsed, attempt
        except Exception as exc:
            last_error = exc
            logger.error("Model request failed endpoint=%s model=%s attempt=%d/%d elapsed=%.3fs "
                         "exception_chain=%s status=%s request_id=%s",
                         model_endpoint(client), model, attempt, retries, time.monotonic() - started,
                         exception_chain_types(exc), getattr(exc, "status_code", None),
                         getattr(exc, "request_id", request_id))
            if isinstance(exc, ValueError):
                logger.error("Model response validation failed: %s", exc)
            if failure_context is not None:
                logger.error("Model failure context=%s error=%s", failure_context, exc)
                if failure_dir is not None:
                    failure_path = failure_dir / f"attempt_{attempt}_{time.time_ns()}.json"
                    write_atomic_json(failure_path, {
                        **failure_context, "attempt": attempt, "model": model,
                        **getattr(exc, "pair_diagnostics", {}),
                        "request_id": request_id, "error": str(exc), "failed_response": content,
                    })
                    logger.error("Failed response saved: %s", failure_path)
            if attempt < retries:
                delay = model_retry_delay(exc, attempt)
                logger.info("Model request retry in %.1fs (exponential backoff)", delay)
                time.sleep(delay)
    raise RuntimeError(f"model request failed after {retries} attempts: {last_error}")


class EmbeddingCache:
    def __init__(self, path: Path | None, model: str) -> None:
        self.path = path
        self.model = model
        self.vectors: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        if path is None or not path.exists():
            return
        payload = load_json(path)
        if payload.get("schema_version") != "1.0" or payload.get("model") != model:
            raise ValueError(f"embedding cache model/schema mismatch: {path}")
        vectors = payload.get("vectors")
        if not isinstance(vectors, dict):
            raise ValueError(f"embedding cache vectors must be an object: {path}")
        self.vectors = vectors

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def resolve(
        self,
        texts: list[str],
        batch_size: int,
        embed_batch,
    ) -> tuple[dict[str, list[float]], int]:
        # Keep the read/embed/update transaction atomic when ideas run in parallel.
        with self._lock:
            missing = [text for text in texts if self.key(text) not in self.vectors]
            if missing:
                embedded = embed_texts(missing, batch_size, embed_batch)
                for text, vector in embedded.items():
                    self.vectors[self.key(text)] = vector
            return {text: self.vectors[self.key(text)] for text in texts}, len(missing)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": "1.0", "model": self.model, "vectors": self.vectors}
        self.path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


class PromptCache:
    """按 (namespace, model, prompt) 复用已通过校验的响应；失败响应不缓存。"""

    def __init__(self, root: Path | None, namespace: str) -> None:
        self.root = root
        self.namespace = namespace
        self.hits = 0
        self.writes = 0
        self._lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._memory: dict[str, Any] = {}

    def _key(self, model: str, prompt: str) -> str:
        payload = f"{self.namespace}\0{model}\0{prompt}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def lock_for(self, model: str, prompt: str) -> threading.Lock:
        # 同一 prompt 的并发请求只放行一个，避免缓存未命中时的重复调用。
        key = self._key(model, prompt)
        with self._lock:
            return self._key_locks.setdefault(key, threading.Lock())

    def get(self, model: str, prompt: str) -> Any | None:
        key = self._key(model, prompt)
        with self._lock:
            if key in self._memory:
                self.hits += 1
                return copy.deepcopy(self._memory[key])
        if self.root is None:
            return None
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if payload.get("namespace") != self.namespace or payload.get("model") != model:
            return None
        value = payload.get("response")
        with self._lock:
            self._memory[key] = value
            self.hits += 1
        return copy.deepcopy(value)

    def put(self, model: str, prompt: str, value: Any) -> None:
        key = self._key(model, prompt)
        with self._lock:
            self._memory[key] = copy.deepcopy(value)
            self.writes += 1
        if self.root is not None:
            write_atomic_json(self._path(key), {
                "schema_version": "1.0", "namespace": self.namespace,
                "model": model, "prompt_sha256": key, "response": value,
            })


PAIR_REQUEST_METADATA = (
    "verify_origin",
    "graph_relation_hint",
    "graph_relation_path",
    "graph_fallback_depth",
)


def pair_review_entry(
    pair: dict[str, Any],
    components: dict[str, dict[str, Any]],
    assets: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    entry = {
        "component_id": pair["component_id"],
        "asset_id": pair["asset_id"],
        "retrieval_score": pair["retrieval_score"],
        "query_component": components[pair["component_id"]],
        "candidate_asset": {key: value for key, value in assets[pair["asset_id"]].items() if key != "members"},
    }
    if pair.get("verify_origin"):
        entry["candidate_origin"] = {
            "source": pair["verify_origin"],
            "graph_relation_hint": pair.get("graph_relation_hint"),
            "graph_relation_path": pair.get("graph_relation_path"),
        }
    return entry


def pair_review_cache_text(entry: dict[str, Any]) -> str:
    # 判官输入逐字一致即可复用，与批次组成无关。
    return json.dumps(entry, ensure_ascii=False, sort_keys=True)


def build_pair_review_prompt(
    pairs: list[dict[str, Any]],
    components: dict[str, dict[str, Any]],
    assets: dict[str, dict[str, Any]],
) -> str:
    payload = [pair_review_entry(pair, components, assets) for pair in pairs]
    return (
        "Act as a dataset-identity cross-encoder. Judge every pair independently from the "
        "structured fields. Observation identity is decided only by three things: the physical "
        "object observed (observable), the source lineage (sensor/mission/model/production "
        "chain), and the core measurement semantics actually used. Spatial/temporal scale may "
        "refine the judgement. analysis_role describes how a study uses a product, NOT what the "
        "product is: a different analysis role must never lower semantic_similarity, flip "
        "observable_consistent, or raise material_conflict. Report role_consistent for "
        "diagnostics only. A topical resemblance is insufficient. Return semantic_similarity in "
        "[0,1], booleans observable_consistent / role_consistent / material_conflict, and exactly "
        "one relation_type: EXACT = the identical product, including aliases of that product; HAS_EQUIVALENT = a "
        "different product that is an observation-equivalent variant (same physical object, "
        "lineage family and measurement semantics; version, grid, release or aggregation "
        "differences only); HAS_UPSTREAM = a parent/upstream product of the same observation; "
        "HAS_ANALOGUE = an approximate substitute with the same observable but a different "
        "lineage; HAS_COMPLEMENT = additive data for a different observable that cannot replace "
        "the component; NONE otherwise. Never relabel upstream, analogue or complement as EXACT "
        "or HAS_EQUIVALENT. When a pair carries candidate_origin, the graph_relation_hint only "
        "explains how the candidate was discovered; it is not evidence and must not bias your "
        "relation_type. Return exactly one review for every input pair, including NONE pairs. "
        "Copy component_id and asset_id verbatim from that input pair; never rename, normalize, "
        "omit, duplicate, merge or add pairs. Return JSON only as "
        '{"pair_reviews":[{"component_id":"...","asset_id":"...",'
        '"semantic_similarity":0.0,"observable_consistent":false,"role_consistent":false,'
        '"material_conflict":false,"relation_type":"NONE","rationale":"..."}]}\n\n'
        f"Pairs:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def run_pair_reviews(
    client: Any,
    model: str,
    pairs: list[dict[str, Any]],
    components: list[dict[str, Any]],
    assets: list[dict[str, Any]],
    batch_size: int,
    retries: int,
    application_index: int | None = None,
    task_id: str | None = None,
    failure_dir: Path | None = None,
    review_round: str = "initial",
    cache: PromptCache | None = None,
    pair_cache: PromptCache | None = None,
    batch_workers: int = 1,
    wire_api: str = DEFAULT_WIRE_API,
) -> tuple[list[dict[str, Any]], int]:
    component_map = {item["component_id"]: item for item in components}
    asset_map = {item["product_id"]: item for item in assets}
    cache_texts = [
        pair_review_cache_text(pair_review_entry(pair, component_map, asset_map)) for pair in pairs
    ]
    resolved: dict[int, dict[str, Any]] = {}
    pending: list[tuple[int, dict[str, Any]]] = []
    for position, pair in enumerate(pairs):
        cached = pair_cache.get(model, cache_texts[position]) if pair_cache is not None else None
        if cached is None:
            pending.append((position, pair))
        else:
            resolved[position] = cached

    def validate_response(batch, parsed):
        rows = parsed.get("pair_reviews")
        if not isinstance(rows, list):
            raise ValueError("cross-encoder response has no pair_reviews list")
        return validate_pair_reviews(batch, rows)

    def chunked(items, size):
        for start in range(0, len(items), size):
            yield items[start:start + size]

    batches = list(enumerate(chunked(pending, batch_size), start=1))

    def review_batch(batch_index: int, batch: list[tuple[int, dict[str, Any]]]):
        locks: list[Any] = []
        missing = batch
        if pair_cache is not None:
            # 同一 (component, asset) 判官输入在并发 idea 间只判一次；按 key 排序加锁避免死锁。
            locks = [pair_cache.lock_for(model, text) for text in sorted({cache_texts[p] for p, _ in batch})]
            for lock in locks:
                lock.acquire()
            missing = []
            for position, pair in batch:
                cached = pair_cache.get(model, cache_texts[position])
                if cached is None:
                    missing.append((position, pair))
                else:
                    resolved[position] = cached
        try:
            if not missing:
                logger.info("pair review pair-cache hit round=%s batch_index=%d pairs=%d",
                            review_round, batch_index, len(batch))
                return 0
            missing_pairs = [pair for _, pair in missing]
            rows, request_attempts = call_chat(
                client, model, build_pair_review_prompt(missing_pairs, component_map, asset_map), retries,
                validator=lambda parsed: validate_response(missing_pairs, parsed),
                failure_context={"task_id": task_id, "application_index": application_index,
                                 "review_round": review_round, "batch_index": batch_index,
                                 "requested_pairs": [{"component_id": p["component_id"], "asset_id": p["asset_id"]} for p in missing_pairs]},
                failure_dir=failure_dir, cache=cache, wire_api=wire_api)
            position_by_pair = {
                (pair["component_id"], pair["asset_id"]): position for position, pair in missing
            }
            for item in rows:
                position = position_by_pair[(item["component_id"], item["asset_id"])]
                if pair_cache is not None:
                    pair_cache.put(model, cache_texts[position], item)
                resolved[position] = item
            return request_attempts
        finally:
            for lock in reversed(locks):
                lock.release()

    attempts = 0
    if batch_workers <= 1 or len(batches) <= 1:
        for batch_index, batch in batches:
            attempts += review_batch(batch_index, batch)
    else:
        with ThreadPoolExecutor(max_workers=batch_workers, thread_name_prefix="pair-review") as pool:
            futures = []
            cursor = 0
            while cursor < len(batches) and cursor < batch_workers:
                batch_index, batch = batches[cursor]
                futures.append(pool.submit(review_batch, batch_index, batch))
                cursor += 1
            for slot in range(len(batches)):
                attempts += futures[slot].result()
                if cursor < len(batches):
                    batch_index, batch = batches[cursor]
                    futures.append(pool.submit(review_batch, batch_index, batch))
                    cursor += 1

    reviews = []
    for position, pair in enumerate(pairs):
        metadata = {key: pair[key] for key in PAIR_REQUEST_METADATA if key in pair}
        reviews.append({**resolved[position], **metadata})
    return reviews, attempts


def build_alignment_prompt(
    system_fields: dict[str, str],
    candidates: list[dict[str, Any]],
) -> str:
    reference_instances = []
    for candidate in candidates:
        instance = candidate["reference_instance"]
        reference_instances.append(
            {
                "instance_id": candidate["instance_id"],
                "paper_id": candidate["paper_id"],
                "dataset_mapping_status": candidate.get("mapping_status"),
                "essential_coverage": candidate.get("essential_coverage"),
                "missing_components": candidate.get("missing_components", []),
                "covered_components": candidate.get("covered_components", []),
                "reference_direction_policy": candidate.get("reference_direction_policy"),
                "research_question": instance.get("research_question", ""),
                "hypothesis_mechanism": instance.get("hypothesis_mechanism", ""),
                "variables_usage": instance.get("variables_usage", ""),
                "method_paradigm": instance.get("method_paradigm", ""),
                "evidence": instance.get("evidence", {}),
            }
        )
    payload = {"system_idea": system_fields, "eligible_reference_instances": reference_instances}
    return (
        "You are an independent research-methods judge. Reference-direction eligibility has "
        "been established. For partial matches, use only the evidence reported by that study. "
        "Do not infer use of missing datasets or combine evidence across studies. "
        "Compare research questions, mechanisms and predicted effects, "
        "variable roles and proxies, and analytical strategies and contrasts. "
        "Score each reference instance independently on four "
        "dimensions from 1 to 10: research_question, hypothesis_mechanism, variables_usage, "
        "and method_paradigm. Judge semantic alignment, not writing quality. Empty or "
        "insufficient reference-instance fields cannot receive a high score. Do not produce a "
        "hit label or threshold decision. Return JSON only as "
        '{"instance_scores":[{"instance_id":"...",'
        '"research_question":{"score":1,"rationale":"..."},'
        '"hypothesis_mechanism":{"score":1,"rationale":"..."},'
        '"variables_usage":{"score":1,"rationale":"..."},'
        '"method_paradigm":{"score":1,"rationale":"..."}}]}\n\n'
        f"Input:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def normalize_alignment_response(
    candidates: list[dict[str, Any]],
    parsed: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = parsed.get("instance_scores")
    if not isinstance(rows, list):
        raise ValueError("alignment response has no instance_scores list")
    expected = {item["instance_id"] for item in candidates}
    received = {item.get("instance_id") for item in rows if isinstance(item, dict)}
    if received != expected or len(rows) != len(expected):
        raise ValueError("alignment response does not exactly cover requested instances: "
                         f"missing={sorted(expected - received)} extra={sorted(str(item) for item in received - expected)} "
                         f"expected_count={len(expected)} returned_count={len(rows)}")
    normalized = []
    for row in rows:
        scores = {}
        rationales = {}
        for dimension in DIMENSIONS:
            field = row.get(dimension)
            if not isinstance(field, dict):
                raise ValueError(f"{row.get('instance_id')}: missing {dimension} score object")
            scores[dimension] = field.get("score")
            rationales[dimension] = _as_text(field.get("rationale"))
        normalized.append(
            {"instance_id": row["instance_id"], "scores": scores, "rationales": rationales}
        )
    return normalized


def run_alignment(
    client: Any,
    model: str,
    system_fields: dict[str, str],
    candidates: list[dict[str, Any]],
    batch_size: int,
    retries: int,
    wire_api: str = DEFAULT_WIRE_API,
) -> tuple[list[dict[str, Any]], int]:
    rows = []
    attempts = 0
    for batch in batched(candidates, batch_size):
        normalized, request_attempts = call_chat(
            client, model, build_alignment_prompt(system_fields, batch), retries,
            validator=lambda parsed: normalize_alignment_response(batch, parsed),
            wire_api=wire_api)
        rows.extend(normalized)
        attempts += request_attempts
    return rows, attempts




def run_depth_judge(
    client: Any,
    model: str,
    idea_payload: dict[str, Any],
    retries: int,
    wire_api: str = DEFAULT_WIRE_API,
) -> tuple[dict[str, Any], int]:
    return call_chat(client, model, build_depth_prompt(idea_payload), retries,
                     validator=lambda parsed: normalize_depth_response(parsed, idea_payload),
                     wire_api=wire_api)


def run_dataset_matching(
    *,
    application_index: int,
    application: dict[str, Any],
    prompt: dict[str, Any],
    scoped_graph: dict[str, Any],
    assets: list[dict[str, Any]],
    config: RetrievalConfig,
    retries: int,
    client: Any,
    embedding_cache: EmbeddingCache,
    embedding_client: Any | None = None,
    failure_dir: Path | None = None,
    prompt_cache: PromptCache | None = None,
    pair_cache: PromptCache | None = None,
    batch_workers: int = 1,
    wire_api: str = DEFAULT_WIRE_API,
) -> dict[str, Any]:
    """单个 admitted application：检索 → 门控 Alignment → Depth。返回 per-idea 记录。"""
    idea_fields = project_alignment_idea(application)
    components = build_query_components(prompt, application)
    texts = collect_embedding_texts(components, assets)
    embedder = embedding_client or client

    def embed_batch(batch: list[str]) -> list[list[float]]:
        response = embedder.embeddings.create(model=config.embedding_model_version, input=batch)
        ordered = sorted(response.data, key=lambda item: item.index)
        return [list(item.embedding) for item in ordered]

    embeddings, embedded_text_count = embedding_cache.resolve(texts, config.embedding_batch_size, embed_batch)
    pairs = initial_candidate_pairs(components, assets, embeddings, config)
    pair_reviews, pair_attempts = run_pair_reviews(
        client,
        config.cross_encoder_version,
        pairs,
        components,
        assets,
        config.cross_encoder_batch_size,
        retries,
        application_index=application_index, task_id=application.get("task_id"), failure_dir=failure_dir,
        cache=prompt_cache, pair_cache=pair_cache, batch_workers=batch_workers, wire_api=wire_api,
    )
    mapping = evaluate_mapping(scoped_graph, components, pair_reviews, config)
    def audit_reviews(reviews):
        for review in reviews:
            reasons = []
            if review["material_conflict"]:
                reasons.append("material_conflict")
            if not review["observable_consistent"]:
                reasons.append("observable_inconsistent")
            if review["semantic_similarity"] < config.entity_similarity_threshold:
                reasons.append("below_similarity_threshold")
            if review["relation_type"] in {"NONE", "HAS_COMPLEMENT"}:
                reasons.append("non_substituting_relation")
            review["admitted"] = not reasons
            review["rejection_reasons"] = reasons
    audit_reviews(pair_reviews)
    verification_pairs: list[dict[str, Any]] = []
    verification_reviews: list[dict[str, Any]] = []
    verification_attempts = 0
    if not any(item["essential_coverage"] == 1.0 for item in mapping["candidate_instance_matches"]):
        verification_pairs = propose_expansion_pairs(components, scoped_graph, mapping, pair_reviews, config)
        if verification_pairs:
            verification_reviews, verification_attempts = run_pair_reviews(
                client,
                config.cross_encoder_version,
                verification_pairs,
                components,
                assets,
                config.cross_encoder_batch_size,
                retries,
                application_index=application_index, task_id=application.get("task_id"),
                failure_dir=failure_dir, review_round="graph_expansion",
                cache=prompt_cache, pair_cache=pair_cache, batch_workers=batch_workers, wire_api=wire_api,
            )
            mapping = evaluate_mapping(
                scoped_graph, components, [*pair_reviews, *verification_reviews], config
            )
            audit_reviews(verification_reviews)
    return {
        "components": components, "mapping": mapping,
        "embedded_text_count": embedded_text_count, "pairs": pairs,
        "pair_reviews": pair_reviews,
        "pair_attempts": pair_attempts, "verification_pairs": verification_pairs,
        "verification_reviews": verification_reviews, "verification_attempts": verification_attempts,
    }


def write_atomic_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".writing")
    try:
        with staging.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        staging.replace(path)
    finally:
        if staging.exists():
            staging.unlink()


def score_idea(
    *,
    application_index: int,
    application: dict[str, Any],
    prompt: dict[str, Any],
    scoped_graph: dict[str, Any],
    assets: list[dict[str, Any]],
    config: RetrievalConfig,
    retries: int,
    client: Any,
    embedding_cache: EmbeddingCache,
    embedding_client: Any | None = None,
    checkpoint_dir: Path | None = None,
    force: bool = False,
    prompt_cache: PromptCache | None = None,
    pair_cache: PromptCache | None = None,
    batch_workers: int = 1,
    wire_api: str = DEFAULT_WIRE_API,
) -> dict[str, Any]:
    fingerprint = hashlib.sha256(json.dumps({
        "contract": REFERENCE_DIRECTION_POLICY, "resource_policy": POLICY, "application_index": application_index,
        "application": application, "prompt": prompt, "graph": scoped_graph,
        "assets": assets, "config": config.to_dict(),
    }, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    def stage(name: str, compute):
        path = checkpoint_dir / f"{name}.json" if checkpoint_dir is not None else None
        stage_fingerprint = fingerprint
        if name.startswith("depth_"):
            stage_fingerprint = hashlib.sha256((fingerprint + DEPTH_FINGERPRINT).encode()).hexdigest()
        elif name.startswith("alignment_"):
            stage_fingerprint = hashlib.sha256((fingerprint + PLAN_PROJECTION_VERSION).encode()).hexdigest()
        if path is not None and path.exists() and not force:
            saved = load_json(path)
            current = saved.get("schema_version") == "semantic-stages-v1" and saved.get("fingerprint") == stage_fingerprint and saved.get("stage") == name
            if not current:
                logger.warning(
                    "%s idea[%d] stage=%s checkpoint input/config mismatch; recompute checkpoint=%s",
                    application.get("task_id", "unknown_task"), application_index, name, path,
                )
                # An invalid checkpoint must never block a task that has no
                # completed alignment_depth_evaluation.json yet. Recompute and
                # atomically replace it below; --force still clears all stages
                # before starting when explicitly requested.
                saved = None
            if current:
                logger.info(
                    "%s idea[%d] stage=%s resume checkpoint=%s checkpoint_dir=%s",
                    application.get("task_id", "unknown_task"), application_index, name, path, checkpoint_dir,
                )
                return saved["result"]
        logger.info(
            "%s idea[%d] stage=%s start checkpoint_dir=%s",
            application.get("task_id", "unknown_task"), application_index, name, checkpoint_dir,
        )
        result = compute()
        if path is not None:
            write_atomic_json(path, {"schema_version": "semantic-stages-v1",
                                    "fingerprint": stage_fingerprint, "stage": name, "result": result})
            logger.info(
                "%s idea[%d] stage=%s saved checkpoint=%s checkpoint_dir=%s",
                application.get("task_id", "unknown_task"), application_index, name, path, checkpoint_dir,
            )
        return result

    matched = stage("dataset_matching", lambda: run_dataset_matching(
        application_index=application_index, application=application, prompt=prompt,
        scoped_graph=scoped_graph, assets=assets, config=config, retries=retries,
        client=client, embedding_cache=embedding_cache, embedding_client=embedding_client,
        failure_dir=checkpoint_dir / "failures" if checkpoint_dir is not None else None,
        prompt_cache=prompt_cache, pair_cache=pair_cache, batch_workers=batch_workers, wire_api=wire_api,
    ))
    components = matched["components"]
    mapping = matched["mapping"]
    embedded_text_count = matched["embedded_text_count"]
    pairs = matched["pairs"]
    pair_attempts = matched["pair_attempts"]
    verification_pairs = matched["verification_pairs"]
    verification_reviews = matched["verification_reviews"]
    verification_attempts = matched["verification_attempts"]
    idea_fields = project_alignment_idea(application)

    def alignment_stage():
        if not mapping["candidate_instance_matches"]:
            return {"rows": [], "attempts": 0, "status": "skipped_no_candidates"}
        rows, attempts = run_alignment(client, config.alignment_model_version,
                                       extract_idea_fields(idea_fields), mapping["candidate_instance_matches"],
                                       config.alignment_batch_size, retries, wire_api=wire_api)
        return {"rows": rows, "attempts": attempts, "status": "evaluated"}


    def depth_stage():
        depth, attempts = run_depth_judge(
            client, config.alignment_model_version, build_research_scheme(prompt, application), retries,
            wire_api=wire_api)
        return {"depth": depth, "attempts": attempts}

    reviews = []
    alignment_attempts = depth_attempts = 0
    for i in range(config.assessment_rounds):
        aligned = stage(f"alignment_{i+1}", alignment_stage)
        depth_result = stage(f"depth_{i+1}", depth_stage)
        alignment_attempts += aligned["attempts"]
        depth_attempts += depth_result["attempts"]
        result = apply_alignment(mapping, aligned["rows"], config)
        reviews.append({"round": i+1, "rows": aligned["rows"], "depth": depth_result["depth"],
                        "matched_instance_id": result["matched_instance_id"],
                        "mapping_status": result["mapping_status"],
                        "alignment": result["max_alignment"]})
    def mean_if_complete(scores):
        return sum(scores)/len(scores) if all(x is not None for x in scores) else None

    alignment = mean_if_complete([r["alignment"] for r in reviews])
    depth = mean_if_complete([r["depth"]["depth_score"] for r in reviews])
    hit = alignment is not None and alignment >= config.alignment_threshold
    # Keep publication metadata in results, outside the judge prompt and ranking.
    references = []
    for candidate in mapping["candidate_instance_matches"]:
        ref = candidate["reference_instance"]
        references.append({k: ref.get(k) for k in (
            "instance_id", "research_instance_id", "paper_id", "seed_year", "year_relative_to_seed"
        )} | {"publication_year": ref.get("paper", {}).get("year")})
    # Report the winning study, not the retrieval leader. If winners differ,
    # retain a partial winner as the trace so the aggregate never implies full coverage.
    complete = all(r["mapping_status"] in FULL_MATCH_STATUSES for r in reviews)
    trace = next((r for r in reviews if r["mapping_status"] not in FULL_MATCH_STATUSES), reviews[0])
    selected = next((c for c in mapping["candidate_instance_matches"]
                     if c["instance_id"] == trace["matched_instance_id"]), mapping)
    result = {"references": references, "reviews": reviews, "mapping_status": trace["mapping_status"],
              "reference_ids": [x["instance_id"] for x in mapping["candidate_instance_matches"]],
              "max_alignment": alignment, "existing_idea_hit": hit,
              "complete_combination_hit": hit and complete, "dataset_match_paths": selected["dataset_match_paths"]}
    return {
        "idea_id": application.get("idea_id"),
        "application_index": application_index,
        "application_name": application.get("application_name", ""),
        "idea_type": application.get("idea_type", ""),
        "priority": application.get("priority"),
        "status": application.get("status", ""),
        "idea_fields": idea_fields,
        "query_components": components,
        "execution_counts": {
            "new_embedding_texts": embedded_text_count,
            "candidate_pairs": len(pairs),
            "cross_encoder_attempts": pair_attempts,
            "expansion_verification_pairs": len(verification_pairs),
            "expansion_verification_attempts": verification_attempts,
            "expansion_verified_admitted": sum(
                1
                for item in result["dataset_match_paths"]
                if item.get("expansion") == "graph_verified"
            ),
            "eligible_alignment_instances": len(mapping["candidate_instance_matches"]),
            "alignment_attempts": alignment_attempts,
            "depth_attempts": depth_attempts,
        },
        "expansion_verification_reviews": verification_reviews,
        "dataset_matching_reviews": matched.get("pair_reviews", []),
        "retrieval_candidates": pairs,
        "research_scheme": build_research_scheme(prompt, application),
        "depth": {"depth_score": depth, "review_status": "scored" if depth is not None else "insufficient_material"},
        **result,
    }


def score_task(
    task_id: str,
    graph: dict[str, Any],
    config: RetrievalConfig,
    output_dir: Path | None,
    retries: int,
    dry_run: bool,
    force: bool,
    client: Any | None,
    embedding_cache: EmbeddingCache,
    graph_path: Path,
    config_path: Path,
    embedding_client: Any | None = None,
    idea_workers: int = 1,
    prepare_only: bool = False,
    prompt_cache: PromptCache | None = None,
    pair_cache: PromptCache | None = None,
    batch_workers: int = 1,
    wire_api: str = DEFAULT_WIRE_API,
) -> Any:
    _, admitted, source_path = load_task_portfolio(task_id)
    prompt_path = grouped_task_dir(TASK_INPUTS_DIR, task_id) / "prompt.json"
    if not prompt_path.is_file():
        raise FileNotFoundError(f"{task_id}: prompt not found: {prompt_path}")
    prompt = load_json(prompt_path)
    # Use the product bound to the input asset for retrieval. Keep the
    # original generation input and the submitted application unchanged.
    names = graph.get("anchor_product_names", {}).get(task_id, {})
    if names:
        components = (prompt.get("anchor_asset") or {}).get("components") or prompt.get("datasets") or [prompt]
        matched = set()
        for component in components:
            desc = component.get("data_description", component)
            asset = desc.get("data_path") or component.get("data_path")
            if isinstance(asset, str) and asset in names:
                desc["dataset_name"] = names[asset]
                matched.add(asset)
        if matched != set(names):
            raise ValueError(f"{task_id}: input product binding changed, refresh the reference graph")
    scoped_graph, seed_exclusion_doi = scope_graph_for_task(graph, task_id)
    assets = scoped_graph.get("products")
    if not isinstance(assets, list):
        raise ValueError("semantic graph products must be a list")
    task_dir = source_path.parent if output_dir is None else grouped_task_dir(output_dir, task_id)
    output_path = task_dir / ALIGNMENT_EVALUATION_FILENAME
    provenance = {k + "_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
                  for k, path in [("graph",graph_path), ("retrieval_config",config_path),
                                  ("full_output",source_path), ("prompt",prompt_path)]}
    provenance["role_policy_sha256"] = POLICY
    if output_path.exists() and not force:
        saved = load_json(output_path)
        if (saved.get("status") == "evaluated"
                and saved.get("reference_direction_policy") == REFERENCE_DIRECTION_POLICY
                and saved.get("provenance") == provenance
                and saved.get("depth_protocol", {}).get("fingerprint") == DEPTH_FINGERPRINT
                and saved.get("frozen_retrieval_config") == config.to_dict()):
            logger.info("%s: current result, skip", task_id)
            return True

    if dry_run:
        fan_out = [len(value) for value in scoped_graph.get("product_to_instances", {}).values()]
        component_counts = [
            len(build_query_components(prompt, application)) for _, application in admitted
        ]
        planned_pairs = sum(
            count * min(config.initial_candidate_limit, len(assets)) for count in component_counts
        )
        logger.info(
            "%s: admitted_ideas=%d, components_per_idea=%s, instances=%d, products=%d "
            "(multi-instance=%d, max_fan_out=%d), graph_relations=%d, cross_encoder_pairs<=%d "
            "(+ conditional graph-expansion verification round per idea), depth_judge_calls=%d, output=%s",
            task_id,
            len(admitted),
            component_counts,
            len(scoped_graph.get("research_instances", [])),
            len(assets),
            sum(1 for value in fan_out if value > 1),
            max(fan_out, default=0),
            len(scoped_graph.get("relations", [])),
            planned_pairs,
            len(admitted) * config.assessment_rounds,
            output_path,
        )
        return True
    if client is None:
        raise RuntimeError("non-dry semantic scoring requires a model client")

    def score_one(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        index, application = item
        idea_path = task_dir / "alignment_depth_ideas" / f"idea_{index:04d}.json"
        try:
            idea = score_idea(
                application_index=index,
                application={**application, "task_id": task_id},
                prompt=prompt,
                scoped_graph=scoped_graph,
                assets=assets,
                config=config,
                retries=retries,
                client=client,
                embedding_cache=embedding_cache,
                embedding_client=embedding_client,
                checkpoint_dir=task_dir / "alignment_depth_checkpoints" / f"idea_{index:04d}",
                force=force,
                prompt_cache=prompt_cache,
                pair_cache=pair_cache,
                batch_workers=batch_workers,
                wire_api=wire_api,
            )
        except Exception as exc:
            write_atomic_json(idea_path, {**document, "status": "failed", "application_index": index,
                                         "admitted_idea_count": 1,
                                         "idea_id": application["idea_id"], "error": str(exc), "ideas": []})
            logger.error("%s idea[%d] (%s) failed: %s result=%s",
                         task_id, index, application["idea_id"], exc, idea_path)
            raise
        write_atomic_json(idea_path, {**document, "application_index": index,
                                     "admitted_idea_count": 1, "idea_id": idea["idea_id"], "ideas": [idea]})
        logger.info("%s idea[%d] (%s): mapping=%s hit=%s depth=%s result=%s",
                    task_id, index, idea["idea_id"], idea["mapping_status"],
                    idea["existing_idea_hit"], idea["depth"]["depth_score"], idea_path)
        return idea

    document = {
        "candidate_identity_version": "canonical-products-v4-anchor-retention",
        "schema_version": SCHEMA_VERSION,
        "reference_direction_policy": REFERENCE_DIRECTION_POLICY,
        "plan_projection_version": PLAN_PROJECTION_VERSION,
        "depth_protocol": {"rubric_version": RUBRIC_VERSION, "fingerprint": DEPTH_FINGERPRINT},
        "task_id": task_id,
        "status": "evaluated",
        "frozen_retrieval_config": config.to_dict(),
        "temperature": 0.1,
        "provenance": provenance,
        "seed_exclusion_doi": seed_exclusion_doi,
        "admitted_idea_count": len(admitted),
    }

    def finalize(results, errors):
        write_atomic_json(output_path, {**document,
            "status": "partial_failure" if errors else "evaluated",
            "ideas": [results[index] for index, _ in admitted if index in results],
            "idea_failures": [{"application_index": index, "error": errors[index]}
                              for index, _ in admitted if index in errors],
        })
        logger.info("%s: ideas completed=%d failed=%d -> %s", task_id, len(results), len(errors), output_path)

    if prepare_only:
        return score_one, admitted, finalize
    results, errors = {}, {}
    with ThreadPoolExecutor(max_workers=idea_workers) as pool:
        futures = {pool.submit(score_one, item): item[0] for item in admitted}
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                index = futures.pop(future)
                try:
                    results[index] = future.result()
                except Exception as exc:
                    errors[index] = str(exc)
    finalize(results, errors)
    return not errors


def run_idea_pool(task_ids, prepare_task, workers: int) -> int:
    # Lazily prepare tasks and keep only workers idea futures in flight.
    failures = 0
    states = {}

    def jobs():
        nonlocal failures
        for task_id in task_ids:
            try:
                prepared = prepare_task(task_id)
            except Exception as exc:
                failures += 1
                logger.error("%s preparation failed: %s", task_id, exc)
                continue
            if prepared is True:
                continue
            score_one, admitted, finalize = prepared
            if not admitted:
                finalize({}, {})
                continue
            states[task_id] = {"remaining": len(admitted), "results": {}, "errors": {}, "finalize": finalize}
            for item in admitted:
                yield task_id, score_one, item

    iterator = iter(jobs())
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="alignment-idea") as pool:
        pending = {}
        exhausted = False
        while pending or not exhausted:
            while len(pending) < workers and not exhausted:
                job = next(iterator, None)
                if job is None:
                    exhausted = True
                    break
                task_id, score_one, item = job
                pending[pool.submit(score_one, item)] = (task_id, item[0])
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                task_id, index = pending.pop(future)
                state = states[task_id]
                try:
                    state["results"][index] = future.result()
                except Exception as exc:
                    state["errors"][index] = str(exc)
                state["remaining"] -= 1
                if state["remaining"] == 0:
                    try:
                        state["finalize"](state["results"], state["errors"])
                    except Exception as exc:
                        state["errors"]["finalize"] = str(exc)
                        logger.error("%s aggregate write failed: %s", task_id, exc)
                    failures += bool(state["errors"])
                    del states[task_id]
    return failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrieve eligible studies with verified task anchors for four-dimensional Alignment"
    )
    parser.add_argument("--retrieval-config", type=Path, default=BENCHMARK_DIR / "semantic_retrieval_config.json", help="Frozen semantic retrieval parameters")
    parser.add_argument("--graph-snapshot", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--task-id", help="One canonical task ID, for example dual_dataset/task_002")
    parser.add_argument("--dataset-type", choices=("all", "single_dataset", "dual_dataset", "multi_dataset", "three_or_more_datasets"), default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", dest="output_dir", type=Path, required=True,
                        help="Separate output task tree")
    parser.add_argument("--input", dest="system_outputs_dir", type=Path, required=True)
    parser.add_argument("--embedding-cache", type=Path)
    parser.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    parser.add_argument("--base-url-env", default=DEFAULT_BASE_URL_ENV)
    parser.add_argument("--embedding-api-key-env", default=DEFAULT_EMBEDDING_API_KEY_ENV, help="Env var holding the API key for the embedding endpoint (defaults to the chat key)")
    parser.add_argument("--embedding-base-url-env", default=DEFAULT_EMBEDDING_BASE_URL_ENV, help="Env var holding the base URL of the embedding endpoint (defaults to the chat base URL)")
    parser.add_argument("--embedding-model", help="Explicit embedding model id; overrides embedding_model_version from --retrieval-config")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--idea-workers", type=int, default=4,
                        help="Global idea slots shared across tasks (default: 4)")
    parser.add_argument("--pair-batch-workers", type=int, default=3,
                        help="Concurrent cross-encoder batches per idea (default: 3)")
    parser.add_argument("--pair-review-cache", type=Path, default=None,
                        help="Exact-prompt cache for validated pair-review responses (default: %(default)s)")
    parser.add_argument("--wire-api", choices=("chat_completions", "responses"), default=DEFAULT_WIRE_API,
                        help="Judge transport API (default: %(default)s)")
    parser.add_argument("--dry-run", action="store_true", help="Validate provenance and report planned calls without API access")
    parser.add_argument("--force", action="store_true", help="Overwrite existing result files")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args()


def main() -> int:
    global SYSTEM_OUTPUTS_DIR
    args = parse_args()
    SYSTEM_OUTPUTS_DIR = args.system_outputs_dir.resolve()
    if SYSTEM_OUTPUTS_DIR == args.output_dir.resolve():
        raise ValueError("Use a separate output directory")
    if args.retries < 1:
        raise ValueError("--retries must be >= 1")
    if args.idea_workers < 1:
        raise ValueError("--idea-workers must be >= 1")
    if args.pair_batch_workers < 1:
        raise ValueError("--pair-batch-workers must be >= 1")
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s [%(levelname)s] %(message)s")
    config_path = args.retrieval_config.resolve()
    graph_path = args.graph_snapshot.resolve()
    config = load_retrieval_config(config_path)
    if args.embedding_model:
        config = replace(config, embedding_model_version=args.embedding_model)
    graph = load_json(graph_path)
    validate_graph_freshness(graph, BENCHMARK_DIR)
    if graph.get("task_scoped"):
        ids = canonical_task_ids(BENCHMARK_DIR)
        if set(ids) != set(graph["task_seed_dois"]):
            raise ValueError("task manifest does not match the active scoring graph")
        permitted = {x["task_id"] for x in graph["research_instances"]}
        if args.task_id and args.task_id not in ids:
            raise ValueError(f"Unknown task: {args.task_id}")
        if args.task_id and args.task_id not in permitted:
            raise ValueError(f"{args.task_id}: no eligible reference or verified seed, no score assigned")
        task_ids = [args.task_id] if args.task_id else [
            tid for tid in ids if tid in permitted
            and (grouped_task_dir(SYSTEM_OUTPUTS_DIR, tid) / "full_output.json").is_file()
        ]
        logger.info("Reference graph %s, tasks=%d, with eligible references=%d, with requested inputs=%d",
                    graph_path, len(ids), len(permitted), len(task_ids))
    elif args.task_id:
        require_canonical_task_id(BENCHMARK_DIR, args.task_id)
        task_ids = [args.task_id]
    else:
        task_ids = list_task_ids()
    if args.dataset_type != "all":
        group = "three_or_more_datasets" if args.dataset_type == "multi_dataset" else args.dataset_type
        task_ids = [task_id for task_id in task_ids if task_id.startswith(group + "/")]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be >= 1")
        task_ids = task_ids[:args.limit]
    if not task_ids:
        raise ValueError("No matching task inputs")

    client = None if args.dry_run else make_client(args.api_key_env, args.base_url_env)
    embedding_client = None
    if client is not None:
        same_endpoint = (args.embedding_api_key_env, args.embedding_base_url_env) == (args.api_key_env, args.base_url_env)
        embedding_client = client if same_endpoint else make_client(args.embedding_api_key_env, args.embedding_base_url_env)
        logger.info(
            "chat judges via %s/%s; embeddings via %s/%s (%s)",
            args.api_key_env,
            args.base_url_env,
            args.embedding_api_key_env,
            args.embedding_base_url_env,
            "same client" if same_endpoint else "separate client",
        )
    cache = EmbeddingCache(args.embedding_cache.resolve() if args.embedding_cache else None, config.embedding_model_version)
    if not args.pair_review_cache:
        args.pair_review_cache = args.output_dir / ".cache" / "pair_review_prompts_v1"
    prompt_cache = PromptCache(args.pair_review_cache.resolve(), f"strict2_pair_review_{args.wire_api}")
    pair_cache = PromptCache(args.pair_review_cache.resolve() / "pairs", f"strict2_pair_review_pairs_{args.wire_api}")
    logger.info("pair-review prompt cache dir=%s batch_workers=%d wire_api=%s pair cache dir=%s",
                prompt_cache.root, args.pair_batch_workers, args.wire_api, pair_cache.root)
    def prepare_task(task_id):
        return score_task(
                task_id=task_id,
                graph=graph,
                config=config,
                output_dir=args.output_dir.resolve() if args.output_dir is not None else None,
                retries=args.retries,
                dry_run=args.dry_run,
                force=args.force,
                client=client,
                embedding_cache=cache,
                graph_path=graph_path,
                config_path=config_path,
                embedding_client=embedding_client,
                idea_workers=args.idea_workers,
                prepare_only=True,
                prompt_cache=prompt_cache,
                pair_cache=pair_cache,
                batch_workers=args.pair_batch_workers,
                wire_api=args.wire_api,
            )
    failures = run_idea_pool(task_ids, prepare_task, args.idea_workers)
    if not args.dry_run:
        cache.save()
    logger.info("pair-review prompt cache hits=%d writes=%d dir=%s",
                prompt_cache.hits, prompt_cache.writes, prompt_cache.root)
    logger.info("pair-review pair cache hits=%d writes=%d dir=%s",
                pair_cache.hits, pair_cache.writes, pair_cache.root)
    if failures:
        logger.error("Semantic Alignment failed for %d/%d tasks", failures, len(task_ids))
        return 1
    logger.info("Semantic Alignment completed for %d tasks", len(task_ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())

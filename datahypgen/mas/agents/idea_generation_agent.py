"""Generate fixed-type research ideas for the initial planning path."""
import asyncio
import copy
import json
import logging
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional

from .base_agent import AgentExecutionError, BaseAgent
from .plan_utils import build_candidate_capability_summary, build_idea_dataset_context
from datahypgen.prompts import IDEA_GENERATION_SYSTEM_PROMPT, build_idea_generation_prompt


logger = logging.getLogger(__name__)

IDEA_TYPES = (
    {
        "idea_type": "state_reconstruction",
        "type_question": "What hidden state can the data help reconstruct?",
        "applicability": "Use complementary signals to infer an otherwise unobserved state or process.",
    },
    {
        "idea_type": "behavior_pattern",
        "type_question": "What spatiotemporal behavior pattern can the data reveal?",
        "applicability": "Study movement, clustering, transition, periodicity, disruption, or regime change.",
    },
    {
        "idea_type": "relationship_mechanism",
        "type_question": "What variable relationship or mechanism can the data explain?",
        "applicability": "Form a relationship, lag, mediation, or causal-mechanism hypothesis.",
    },
    {
        "idea_type": "anomaly_discrepancy",
        "type_question": "What anomaly or discrepancy can the data expose?",
        "applicability": "Use inconsistent observations as the scientific phenomenon itself.",
    },
    {
        "idea_type": "impact_assessment",
        "type_question": "What consequence or external impact can the data assess?",
        "applicability": "Link observed change to environmental, social, economic, safety, or policy outcomes.",
    },
)

LITERATURE_CONTEXT_MAX_CHARS = 14000
LITERATURE_CONTEXT_MAX_PAPERS = 16
LITERATURE_ABSTRACT_MAX_CHARS = 500
LITERATURE_DETAIL_MAX_CHARS = 320
LITERATURE_DATASET_MAX_ITEMS = 6
LITERATURE_ANCHOR_COUNT = 2
LITERATURE_DOMINANT_COUNT = 3
LITERATURE_UNDERREPRESENTED_COUNT = 2
LITERATURE_BRIDGE_COUNT = 1
LITERATURE_NEAR_DUPLICATE_JACCARD = 0.80
LITERATURE_MIN_RELEVANCE = 0.40
LITERATURE_DATASET_ANCHOR_HINT = (
    "dataset validation accuracy uncertainty resolution measurement benchmark calibration "
    "quality reliability error bias reference"
)
LITERATURE_DATASET_ANCHOR_TITLE_TERMS = frozenset({
    "accuracy", "benchmark", "calibration", "consistency", "dem", "error",
    "evaluation", "geomorphometry", "geomorphometric", "geomorpho90m", "quality", "reliability",
    "resolution", "uncertainty", "validation",
})
IDEA_TYPE_LITERATURE_HINTS = {
    "state_reconstruction": (
        "hidden latent state infer inference reconstruct reconstruction proxy estimate estimation"
    ),
    "behavior_pattern": (
        "spatial temporal distribution pattern cluster clustering transition trend dynamics regime"
    ),
    "relationship_mechanism": (
        "mechanism driver cause causal forcing mediation interaction anthropogenic climatic "
        "precipitation disturbance"
    ),
    "anomaly_discrepancy": (
        "anomaly discrepancy unexpected contrast divergence mismatch outlier natural anthropogenic"
    ),
    "impact_assessment": (
        "impact consequence hazard risk exposure vulnerability damage fatal fatalities casualty "
        "casualties mortality social economic safety policy"
    ),
}
LITERATURE_STOPWORDS = frozenset({
    "about", "after", "again", "against", "also", "among", "and", "are", "based",
    "before", "being", "between", "both", "can", "could", "data", "dataset", "datasets",
    "does", "each", "for", "from", "global", "has", "have", "into", "its", "may",
    "method", "model", "more", "most", "not", "our", "paper", "results", "study", "than",
    "that", "the", "their", "these", "this", "through", "using", "was", "were", "which",
    "with", "within", "would",
})


class IdeaGenerationAgent(BaseAgent):
    """The sole idea producer for the initial batch flow."""

    def __init__(self, model: Any, config: Dict[str, Any]):
        super().__init__(model, config)
        planning = (config.get("_global_config") or {}).get("planning") or {}
        self.ideas_per_type = int(planning.get("ideas_per_type", 3))
        self.max_tokens = int(config.get("idea_generation_max_tokens", 4096))

    async def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        mode = params.get("mode", "initial_batch")
        if mode != "initial_batch":
            raise AgentExecutionError(f"IdeaGenerationAgent does not support legacy mode: {mode}")

        dataset_info = context.get("dataset_info") or {}
        candidate_datasets = context.get("candidate_datasets") or []
        capability_summary = build_candidate_capability_summary(
            candidate_datasets,
            dataset_info,
        )
        composite_component_roles = self._composite_component_roles(dataset_info)
        # 跨领域方向直接进入 idea 生成上下文：仅靠 suggested_research_hooks 间接传导
        # 会被下游的 hooks[:5] 截断挤掉，导致多元化信号在本阶段丢失。
        cross_domain_axes = self._cross_domain_axes(context)
        knowledge = context.get("domain_knowledge")
        if knowledge is not None and not isinstance(knowledge, dict):
            raise AgentExecutionError("context.domain_knowledge must be a dict when provided")
        # Share the synthesis across directions, keeping raw survey records out of the prompt.
        fields = ("background_summary", "clusters", "gaps", "suggestions")
        synthesis = {key: knowledge[key] for key in fields if knowledge and knowledge.get(key)}
        knowledge_json = self._json(synthesis) if synthesis else ""
        idea_type_defs = IDEA_TYPES
        batches = await asyncio.gather(*[
            self._generate_type(
                idea_type,
                dataset_info,
                context.get("literature_review") or [],
                cross_domain_axes,
                composite_component_roles,
                domain_knowledge_json=knowledge_json,
                external_capability_summary=capability_summary,
            )
            for idea_type in idea_type_defs
        ])
        candidates: List[Dict[str, Any]] = []
        audit: List[Dict[str, Any]] = []
        for definition, batch in zip(idea_type_defs, batches):
            ideas, literature_selection = batch
            if len(ideas) != self.ideas_per_type:
                raise AgentExecutionError(
                    f"idea_type={definition['idea_type']} generated {len(ideas)} ideas; expected {self.ideas_per_type}"
                )
            candidates.extend(ideas)
            audit.append({
                "idea_type": definition["idea_type"],
                "generated_idea_count": len(ideas),
                "idea_ids": [idea["idea_id"] for idea in ideas],
                "literature_context_selection": literature_selection,
            })

        application_plans = [
            self._application_entry(idea, index)
            for index, idea in enumerate(candidates)
        ]
        return {
            "idea_candidates": candidates,
            "application_plans": application_plans,
            "planning_audit": {
                "fixed_idea_types": copy.deepcopy(list(idea_type_defs)),
                "ideas_per_type": self.ideas_per_type,
                "generated_idea_count": len(candidates),
                "idea_generation_audit": audit,
                "external_capability_summary": copy.deepcopy(capability_summary),
            },
            "metadata": {
                "idea_type_count": len(idea_type_defs),
                "ideas_per_type": self.ideas_per_type,
                "application_count": len(application_plans),
            },
        }

    async def _generate_type(
        self,
        definition: Dict[str, str],
        dataset_info: Dict[str, Any],
        literature_review: List[Any],
        cross_domain_axes: Optional[List[Dict[str, Any]]] = None,
        composite_component_roles: Optional[List[Dict[str, str]]] = None,
        *,
        domain_knowledge_json: str = "",
        external_capability_summary: Optional[Dict[str, Any]] = None,
    ) -> tuple[
        List[Dict[str, Any]],
        Dict[str, Any],
    ]:
        schema = self._schema(composite_component_roles)
        literature_context, literature_selection = self._select_literature_context(
            literature_review,
            definition,
            dataset_info,
        )
        result = await self._call_model(
            prompt=build_idea_generation_prompt(
                idea_type=definition["idea_type"],
                type_question=definition["type_question"],
                applicability=definition["applicability"],
                ideas_per_type=self.ideas_per_type,
                dataset_context_json=self._json(self._dataset_context(dataset_info)),
                domain_knowledge_json=domain_knowledge_json,
                literature_context_json=self._json(literature_context),
                cross_domain_axes_json=self._json(cross_domain_axes or []),
                composite_component_roles_json=self._json(composite_component_roles or []),
                external_capability_summary_json=self._json(external_capability_summary or {}),
            ),
            system_prompt=IDEA_GENERATION_SYSTEM_PROMPT,
            schema=schema,
            temperature=0.35,
            max_tokens=self.max_tokens,
        )
        raw_ideas = result.get("ideas", []) if isinstance(result, dict) else []
        ideas: List[Dict[str, Any]] = []
        for index, raw_idea in enumerate(raw_ideas):
            idea = self._normalize_idea(
                raw_idea,
                definition["idea_type"],
                index + 1,
                composite_component_roles,
            )
            if not idea:
                continue
            ideas.append(idea)
        return ideas, literature_selection

    @classmethod
    def _select_literature_context(
        cls,
        literature_review: List[Any],
        definition: Dict[str, str],
        dataset_info: Dict[str, Any],
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        entries, duplicate_drops = cls._deduplicate_literature(literature_review)
        if not entries:
            return [], {
                "source_count": len(literature_review),
                "deduplicated_count": 0,
                "selected_count": 0,
                "context_chars": 2,
                "char_budget": LITERATURE_CONTEXT_MAX_CHARS,
                "selected_papers": [],
                "duplicate_drops": duplicate_drops,
            }

        document_tokens = [
            cls._literature_tokens(cls._paper_selection_text(entry["paper"]))
            for entry in entries
        ]
        idf = cls._idf(document_tokens)
        document_vectors = [cls._tfidf_vector(tokens, idf) for tokens in document_tokens]
        dataset_vector = cls._tfidf_vector(
            cls._literature_tokens(cls._flatten_text(dataset_info)),
            idf,
        )
        anchor_vector = cls._tfidf_vector(
            cls._literature_tokens(
                f"{cls._flatten_text(dataset_info)} {LITERATURE_DATASET_ANCHOR_HINT}"
            ),
            idf,
        )
        type_hint = IDEA_TYPE_LITERATURE_HINTS.get(str(definition.get("idea_type") or ""), "")
        type_vector = cls._tfidf_vector(
            cls._literature_tokens(f"{cls._flatten_text(definition)} {type_hint}"),
            idf,
        )
        dataset_similarities = [
            cls._cosine(vector, dataset_vector)
            for vector in document_vectors
        ]
        type_similarities = [
            cls._cosine(vector, type_vector)
            for vector in document_vectors
        ]
        dataset_relevance = cls._normalize_scores(dataset_similarities)
        anchor_relevance = cls._normalize_scores([
            cls._cosine(vector, anchor_vector)
            for vector in document_vectors
        ])
        type_relevance = cls._normalize_scores(type_similarities)

        pairwise = [
            [cls._cosine(left, right) for right in document_vectors]
            for left in document_vectors
        ]
        densities: List[float] = []
        for index, similarities in enumerate(pairwise):
            neighbors = sorted(
                (value for other, value in enumerate(similarities) if other != index),
                reverse=True,
            )[:4]
            densities.append(sum(neighbors) / len(neighbors) if neighbors else 0.0)
        commonness = cls._normalize_scores(densities)

        relevance: List[float] = []
        for index, entry in enumerate(entries):
            survey_score = cls._normalized_paper_score(entry["paper"].get("score"))
            relevance.append(
                0.45 * survey_score
                + 0.30 * dataset_relevance[index]
                + 0.25 * type_relevance[index]
            )

        eligible = [
            index
            for index, score in enumerate(relevance)
            if score >= LITERATURE_MIN_RELEVANCE
        ]
        if not eligible:
            eligible = list(range(len(entries)))

        selected: List[int] = []
        roles: Dict[int, str] = {}

        def current_cards() -> List[Dict[str, Any]]:
            return [cls._compact_paper_card(entries[index]["paper"], roles[index]) for index in selected]

        def add_ranked(
            count: int,
            role: str,
            base_scores: List[float],
            allowed: Optional[List[int]] = None,
        ) -> None:
            for _ in range(count):
                pool = eligible if allowed is None else allowed
                remaining = [index for index in pool if index not in roles]
                while remaining:
                    best = max(
                        remaining,
                        key=lambda index: (
                            base_scores[index]
                            - 0.20 * max(
                                (pairwise[index][chosen] for chosen in selected),
                                default=0.0,
                            ),
                            relevance[index],
                            -entries[index]["source_rank"],
                        ),
                    )
                    candidate_card = cls._compact_paper_card(entries[best]["paper"], role)
                    candidate_cards = [*current_cards(), candidate_card]
                    if (
                        len(candidate_cards) <= LITERATURE_CONTEXT_MAX_PAPERS
                        and len(cls._json(candidate_cards)) <= LITERATURE_CONTEXT_MAX_CHARS
                    ):
                        selected.append(best)
                        roles[best] = role
                        break
                    remaining.remove(best)
                else:
                    return

        anchor_scores = [
            0.75 * anchor_relevance[index] + 0.25 * relevance[index]
            for index in range(len(entries))
        ]
        dominant_scores = [
            0.70 * relevance[index] + 0.30 * commonness[index]
            for index in range(len(entries))
        ]
        underrepresented_scores = [
            0.40 * relevance[index]
            + 0.30 * (1.0 - commonness[index])
            + 0.30 * type_relevance[index]
            for index in range(len(entries))
        ]
        bridge_scores = [
            0.40 * relevance[index]
            + 0.50 * type_relevance[index]
            + 0.10 * (1.0 - commonness[index])
            for index in range(len(entries))
        ]

        anchor_candidates = [
            index
            for index in eligible
            if set(cls._literature_tokens(entries[index]["paper"].get("title")))
            & LITERATURE_DATASET_ANCHOR_TITLE_TERMS
        ]
        add_ranked(
            LITERATURE_ANCHOR_COUNT,
            "dataset_anchor",
            anchor_scores,
            allowed=anchor_candidates,
        )
        dominant_candidates = [
            index for index in eligible if commonness[index] >= 0.5
        ]
        underrepresented_candidates = [
            index for index in eligible if commonness[index] < 0.5
        ]
        add_ranked(
            LITERATURE_DOMINANT_COUNT,
            "dominant_scope",
            dominant_scores,
            allowed=dominant_candidates,
        )
        add_ranked(
            LITERATURE_UNDERREPRESENTED_COUNT,
            "underrepresented_scope",
            underrepresented_scores,
            allowed=underrepresented_candidates,
        )
        add_ranked(LITERATURE_BRIDGE_COUNT, "type_bridge", bridge_scores)
        add_ranked(LITERATURE_CONTEXT_MAX_PAPERS, "diversity_fill", relevance)

        cards = current_cards()
        selected_papers = [
            {
                "id": cls._paper_identity(entries[index]["paper"], entries[index]["source_rank"]),
                "title": str(entries[index]["paper"].get("title") or ""),
                "source_rank": entries[index]["source_rank"],
                "survey_score": entries[index]["paper"].get("score"),
                "coverage_role": roles[index],
                "relevance": round(relevance[index], 4),
                "dataset_relevance": round(dataset_relevance[index], 4),
                "type_relevance": round(type_relevance[index], 4),
                "commonness": round(commonness[index], 4),
            }
            for index in selected
        ]
        return cards, {
            "source_count": len(literature_review),
            "deduplicated_count": len(entries),
            "selected_count": len(cards),
            "context_chars": len(cls._json(cards)),
            "char_budget": LITERATURE_CONTEXT_MAX_CHARS,
            "max_papers": LITERATURE_CONTEXT_MAX_PAPERS,
            "selected_papers": selected_papers,
            "duplicate_drops": duplicate_drops,
        }

    @classmethod
    def _deduplicate_literature(
        cls,
        literature_review: List[Any],
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        entries: List[Dict[str, Any]] = []
        drops: List[Dict[str, Any]] = []
        for source_index, raw in enumerate(literature_review):
            if not isinstance(raw, dict) or not str(raw.get("title") or "").strip():
                continue
            paper = copy.deepcopy(raw)
            title_tokens = set(cls._literature_tokens(paper.get("title")))
            doi = str(paper.get("doi") or "").strip().lower()
            duplicate = None
            for kept in entries:
                kept_paper = kept["paper"]
                kept_doi = str(kept_paper.get("doi") or "").strip().lower()
                kept_tokens = kept["title_tokens"]
                title_union = title_tokens | kept_tokens
                title_jaccard = (
                    len(title_tokens & kept_tokens) / len(title_union)
                    if title_union
                    else 0.0
                )
                if (doi and kept_doi and doi == kept_doi) or (
                    min(len(title_tokens), len(kept_tokens)) >= 5
                    and title_jaccard >= LITERATURE_NEAR_DUPLICATE_JACCARD
                ):
                    duplicate = kept
                    break
            if duplicate is not None:
                drops.append({
                    "id": cls._paper_identity(paper, source_index + 1),
                    "title": str(paper.get("title") or ""),
                    "duplicate_of": cls._paper_identity(
                        duplicate["paper"],
                        duplicate["source_rank"],
                    ),
                })
                continue
            entries.append({
                "paper": paper,
                "source_rank": source_index + 1,
                "title_tokens": title_tokens,
            })
        return entries, drops

    @staticmethod
    def _paper_identity(paper: Dict[str, Any], source_rank: int) -> str:
        return str(
            paper.get("doi")
            or paper.get("id")
            or paper.get("title")
            or f"paper_{source_rank}"
        )

    @classmethod
    def _paper_selection_text(cls, paper: Dict[str, Any]) -> str:
        return cls._flatten_text({
            "title": paper.get("title"),
            "abstract": paper.get("abstract"),
            "keywords": paper.get("keywords"),
            "methods": paper.get("methods"),
            "applications": paper.get("applications"),
            "datasets_used": paper.get("datasets_used"),
        })

    @classmethod
    def _compact_paper_card(cls, paper: Dict[str, Any], coverage_role: str) -> Dict[str, Any]:
        card: Dict[str, Any] = {
            "id": cls._paper_identity(paper, 0),
            "title": str(paper.get("title") or "").strip(),
            "coverage_role": coverage_role,
        }
        for field in ("year", "journal", "score"):
            if paper.get(field) not in (None, ""):
                card[field] = copy.deepcopy(paper[field])
        abstract = str(paper.get("abstract") or "").strip()
        if abstract:
            card["abstract"] = abstract[:LITERATURE_ABSTRACT_MAX_CHARS]
        for field in ("methods", "applications"):
            value = cls._flatten_text(paper.get(field)).strip()
            if value:
                card[field] = value[:LITERATURE_DETAIL_MAX_CHARS]
        datasets_used = paper.get("datasets_used")
        if isinstance(datasets_used, list):
            values = [str(item).strip() for item in datasets_used if str(item).strip()]
            if values:
                card["datasets_used"] = values[:LITERATURE_DATASET_MAX_ITEMS]
        return card

    @staticmethod
    def _flatten_text(value: Any) -> str:
        parts: List[str] = []

        def collect(item: Any) -> None:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                for nested in item.values():
                    collect(nested)
            elif isinstance(item, list):
                for nested in item:
                    collect(nested)

        collect(value)
        return " ".join(parts)

    @staticmethod
    def _literature_tokens(value: Any) -> List[str]:
        text = str(value or "").lower().replace("_", " ").replace("-", " ")
        tokens = re.findall(r"[a-z0-9][a-z0-9]*|[\u4e00-\u9fff]{2,}", text)
        return [
            token
            for token in tokens
            if token not in LITERATURE_STOPWORDS
            and (not token.isascii() or len(token) >= 3)
        ]

    @staticmethod
    def _idf(documents: List[List[str]]) -> Dict[str, float]:
        document_frequency: Counter[str] = Counter()
        for tokens in documents:
            document_frequency.update(set(tokens))
        count = max(1, len(documents))
        return {
            token: math.log((count + 1) / (frequency + 1)) + 1.0
            for token, frequency in document_frequency.items()
        }

    @staticmethod
    def _tfidf_vector(tokens: List[str], idf: Dict[str, float]) -> Dict[str, float]:
        counts = Counter(token for token in tokens if token in idf)
        if not counts:
            return {}
        total = sum(counts.values())
        vector = {
            token: (frequency / total) * idf[token]
            for token, frequency in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm == 0:
            return {}
        return {token: value / norm for token, value in vector.items()}

    @staticmethod
    def _cosine(left: Dict[str, float], right: Dict[str, float]) -> float:
        if len(left) > len(right):
            left, right = right, left
        return sum(value * right.get(token, 0.0) for token, value in left.items())

    @staticmethod
    def _normalize_scores(values: List[float]) -> List[float]:
        if not values:
            return []
        minimum = min(values)
        maximum = max(values)
        if math.isclose(minimum, maximum):
            return [0.5 for _ in values]
        return [(value - minimum) / (maximum - minimum) for value in values]

    @staticmethod
    def _normalized_paper_score(value: Any) -> float:
        try:
            score = float(value)
        except (TypeError, ValueError):
            return 0.5
        return min(1.0, max(0.0, score / 10.0))

    def _schema(self, composite_component_roles: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        text = {"type": "string", "maxLength": 480}
        cf_text = {"type": "string", "minLength": 1, "maxLength": 2880}
        boundary_text = {"type": "string", "maxLength": 720}
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "ideas": {
                    "type": "array",
                    "minItems": self.ideas_per_type,
                    "maxItems": self.ideas_per_type,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "idea_id": {"type": "string", "maxLength": 200},
                            "idea_type": {"type": "string", "maxLength": 200},
                            "knowledge_anchor_and_motivation": {
                                "type": "object", "additionalProperties": False,
                                "properties": {"macro_phenomenon": text, "research_motivation": text},
                                "required": ["macro_phenomenon", "research_motivation"],
                            },
                            "data_synergy_and_gap": {
                                "type": "object", "additionalProperties": False,
                                "properties": {
                                    "single_source_limits": {
                                        "type": "array", "maxItems": 3,
                                        "items": {
                                            "type": "object", "additionalProperties": False,
                                            "properties": {"data_source": text, "limitation": text},
                                            "required": ["data_source", "limitation"],
                                        },
                                    },
                                    "synergy_opportunity": text,
                                },
                                "required": ["single_source_limits", "synergy_opportunity"],
                            },
                            "research_question": text,
                            "core_hypothesis": {
                                "type": "object", "additionalProperties": False,
                                "properties": {
                                    "directional_statement": text,
                                    "competing_prediction": {"type": "string", "minLength": 1, "maxLength": 400},
                                    "proxy_or_inference_claim": text,
                                },
                                "required": ["directional_statement", "competing_prediction", "proxy_or_inference_claim"],
                            },
                            "theoretical_mechanism": {
                                "type": "object", "additionalProperties": False,
                                "properties": {
                                    "mechanism_chain": text,
                                    "assumptions": {"type": "array", "maxItems": 3, "items": text},
                                },
                                "required": ["mechanism_chain", "assumptions"],
                            },
                            "computability_and_falsifiability": {
                                "type": "object", "additionalProperties": False,
                                "properties": {
                                    "observable_variable": cf_text,
                                    "mechanism_relevant_contrast": cf_text,
                                    "falsification_condition": cf_text,
                                },
                                "required": [
                                    "observable_variable",
                                    "mechanism_relevant_contrast",
                                    "falsification_condition",
                                ],
                            },
                            "novelty_constraints_and_value": {
                                "type": "object", "additionalProperties": False,
                                "properties": {
                                    "if_supported": {"type": "string", "minLength": 1, "maxLength": 480},
                                    "if_falsified": {"type": "string", "minLength": 1, "maxLength": 480},
                                    "system_value": text,
                                    "applicability_boundaries": {"type": "array", "maxItems": 4, "items": boundary_text},
                                },
                                "required": ["system_value", "if_supported", "if_falsified", "applicability_boundaries"],
                            },
                        },
                        "required": [
                            "idea_id", "idea_type", "knowledge_anchor_and_motivation", "data_synergy_and_gap",
                            "research_question", "core_hypothesis", "theoretical_mechanism",
                            "computability_and_falsifiability", "novelty_constraints_and_value",
                        ],
                    },
                },
            },
            "required": ["ideas"],
        }
        roles = [
            str(item.get("role") or "").strip()
            for item in (composite_component_roles or [])
            if isinstance(item, dict) and str(item.get("role") or "").strip()
        ]
        if roles:
            schema["properties"]["ideas"]["items"]["properties"]["component_usage"] = {
                "type": "array",
                "minItems": len(roles),
                "maxItems": len(roles),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "role": {"type": "string", "enum": roles},
                        "contribution": {"type": "string", "maxLength": 400},
                        "necessity": {"type": "string", "enum": ["required"]},
                    },
                    "required": ["role", "contribution", "necessity"],
                },
            }
            schema["properties"]["ideas"]["items"]["required"].append("component_usage")
        return schema

    @staticmethod
    def _normalize_idea(
        raw: Any,
        idea_type: str,
        ordinal: int,
        composite_component_roles: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        if not isinstance(raw, dict) or not str(raw.get("research_question") or "").strip():
            return {}
        for group, fields in (
            ("core_hypothesis", ("competing_prediction",)),
            ("computability_and_falsifiability", ("mechanism_relevant_contrast",)),
            ("novelty_constraints_and_value", ("if_supported", "if_falsified")),
        ):
            section = raw.get(group)
            if not isinstance(section, dict) or any(
                not isinstance(section.get(field), str) or not section[field].strip()
                for field in fields
            ):
                return {}
        idea = copy.deepcopy(raw)
        idea.pop("idea_dataset_grounding", None)
        required_roles = {
            str(item.get("role") or "").strip()
            for item in (composite_component_roles or [])
            if isinstance(item, dict) and str(item.get("role") or "").strip()
        }
        if required_roles:
            usage = idea.get("component_usage")
            if not isinstance(usage, list):
                return {}
            usage_roles = [
                str(item.get("role") or "").strip()
                for item in usage
                if isinstance(item, dict)
            ]
            if set(usage_roles) != required_roles or len(usage_roles) != len(required_roles):
                return {}
        idea["idea_id"] = f"{idea_type}_idea_{ordinal}"
        idea["idea_type"] = idea_type
        return idea

    @staticmethod
    def _application_entry(
        idea: Dict[str, Any],
        index: int,
    ) -> Dict[str, Any]:
        return {
            "idea_id": idea["idea_id"],
            "idea_type": idea["idea_type"],
            "priority": index + 1,
            "idea_candidate": copy.deepcopy(idea),
            "idea_candidates": [copy.deepcopy(idea)],
        }

    @staticmethod
    def _dataset_context(dataset_info: Dict[str, Any]) -> Dict[str, Any]:
        # 与 IdeaMaturationAgent 共用同一份实现，避免两侧看到不同的数据集事实。
        return build_idea_dataset_context(dataset_info)

    @staticmethod
    def _composite_component_roles(dataset_info: Dict[str, Any]) -> List[Dict[str, str]]:
        base_dataset = dataset_info.get("base_dataset") if isinstance(dataset_info, dict) else {}
        if not isinstance(base_dataset, dict) or base_dataset.get("type") != "composite_dataset":
            return []
        contract = base_dataset.get("combination_contract") or {}
        required_roles = contract.get("required_roles") if isinstance(contract, dict) else []
        required_roles = {
            str(role).strip() for role in (required_roles or []) if str(role).strip()
        }
        result = []
        for component in base_dataset.get("dataset_components") or []:
            if not isinstance(component, dict):
                continue
            role = str(component.get("role") or "").strip()
            if role and (not required_roles or role in required_roles):
                result.append({
                    "role": role,
                    "dataset_name": str(component.get("name") or "").strip(),
                    "data_path": str(component.get("source") or component.get("data_path") or "").strip(),
                })
        return result

    # 单条方向的字段上限：控制 prompt 体积，跨领域段只需方向与角色，不需检索词。
    _CROSS_DOMAIN_AXIS_MAX = 8
    _CROSS_DOMAIN_TEXT_MAX = 120

    @classmethod
    def _cross_domain_axes(cls, context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract compact cross-domain direction cards from the dataset portrait.

        画像可能整体缺失（技能被关闭或推演失败），此时返回空列表，prompt 侧不渲染
        该段，行为与接线前一致。
        """
        portrait = context.get("dataset_portrait")
        if not isinstance(portrait, dict):
            return []
        raw_axes = portrait.get("cross_domain_axes")
        if not isinstance(raw_axes, list):
            return []

        cards: List[Dict[str, Any]] = []
        for axis_record in raw_axes:
            if not isinstance(axis_record, dict):
                continue
            domain_name = str(axis_record.get("domain_name") or "").strip()
            if not domain_name:
                continue
            card = {"domain_name": domain_name[: cls._CROSS_DOMAIN_TEXT_MAX]}
            role = str(axis_record.get("role") or "").strip()
            if role:
                card["role"] = role[: cls._CROSS_DOMAIN_TEXT_MAX]
            cards.append(card)
            if len(cards) >= cls._CROSS_DOMAIN_AXIS_MAX:
                break
        return cards

    @staticmethod
    def _json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

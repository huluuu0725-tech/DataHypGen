"""
Refinement Agent for DataGenHyp

Commit 5: 消费 Commit 4 结构化失败诊断（step_failures / failure_class / weakest_step_id），
         输出针对弱步骤的定点重规划反馈，不直接改写计划。

输入：goal + idea + dataset_info + required_datasets + task_plan
       + (optional) literature_review
       + (optional) resource_check_feedback（来自 RESOURCE_CHECK 失败回流）
       + (optional) execution_contract（来自 RESOURCE_CHECK 契约，含 step_tool_validations）
输出：PlanRefinementResult.to_dict()
失败语义：输出模式非法时表示失败，编排器应直接进入 ERROR。
"""

import copy
import json
import logging
import re
from typing import Dict, Any, List, Optional, Tuple

from .base_agent import BaseAgent, AgentExecutionError
from .plan_utils import resolution_evidence
from .review_evidence import REVIEW_GUIDANCE, operational_feedback, review_facts
from .catalog_evidence import bound_product
from .plan_utils import (
    base_band_unit_evidence,
    extract_base_asset_identifiers,
    extract_dataset_cadence_days,
    extract_dataset_resolution_meters,
    extract_spatial_bbox,
    extract_temporal_interval,
    infer_dataset_physical_domain,
)
from .step_plan_agent import SCIENTIFIC_TEST_GUIDANCE, StepPlanAgent

logger = logging.getLogger(__name__)


class RefinementAgent(BaseAgent):
    """
    对任务规划进行反思与精化的 Agent（仅 plan_refinement 模式）。

    在 RESOURCE_CHECK 之后运行，检查根据resource检查结果中的数据可行性、
    工具依赖是否合理，并输出结构化审查结果 (PlanRefinementResult)。
    若带 resource_check_feedback，则只输出给 TASK_PLANNING 的重规划反馈，不直接改计划。
    """

    _SELF_ASSESSMENT_STRIP_KEYS = frozenset({
        "scientific_test_design",
        "self_review",
        "planner_self_assessment",
        "step_plan_generation_audit",
        "capability_anchor_meta",
    })

    def __init__(self, model, config: Dict[str, Any]):
        super().__init__(model, config)
        self.refinement_max_tokens = config.get("max_tokens")

    async def execute(self, context: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        """
        精化任务计划。

        Args:
            context (Dict): 必填：goal, idea, task_plan,
                            required_datasets；可选：dataset_info,
                            literature_review, resource_check_feedback, execution_contract,
                            replan_round
            params (Dict): 暂未使用

        Returns:
            PlanRefinementResult.to_dict()
            mode 非法时表示失败。
        """
        from ..workflow.data_type import PlanRefinementResult

        goal: str = context.get("goal", "")
        raw_dataset_info: Dict = context.get("dataset_info", {})
        raw_task_plan: List[Dict] = context.get("task_plan", [])
        raw_required_datasets = context.get("required_datasets")
        literature_review: List[Dict] = context.get("literature_review", [])
        resource_check_feedback = operational_feedback(context.get("resource_check_feedback"))
        raw_execution_contract: Optional[Dict] = context.get("execution_contract")
        replan_round = context.get("replan_round")
        prior_refinement_history = context.get("prior_refinement_history") or []
        idea = context.get("idea")
        resource_memory_operators = context.get("resource_memory_operators")

        if not goal:
            raise AgentExecutionError("goal is required for plan refinement")
        if not raw_task_plan:
            raise AgentExecutionError("task_plan is required for plan refinement")
        if not isinstance(raw_required_datasets, list):
            raise AgentExecutionError("required_datasets must be an explicit list for plan refinement")
        if not isinstance(idea, dict) or not idea:
            raise AgentExecutionError("idea is required for plan refinement")
        if isinstance(replan_round, bool) or not isinstance(replan_round, int) or replan_round < 0:
            raise AgentExecutionError("replan_round must be an explicit non-negative integer")
        if (
            not isinstance(self.refinement_max_tokens, int)
            or isinstance(self.refinement_max_tokens, bool)
            or self.refinement_max_tokens <= 0
        ):
            raise AgentExecutionError("refinement.max_tokens must be a positive integer")

        # Physically strip any planner self-assessment / scientific_test_design from inputs
        dataset_info, required_datasets, task_plan, execution_contract = (
            self._strip_planner_self_assessments(
                dataset_info=raw_dataset_info,
                required_datasets=raw_required_datasets,
                task_plan=raw_task_plan,
                execution_contract=raw_execution_contract,
            )
        )

        repair_constraint_schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "required_operation": {"type": "string"},
                "preferred_function_names": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                },
                "forbidden_function_names": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                },
                "required_input_semantics": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                },
                "required_output_semantics": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                },
            },
            "required": [
                "required_operation",
                "preferred_function_names",
                "forbidden_function_names",
                "required_input_semantics",
                "required_output_semantics",
            ],
        }

        scientific_pillar_schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["pass", "fail"],
                },
                "claim_fidelity": {
                    "type": "string",
                    "enum": ["preserved", "downgraded"],
                },
                "checked_step_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
                "bound_data_evidence": {
                    "type": "string",
                    "minLength": 1,
                },
                "finding": {
                    "type": "string",
                    "minLength": 1,
                },
                "route": {
                    "type": "string",
                    "enum": ["none", "step_patch", "dataset_reselection", "both"],
                },
            },
            "required": [
                "verdict",
                "claim_fidelity",
                "checked_step_ids",
                "bound_data_evidence",
                "finding",
                "route",
            ],
        }

        output_schema = {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["final_review", "replan_feedback"]
                },
                "should_replan": {
                    "type": "boolean"
                },
                "feedback_summary": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Summary of the final review or the replan guidance for TASK_PLANNING."
                },
                "step_level_adjustments": {
                    "type": "array",
                    "description": (
                        "Targeted per-step fix instructions for TASK_PLANNING. "
                        "Each item should identify a specific step and the fix action."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "issue_id": {
                                "type": "string",
                                "minLength": 1,
                                "description": "Stable identifier for closure tracking.",
                            },
                            "step_id": {"type": "integer", "description": "ID of the step to fix."},
                            "action": {
                                "type": "string",
                                "enum": ["replace_tool", "replace_function", "change_task_type",
                                         "add_conversion_step", "remove_step", "keep"],
                                "description": "What TASK_PLANNING should do with this step."
                            },
                            "reason": {
                                "type": "string",
                                "minLength": 1,
                                "description": "Why this fix is needed.",
                            },
                            "suggested_replacement": {
                                "type": "string",
                                "description": "Suggested replacement tool/function/task_type (if applicable)."
                            },
                            "repair_constraints": repair_constraint_schema,
                        },
                        "required": [
                            "step_id",
                            "action",
                            "reason",
                            "repair_constraints",
                        ],
                    },
                },
                "dataset_actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "issue_id": {
                                "type": "string",
                                "minLength": 1,
                            },
                            "action": {"type": "string", "minLength": 1},
                            "reason": {"type": "string", "minLength": 1},
                        },
                        "required": ["action", "reason"],
                    },
                },
                "tool_actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "minLength": 1},
                            "reason": {"type": "string", "minLength": 1},
                        },
                        "required": ["action", "reason"],
                    },
                },
                "must_preserve": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1}
                },
                "semantic_alignment_issues": {
                    "type": "array",
                    "description": (
                        "Plan-side semantic alignment issues relative to the accepted idea. "
                        "Only populate when task_plan fails to operationalize, contradicts, "
                        "or exceeds the accepted idea. "
                        "Do NOT use for missing datasets, unavailable tools, or step failures — "
                        "those belong in step_level_adjustments / dataset_actions."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "issue_type": {
                                "type": "string",
                                "enum": [
                                    "plan_mechanism_mismatch",
                                    "missing_idea_operationalization",
                                    "plan_scope_overreach",
                                ],
                                "description": (
                                    "Classifies how the task_plan must be corrected to remain "
                                    "faithful to the accepted idea."
                                ),
                            },
                            "affected_step_ids": {
                                "type": "array",
                                "minItems": 1,
                                "items": {
                                    "anyOf": [
                                        {"type": "integer"},
                                        {"type": "string", "minLength": 1},
                                    ]
                                },
                                "description": "Task-plan step IDs that require correction.",
                            },
                            "severity": {
                                "type": "string",
                                "enum": ["high", "medium", "low"],
                            },
                            "reason": {
                                "type": "string",
                                "minLength": 1,
                                "description": "Why this is a semantic alignment issue.",
                            },
                            "evidence": {
                                "type": "string",
                                "minLength": 1,
                                "description": (
                                    "Specific evidence from the accepted idea and task_plan."
                                ),
                            },
                            "plan_fix": {
                                "type": "string",
                                "minLength": 1,
                                "description": (
                                    "Concrete guidance for TASK_PLANNING to adjust steps, "
                                    "required datasets, or tools without modifying the idea."
                                ),
                            },
                            "repair_constraints": repair_constraint_schema,
                        },
                        "required": [
                            "issue_type",
                            "affected_step_ids",
                            "severity",
                            "reason",
                            "evidence",
                            "plan_fix",
                            "repair_constraints",
                        ],
                    },
                },
                "scientific_review": {
                    "type": "object",
                    "additionalProperties": False,
                    "description": (
                        "Independent three-item scientific verification grounded strictly in the "
                        "accepted idea, actual dataset bindings, and final task_plan step lineage."
                    ),
                    "properties": {
                        "measurement": scientific_pillar_schema,
                        "test": scientific_pillar_schema,
                        "rival": scientific_pillar_schema,
                    },
                    "required": ["measurement", "test", "rival"],
                },
            },
            "required": [
                "mode",
                "should_replan",
                "feedback_summary",
                "step_level_adjustments",
                "dataset_actions",
                "tool_actions",
                "must_preserve",
                "semantic_alignment_issues",
                "scientific_review",
            ]
        }

        review_history, obsolete = self._revision_review_context(
            prior_refinement_history, context.get("revision_closure") or [], task_plan
        )
        prompt = self._build_plan_refinement_prompt(
            goal=goal,
            dataset_info=dataset_info,
            task_plan=task_plan,
            required_datasets=required_datasets,
            literature_review=literature_review,
            resource_check_feedback=resource_check_feedback,
            execution_contract=execution_contract,
            idea=idea,
            prior_refinement_history=review_history,
            resource_memory_operators=resource_memory_operators,
        )
        prompt += """
Trace the actual calculation twice: once under the frozen prediction, once under
the strongest rival. Determine the expected signs, comparison and falsifier using
the stated coding. If both imply the same result, explain which contrast could
separate them. Distinguish a reversal from an imprecise result. Report only defects
that change the inference as actions. Put optional improvements in findings.
Review the actual comparison against the original claim. Check physical operands,
index definitions, quality flags, independent validation and competing predictions.
Distinguish aggregation of fine inputs from invented fine-scale information. Check
time representativeness of static strata, not whether their cadence equals the exposure.
Use step_level_adjustments if the verified inputs support a corrected calculation.
Request a new source only for missing evidence, specifying the missing measurement,
analysis unit and shared window. Treat catalog field existence as a product fact.
"""
        if "idea_memory_ref" in context:
            prompt += "\nAuthoritative Idea memory reference: " + json.dumps(context["idea_memory_ref"])
        if context.get("pending_observations"):
            prompt += ("\nUnbound observations from planning, not available inputs. Check against the "
                       "authoritative claim and prior requests. Determine independently which remain "
                       "necessary, which are derivable and which lack evidence. Require a concrete "
                       "acquisition and integration action for every essential missing observation.\n"
                       + json.dumps(review_facts(context["pending_observations"]), ensure_ascii=False))
        scales = [{"requirement_id": row.get("id"), "source": evidence}
                  for row in required_datasets if isinstance(row, dict)
                  and (evidence := resolution_evidence(row.get("resolved_dataset")))]
        if scales:
            prompt += ("\nNative resolution evidence. Degree-to-metre conversions are approximate. "
                       "Use the selected band and analysis support, not a fixed ratio.\n"
                       + json.dumps(scales, ensure_ascii=False))
        if context.get("catalog_options"):
            prompt += "\n# Catalog alternatives (not evidence of use)\n" + json.dumps(
                review_facts(context["catalog_options"]), ensure_ascii=False
            )
        system_prompt = self._build_plan_refinement_system_prompt()

        known_step_ids = {
            step["id"] for step in task_plan
            if isinstance(step, dict) and type(step.get("id")) is int
        }

        async def review(review_prompt: str) -> Dict[str, Any]:
            response = await self._call_model(
                prompt=review_prompt,
                system_prompt=system_prompt,
                schema=output_schema,
                max_tokens=self.refinement_max_tokens,
            )

            if not isinstance(response, dict):
                raise AgentExecutionError("Refinement model output must be an object")
            return response

        try:
            response = await review(prompt)
            if known_step_ids:
                filtered, invalid_ids = self._filter_step_references(response, known_step_ids)
                stale = self._obsolete_actions(filtered, obsolete)
                if invalid_ids or stale:
                    response = await review(
                        prompt + f"\nThe preceding review referenced absent step IDs {sorted(invalid_ids)} "
                        f"or repeated obsolete directives at {sorted(stale)}. Inspect the CURRENT inputs, "
                        "operation and outputs. Return a complete fresh review. Explain any new issue "
                        f"using only these step IDs: {sorted(known_step_ids)}."
                    )
                    filtered, invalid_ids = self._filter_step_references(response, known_step_ids)
                    if self._obsolete_actions(filtered, obsolete):
                        raise AgentExecutionError("Review repeated a directive for a removed or relocated operation")
                    if invalid_ids:
                        logger.warning(
                            "[RefinementAgent] Dropping references to absent steps after retry: %s",
                            sorted(invalid_ids),
                        )
                response = filtered
            response = self._reconcile_removal_semantic_conflicts(response)
            response = self._assign_stable_issue_ids(response, replan_round)
            # response = self._reconcile_removal_dependents(response, task_plan)
            refinement_result = PlanRefinementResult.from_dict({
                **response,
                "replan_round": replan_round,
            })

            sci_failed = any(
                isinstance((refinement_result.scientific_review or {}).get(pillar), dict)
                and (
                    refinement_result.scientific_review[pillar].get("verdict") == "fail"
                    or refinement_result.scientific_review[pillar].get("claim_fidelity") == "downgraded"
                )
                for pillar in ("measurement", "test", "rival")
            )
            # 尚有纠正行动或模型科学审核未通过时回流 TASK_PLANNING；畸形布尔/模式仍交由契约校验拒绝。
            corrective_actions = (
                sci_failed
                or bool(refinement_result.semantic_alignment_issues)
                or bool(resource_check_feedback)
                or bool(refinement_result.dataset_actions)
                or bool(refinement_result.tool_actions)
                or any(isinstance(item, dict) and item.get("action") != "keep"
                       for item in (refinement_result.step_level_adjustments or []))
            )
            if (
                corrective_actions
                and isinstance(refinement_result.should_replan, bool)
                and refinement_result.mode in {"final_review", "replan_feedback"}
            ):
                refinement_result.mode = "replan_feedback"
                refinement_result.should_replan = True
                logger.info(
                    "[RefinementAgent] Unresolved corrective actions or scientific review failure; "
                    "forcing mode=replan_feedback, should_replan=True"
                )

            return refinement_result.to_dict()

        except Exception as e:
            logger.error(f"[RefinementAgent] plan_refinement failed (round {replan_round}): {e}")
            return PlanRefinementResult(
                mode="invalid",
                should_replan=False,
                feedback_summary=f"Refinement failed: {e}",
                step_level_adjustments=[],
                dataset_actions=[],
                tool_actions=[],
                must_preserve=[],
                replan_round=replan_round,
            ).to_dict()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _revision_review_context(history, closure, steps):
        """Project completed edits into current operations without replaying old step addresses."""
        if not history or not closure:
            return history, set()
        names = {step["id"]: step.get("step_name", "") for step in steps}
        records = {issue: row for row in closure if row.get("compatible")
                   for issue in row.get("issue_ids", [])}
        outcomes, obsolete = [], set()
        for action in history[-1].get("step_level_adjustments", []):
            row = records.get(action.get("issue_id"))
            if not row:
                continue
            removed = row.get("status") == "step_removed_as_requested"
            target = row.get("step_id")
            if removed or target != action.get("step_id"):
                obsolete.add((action.get("step_id"), action.get("action"), action.get("reason")))
            if removed:
                outcomes.append({"status": "removed", "current_target": None})
            else:
                outcomes.append({"current_operation": names.get(target), "status": row.get("status")})
        # Dataset choices and scientific commitments persist. Patch addresses are revision-local.
        projected = [{key: item[key] for key in ("replan_round", "must_preserve", "dataset_actions")
                      if key in item} for item in history]
        projected[-1]["completed_edits"] = outcomes
        return projected, obsolete

    @staticmethod
    def _obsolete_actions(response, obsolete):
        return {item.get("step_id") for item in response.get("step_level_adjustments", [])
                if isinstance(item, dict) and
                (item.get("step_id"), item.get("action"), item.get("reason")) in obsolete}

    @staticmethod
    def _filter_semantic_step_ids(response: Dict[str, Any], excluded_ids: set[int]) -> Dict[str, Any]:
        issues = response.get("semantic_alignment_issues")
        if not isinstance(issues, list):
            return response
        filtered = []
        for issue in issues:
            if not isinstance(issue, dict) or not isinstance(issue.get("affected_step_ids"), list):
                filtered.append(issue)
                continue
            refs = [
                StepPlanAgent._normalize_feedback_step_id(ref)
                for ref in issue["affected_step_ids"]
            ]
            refs = [ref for ref in refs if ref is not None and ref not in excluded_ids]
            if refs:
                filtered.append({**issue, "affected_step_ids": refs})
        return {**response, "semantic_alignment_issues": filtered}

    @classmethod
    def _filter_step_references(cls, response: Dict[str, Any], known_step_ids: set[int]):
        adjustments = response.get("step_level_adjustments")
        issues = response.get("semantic_alignment_issues")
        refs = [
            step.get("step_id") for step in adjustments if isinstance(step, dict)
        ] if isinstance(adjustments, list) else []
        if isinstance(issues, list):
            for issue in issues:
                if isinstance(issue, dict) and isinstance(issue.get("affected_step_ids"), list):
                    refs.extend(issue["affected_step_ids"])
        invalid_ids = {
            ref for value in refs
            if (ref := StepPlanAgent._normalize_feedback_step_id(value)) is not None
            and ref not in known_step_ids
        }
        filtered = cls._filter_semantic_step_ids(response, invalid_ids)
        if isinstance(adjustments, list):
            filtered = {
                **filtered,
                "step_level_adjustments": [
                    {**item, "step_id": ref} if isinstance(item, dict) and ref is not None else item
                    for item in adjustments
                    if not isinstance(item, dict)
                    or (ref := StepPlanAgent._normalize_feedback_step_id(item.get("step_id"))) not in invalid_ids
                ],
            }
        return filtered, invalid_ids

    @classmethod
    def _reconcile_removal_semantic_conflicts(cls, response: Dict[str, Any]) -> Dict[str, Any]:
        adjustments = response.get("step_level_adjustments")
        if not isinstance(adjustments, list):
            return response
        removed = {
            step_id for item in adjustments
            if isinstance(item, dict) and item.get("action") == "remove_step"
            and (step_id := StepPlanAgent._normalize_feedback_step_id(item.get("step_id"))) is not None
        }
        return cls._filter_semantic_step_ids(response, removed) if removed else response

    @staticmethod
    def _assign_stable_issue_ids(
        response: Dict[str, Any],
        replan_round: int,
    ) -> Dict[str, Any]:
        """Assign deterministic IDs so issue closure does not depend on model wording."""
        normalized = dict(response)
        adjustments = []
        for index, raw_item in enumerate(response.get("step_level_adjustments", []) or [], 1):
            item = dict(raw_item) if isinstance(raw_item, dict) else raw_item
            if isinstance(item, dict):
                step_id = item.get("step_id", "unknown")
                action = str(item.get("action") or "adjust").strip().replace("_", "-")
                item["issue_id"] = (
                    f"refinement-r{replan_round}-step-{step_id}-{action}-{index}"
                )
                RefinementAgent._coerce_suggested_replacement(item)
                RefinementAgent._normalize_repair_constraints(item)
            adjustments.append(item)
        normalized["step_level_adjustments"] = adjustments

        semantic_issues = []
        for index, raw_item in enumerate(response.get("semantic_alignment_issues", []) or [], 1):
            item = dict(raw_item) if isinstance(raw_item, dict) else raw_item
            if isinstance(item, dict):
                issue_type = str(item.get("issue_type") or "semantic").replace("_", "-")
                step_ids = "-".join(
                    str(step_id)
                    for step_id in (item.get("affected_step_ids") or [])
                ) or "unknown"
                item["issue_id"] = (
                    f"refinement-r{replan_round}-{issue_type}-steps-{step_ids}-{index}"
                )
                RefinementAgent._normalize_repair_constraints(item)
            semantic_issues.append(item)
        normalized["semantic_alignment_issues"] = semantic_issues

        dataset_actions = response.get("dataset_actions")
        if isinstance(dataset_actions, list):
            normalized["dataset_actions"] = [
                {**item, "issue_id": f"refinement-r{replan_round}-dataset-{index}"}
                if isinstance(item, dict) else item
                for index, item in enumerate(dataset_actions, 1)
            ]
        return normalized

    @staticmethod
    def _reconcile_removal_dependents(
        response: Dict[str, Any],
        task_plan: Any,
    ) -> Dict[str, Any]:
        """Flag `keep` verdicts that depend on a step this review asked to remove.

        `remove_step` 只描述被删节点，不描述其下游。实测中 refinement 同时要求删除
        step 3/5 又要求 keep step 6/7，而 6/7 正消费 3/5 的产出：删生产者、留消费者，
        local patch 必然过不了 DAG 契约，只能升级 full replan —— 而 full replan 会
        重新编号，把 id-keyed 的约束推入错位。归因应留在这里，而不是等下游报错。

        本方法不改删除意图，只把矛盾的 `keep` 降级为 `add_conversion_step` 并写明
        断掉的依赖，让 StepPlan 明确知道该节点的输入必须重新接。无法判定依赖关系时
        不做改动。
        """
        adjustments = response.get("step_level_adjustments")
        if not isinstance(adjustments, list) or not isinstance(task_plan, list):
            return response

        removal_ids = {
            item.get("step_id")
            for item in adjustments
            if isinstance(item, dict) and item.get("action") == "remove_step"
        }
        removal_ids.discard(None)
        if not removal_ids:
            return response

        # 产出 artifact -> 生产步骤，用于把消费引用解析回被删的生产者。
        producer_by_output: Dict[str, Any] = {}
        for step in task_plan:
            if not isinstance(step, dict):
                continue
            for output in step.get("outputs") or []:
                if isinstance(output, dict) and str(output.get("id") or "").strip():
                    producer_by_output[str(output["id"]).strip()] = step.get("id")

        broken_deps: Dict[Any, List[str]] = {}
        for step in task_plan:
            if not isinstance(step, dict) or step.get("id") in removal_ids:
                continue
            for item in step.get("inputs") or []:
                if not isinstance(item, dict) or item.get("source_kind") != "step_output":
                    continue
                source_id = str(item.get("source_id") or "").strip()
                if producer_by_output.get(source_id) in removal_ids:
                    broken_deps.setdefault(step.get("id"), []).append(source_id)

        if not broken_deps:
            return response

        normalized = dict(response)
        reconciled = []
        for item in adjustments:
            if (
                not isinstance(item, dict)
                or item.get("action") != "keep"
                or item.get("step_id") not in broken_deps
            ):
                reconciled.append(item)
                continue
            step_id = item.get("step_id")
            lost = sorted(set(broken_deps[step_id]))
            item = dict(item)
            item["action"] = "add_conversion_step"
            item["reason"] = (
                f"{item.get('reason') or ''} "
                f"[deterministic reconciliation] This step was reviewed as `keep`, but it "
                f"consumes {lost} produced by step(s) "
                f"{sorted(pid for pid in removal_ids if pid is not None)} that this same "
                "review asked to remove. Keeping it unchanged would leave a dangling "
                "dependency, so its inputs must be re-sourced from surviving steps."
            ).strip()
            # action 已从 keep 变为 add_conversion_step，约束契约要求至少一维非空
            # （keep 允许全空）。必须按新 action 重新归一化，否则 data_type 校验会
            # 报 "all constraint dimensions are empty"。
            RefinementAgent._normalize_repair_constraints(item)
            logger.info(
                f"[RefinementAgent] step {step_id} kept but depends on removed "
                f"output(s) {lost}; downgraded keep -> add_conversion_step"
            )
            reconciled.append(item)
        normalized["step_level_adjustments"] = reconciled
        return normalized

    @staticmethod
    def _coerce_suggested_replacement(item: Dict[str, Any]) -> None:
        """Coerce the optional suggested_replacement hint to a string in place.

        The output contract declares suggested_replacement as a string, but the
        model occasionally emits a scalar, list, object, or null. This field is an
        advisory hint (compiled into preferred_function_names downstream), so a
        malformed type must not hard-fail the whole refinement. Scalars and string
        lists are coerced; unusable shapes (dict/null/bool) drop the key so the
        strict contract validation on critical fields stays intact.
        """
        if "suggested_replacement" not in item:
            return
        value = item.get("suggested_replacement")
        if isinstance(value, str):
            return
        if isinstance(value, bool):
            item.pop("suggested_replacement", None)
            return
        if isinstance(value, (int, float)):
            item["suggested_replacement"] = str(value)
            return
        if isinstance(value, list):
            parts = [
                str(part).strip()
                for part in value
                if isinstance(part, (str, int, float))
                and not isinstance(part, bool)
                and str(part).strip()
            ]
            if parts:
                item["suggested_replacement"] = ", ".join(parts)
            else:
                item.pop("suggested_replacement", None)
            return
        item.pop("suggested_replacement", None)

    _REPAIR_CONSTRAINT_LIST_FIELDS = (
        "preferred_function_names",
        "forbidden_function_names",
        "required_input_semantics",
        "required_output_semantics",
    )

    @staticmethod
    def _normalize_repair_constraints(item: Dict[str, Any]) -> None:
        """Repair partially-shaped repair_constraints in place.

        约束的五个维度是 TASK_PLANNING 侧闭合校验的机器可读输入，契约要求键在验证时必须存在
        且为合法 dict（data_type.validate_repair_constraints）。以下情形需确定性补全：
          - 模型整体省略该键（None / 缺失）
          - 模型输出了非 dict 类型（字符串、列表等）
          - 模型输出了部分维度（缺字段 / 字段类型错误）
          - 模型输出了所有维度均为空的 dict（仅对非 keep 步骤触发验证错误）

        策略：repair_constraints 始终以合法 dict 写回 item，**从不 pop**。
        对于非 keep 步骤在所有维度归一化后仍为空的情况，用 suggested_replacement 或
        action 名称填入 required_operation，保证至少一个维度非空，满足验证契约。
        这样做不伪造实质约束，仅提供最小描述；TASK_PLANNING 仍可凭 action / reason /
        suggested_replacement 字段理解修复意图；闭合校验也能正常运行。
        """
        action = str(item.get("action") or "").strip()
        value = item.get("repair_constraints")

        if not isinstance(value, dict):
            # 模型输出了 None / 非 dict 类型，补全为最小合法结构。
            if action == "keep":
                value = {"required_operation": ""}
            elif action == "remove_step":
                # remove_step 惯例：required_operation 填 "none" 以通过非空检查。
                value = {"required_operation": "none"}
            else:
                # 其他 action：尝试从 suggested_replacement 提取操作描述。
                suggested = str(item.get("suggested_replacement") or "").strip()
                value = {"required_operation": suggested or action}

        normalized = dict(value)
        required_operation = normalized.get("required_operation")
        if isinstance(required_operation, bool) or not isinstance(
            required_operation, (str, int, float)
        ):
            normalized["required_operation"] = ""
        else:
            normalized["required_operation"] = str(required_operation)

        for field_name in RefinementAgent._REPAIR_CONSTRAINT_LIST_FIELDS:
            raw = normalized.get(field_name)
            if isinstance(raw, str):
                raw = [raw]
            elif not isinstance(raw, list):
                raw = []
            normalized[field_name] = [
                str(entry).strip()
                for entry in raw
                if isinstance(entry, (str, int, float))
                and not isinstance(entry, bool)
                and str(entry).strip()
            ]

        # 非 keep 步骤在所有维度归一化后仍为空时，填入最小 required_operation，
        # 避免触发 "all constraint dimensions are empty" 验证错误。
        # 不 pop：validate_repair_constraints 对缺失键同样报 "must be an object"。
        if action != "keep" and not bool(
            normalized["required_operation"].strip()
            or any(normalized[f] for f in RefinementAgent._REPAIR_CONSTRAINT_LIST_FIELDS)
        ):
            suggested = str(item.get("suggested_replacement") or "").strip()
            normalized["required_operation"] = suggested or action

        item["repair_constraints"] = normalized

    @classmethod
    def _strip_planner_self_assessments(
        cls,
        *,
        dataset_info: Any,
        required_datasets: List[Any],
        task_plan: List[Any],
        execution_contract: Any,
    ) -> Tuple[Dict[str, Any], List[Any], List[Any], Optional[Dict[str, Any]]]:
        """Physically strip planner self-assessments / scientific_test_design before review."""
        clean_ds_info = (
            {
                k: copy.deepcopy(v)
                for k, v in dataset_info.items()
                if k not in cls._SELF_ASSESSMENT_STRIP_KEYS
            }
            if isinstance(dataset_info, dict)
            else {}
        )
        clean_reqs = [
            {
                k: copy.deepcopy(v)
                for k, v in req.items()
                if k not in cls._SELF_ASSESSMENT_STRIP_KEYS
            }
            if isinstance(req, dict)
            else copy.deepcopy(req)
            for req in (required_datasets or [])
        ]
        clean_steps = [
            {
                k: copy.deepcopy(v)
                for k, v in step.items()
                if k not in cls._SELF_ASSESSMENT_STRIP_KEYS
            }
            if isinstance(step, dict)
            else copy.deepcopy(step)
            for step in (task_plan or [])
        ]
        clean_contract = (
            {
                k: copy.deepcopy(v)
                for k, v in execution_contract.items()
                if k not in cls._SELF_ASSESSMENT_STRIP_KEYS
            }
            if isinstance(execution_contract, dict)
            else execution_contract
        )
        return clean_ds_info, clean_reqs, clean_steps, clean_contract

    @staticmethod
    def _build_actual_binding_evidence(
        dataset_info: Dict[str, Any],
        required_datasets: List[Dict[str, Any]],
        task_plan: List[Dict[str, Any]],
        execution_contract: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build planner-independent summary of actual bound assets and consuming step lineage."""
        base_only = (
            {
                k: v
                for k, v in dataset_info.items()
                if k not in {"required_datasets", "resolved_datasets"}
            }
            if isinstance(dataset_info, dict)
            else {}
        )
        manifest_by_req: Dict[str, Dict[str, Any]] = {}
        for item in ((execution_contract or {}).get("data_access_manifest") or []):
            if isinstance(item, dict) and str(item.get("requirement_id") or "").strip():
                manifest_by_req[str(item["requirement_id"]).strip()] = item

        consuming_steps: Dict[str, List[int]] = {}
        base_consuming_steps: List[int] = []
        # consumers = {}
        for step in task_plan or []:
            if not isinstance(step, dict) or type(step.get("id")) is not int:
                continue
            sid = step["id"]
            for inp in step.get("inputs") or []:
                if not isinstance(inp, dict):
                    continue
                sk = str(inp.get("source_kind") or "").strip()
                src_id = str(inp.get("source_id") or "").strip()
                # if sk == "step_output" and src_id:
                    # consumers.setdefault(src_id, {})[sid] = str(step.get("description") or "")[:240]
                if sk == "required_dataset" and src_id:
                    if sid not in consuming_steps.setdefault(src_id, []):
                        consuming_steps[src_id].append(sid)
                elif sk == "base_dataset":
                    if sid not in base_consuming_steps:
                        base_consuming_steps.append(sid)

        bound_items: List[Dict[str, Any]] = []
        for req in required_datasets or []:
            if not isinstance(req, dict):
                continue
            req_id = str(req.get("id") or "").strip()
            m_entry = manifest_by_req.get(req_id) or {}
            resolved = bound_product(req) or m_entry
            bound_id = str(
                resolved.get("id")
                or resolved.get("ee_id")
                or m_entry.get("source")
                or ""
            ).strip()
            bound_items.append({
                "requirement_id": req_id,
                "scientific_role": req.get("scientific_role", ""),
                "execution_requirement_level": req.get("execution_requirement_level", ""),
                "bound_dataset_id": bound_id,
                "bound_title": str(
                    resolved.get("title")
                    or m_entry.get("dataset_title")
                    or req.get("name")
                    or ""
                ).strip(),
                "temporal_coverage": extract_temporal_interval(resolved) or (resolved.get("constraint_report") or {}).get("catalog_window"),
                "analysis_window": req.get("temporal_coverage"),
                "catalog_description": str(resolved.get("description") or "")[:900],
                "catalog_fields": (resolved.get("constraint_report") or {}).get("catalog_band_sample"),
                "requested_scale": req.get("spatial_resolution"),
                "spatial_bbox": extract_spatial_bbox(resolved),
                "spatial_resolution_m": extract_dataset_resolution_meters(resolved),
                "temporal_cadence_days": extract_dataset_cadence_days(resolved),
                "consuming_step_ids": consuming_steps.get(req_id, []),
            })

        return {
            "base_dataset": {
                "identifiers": sorted(extract_base_asset_identifiers(base_only)),
                "physical_domain": infer_dataset_physical_domain(base_only),
                "temporal_coverage": extract_temporal_interval(base_only),
                "spatial_bbox": extract_spatial_bbox(base_only),
                "spatial_resolution_m": extract_dataset_resolution_meters(base_only),
                "temporal_cadence_days": extract_dataset_cadence_days(base_only),
                "consuming_step_ids": base_consuming_steps,
            },
            "bound_required_datasets": bound_items,
            # "shared_input_operations": {source: uses for source, uses in consumers.items()
                                        # if len(uses) > 1},
        }

    _RESOLVED_DATASET_UI_NOISE_KEYS = frozenset({
        "thumbnail_url",
        "terms_of_use",
        "sample_code",
        "stac_url",
        "docs",
        "doc_url",
        "candidate_identity_evidence",
        "global_coverage_evidence",
        "license",
        "relations",
    })

    @classmethod
    def _compact_resolved_dataset_for_prompt(cls, resolved: Any) -> Any:
        if not isinstance(resolved, dict):
            return resolved
        out: Dict[str, Any] = {}
        for k, v in resolved.items():
            if k in cls._RESOLVED_DATASET_UI_NOISE_KEYS or v in (None, "", [], {}):
                continue
            if k == "description" and isinstance(v, str) and len(v) > 900:
                out[k] = v[:900]
            else:
                out[k] = v
        return out

    @classmethod
    def _deduplicate_base_dataset_info(
        cls,
        dataset_info: Dict[str, Any],
        bound_req_ids: set[str],
    ) -> Dict[str, Any]:
        if not isinstance(dataset_info, dict):
            return {}
        base_ds = dataset_info.get("base_dataset")
        base_desc = base_ds.get("data_description") if isinstance(base_ds, dict) else None
        top_desc = dataset_info.get("data_description")
        has_primary_desc = base_desc not in (None, "", [], {}) or top_desc not in (None, "", [], {})

        base_dataset_info: Dict[str, Any] = {}
        for key, value in dataset_info.items():
            if key in {"required_datasets", "retrieved_datasets", "tool_prompt_hints"} or key in cls._SELF_ASSESSMENT_STRIP_KEYS:
                continue
            if key == "dataset_portrait_enriched_description" and has_primary_desc:
                if value == base_desc or value == top_desc:
                    continue
            if key == "resolved_datasets" and isinstance(value, dict):
                remaining = {
                    rid: rval
                    for rid, rval in value.items()
                    if str(rid) not in bound_req_ids
                }
                if not remaining:
                    continue
                value = remaining
            base_dataset_info[key] = value
        return base_dataset_info

    def _build_plan_refinement_prompt(
        self,
        goal: str,
        dataset_info: Dict[str, Any],
        task_plan: List[Dict[str, Any]],
        required_datasets: List[Dict[str, Any]],
        literature_review: List[Dict[str, Any]],
        resource_check_feedback: Optional[Dict[str, Any]],
        idea: Dict[str, Any],
        execution_contract: Optional[Dict[str, Any]] = None,
        prior_refinement_history: Optional[List[Dict[str, Any]]] = None,
        resource_memory_operators: Optional[List[Dict[str, Any]]] = None,
    ) -> str:

        # Project all nested data before formatting, including prior reviews and tool manifests.
        dataset_info, required_datasets, task_plan, execution_contract, prior_refinement_history = review_facts(
            [dataset_info, required_datasets, task_plan, execution_contract, prior_refinement_history]
        )
        # Only operational diagnostics may direct a repair. Dataset judgments are withheld.
        technical_failure = bool(operational_feedback(resource_check_feedback))
        resource_check_feedback = review_facts({
            key: value for key, value in (resource_check_feedback or {}).items()
            if key in {"unavailable_tools", "step_failures", "affected_steps", "weakest_step_id",
                       "suggested_task_type", "suggested_conversion_task"} and value
        })
        prompt = f"# Research Goal\n{goal}\n\n"

        prompt += base_band_unit_evidence(dataset_info)
        prompt += "# Scientific acceptance checks\n" + SCIENTIFIC_TEST_GUIDANCE + """
Trace each check through actual step IDs and inputs. A named control without a
distinguishing comparison is insufficient. If a gap invalidates the accepted inference,
request replan_feedback with should_replan=true. For a plan-side reasoning gap use
semantic_alignment_issues with the failing step, missing discrimination and required
operation. Route absent observations and implementation failures separately as below.
Accept justified limits that do not undermine the claim. Do not demand all rivals be excluded.

"""
        prompt += REVIEW_GUIDANCE
        prompt += "# Accepted Idea (semantic authority; do not modify)\n"
        prompt += json.dumps(idea, ensure_ascii=False, separators=(',', ':')) + "\n\n"

        prompt += """
The accepted idea is frozen. Test it even when it is likely false. Never replace its
predictor, proxy, mechanism, comparison or falsifier. Convert a suspected defect into
a validation experiment with an independent reference, a competing prediction and
a result that would refute the original. An alternative estimator may serve as a
comparator only. Check whether the main decision still evaluates the original quantity.
"""
        bound_req_ids = {
            str(req.get("id") or "").strip()
            for req in (required_datasets or [])
            if isinstance(req, dict)
            and str(req.get("id") or "").strip()
            and isinstance(req.get("resolved_dataset"), dict)
            and req.get("resolved_dataset")
        }
        if dataset_info:
            # 剔除与 base_dataset.data_description 重复的任务画像副本以及已由 required_datasets 承载的外部绑定副本。
            base_dataset_info = self._deduplicate_base_dataset_info(dataset_info, bound_req_ids)
            if base_dataset_info:
                prompt += f"# Base Dataset and Resource Information\n{json.dumps(base_dataset_info, ensure_ascii=False, separators=(',', ':'))}\n\n"

        clean_reqs_for_prompt = []
        for req in (required_datasets or []):
            if not isinstance(req, dict):
                clean_reqs_for_prompt.append(req)
                continue
            req_copy = {
                k: v
                for k, v in req.items()
                if k not in self._SELF_ASSESSMENT_STRIP_KEYS and k != "dataset_binding_proof"
            }
            if "resolved_dataset" in req_copy and isinstance(req_copy["resolved_dataset"], dict):
                req_copy["resolved_dataset"] = self._compact_resolved_dataset_for_prompt(
                    req_copy["resolved_dataset"]
                )
            clean_reqs_for_prompt.append(req_copy)
        prompt += "# Required External Datasets (StepPlan contract)\n"
        prompt += json.dumps(clean_reqs_for_prompt, ensure_ascii=False, separators=(',', ':')) + "\n\n"

        actual_binding_evidence = self._build_actual_binding_evidence(
            dataset_info=dataset_info if isinstance(dataset_info, dict) else {},
            required_datasets=required_datasets or [],
            task_plan=task_plan if isinstance(task_plan, list) else [],
            execution_contract=execution_contract,
        )
        prompt += "# Actual Dataset Bindings & Scale/Coverage Evidence (Independent Verification)\n"
        prompt += json.dumps(actual_binding_evidence, ensure_ascii=False, separators=(',', ':')) + "\n\n"

        prompt += "# Current Task Plan\n"
        for i, step in enumerate(task_plan, 1):
            # implementation_candidates 是确定性查表证据，由 StepPlan 的本地选择逻辑消费；
            # 单个 step 可携带上千条候选函数，注入 prompt 只会挤占上下文而不影响 refinement 判断。
            if isinstance(step, dict):
                step_view = {
                    key: value
                    for key, value in step.items()
                    if key != "implementation_candidates"
                    and key not in self._SELF_ASSESSMENT_STRIP_KEYS
                }
                bindings = step_view.get("resolved_dataset_bindings")
                if isinstance(bindings, dict) and bindings:
                    step_view["resolved_dataset_bindings"] = {
                        bk: (
                            {
                                fk: bv[fk]
                                for fk in ("requirement_id", "id", "ee_id", "title", "name", "source")
                                if bv.get(fk) not in (None, "")
                            }
                            if isinstance(bv, dict)
                            else bv
                        )
                        for bk, bv in bindings.items()
                    }
            else:
                step_view = step
            prompt += f"## Step {i}\n{json.dumps(step_view, ensure_ascii=False, separators=(',', ':'))}\n\n"

        if literature_review:
            prompt += "# Relevant Literature\n"
            for i, item in enumerate(literature_review[:5], 1):
                if isinstance(item, dict):
                    title = item.get("title", "")
                    content = item.get("abstract", item.get("content", ""))
                    prompt += f"## [{i}] {title}\n{content}\n\n"

        if resource_check_feedback:
            prompt += "# Resource Check Feedback (fix required before re-check)\n"
            tools = resource_check_feedback.get("unavailable_tools", [])
            if tools:
                prompt += f"Unavailable tools: {tools}\n"
            steps = resource_check_feedback.get("affected_steps", [])
            if steps:
                prompt += f"Affected steps: {steps}\n"

            # Commit 5: 消费 Commit 4 结构化诊断
            step_failures = resource_check_feedback.get("step_failures", [])
            weakest_step_id = resource_check_feedback.get("weakest_step_id")
            suggested_tt = resource_check_feedback.get("suggested_task_type", "")
            suggested_conv = resource_check_feedback.get("suggested_conversion_task", "")

            if step_failures:
                prompt += "\n## Step-Level Failure Diagnostics\n"
                if weakest_step_id is not None:
                    prompt += f"Weakest step ID: {weakest_step_id}\n"
                prompt += "\nFailed steps:\n"
                for sf in step_failures:
                    prompt += (
                        f"- Step {sf.get('step_id', '?')} ({sf.get('step_name', '')}): "
                        f"{sf.get('failure_type', '')} — {sf.get('detail', '')}\n"
                    )
                    gap = sf.get("gap_type", "")
                    if gap:
                        prompt += f"  gap_type: {gap}\n"
                    stt = sf.get("suggested_task_type", "")
                    if stt:
                        prompt += f"  suggested_task_type: {stt}\n"
                prompt += "\n"

            if suggested_tt:
                prompt += f"Suggested alternative task_type: {suggested_tt}\n"
            if suggested_conv:
                prompt += f"Suggested conversion: {suggested_conv}\n"
            prompt += "\n"

        if isinstance(resource_memory_operators, list) and resource_memory_operators:
            compact_rc_ops = [
                {
                    "id": op.get("id"),
                    "failure_axis": (op.get("trigger") or {}).get("failure_axis"),
                    "observational_pattern": (op.get("trigger") or {}).get("observational_pattern"),
                    "action_type": (op.get("operator") or {}).get("action_type"),
                    "instruction": (op.get("operator") or {}).get("instruction"),
                    "regime_boundary": op.get("regime_boundary"),
                }
                for op in resource_memory_operators
                if isinstance(op, dict)
            ]
            if compact_rc_ops:
                prompt += "# Resource & Proxy Pitfall Memory (Active Operators)\n"
                prompt += (
                    "Historical resource-binding and proxy pitfalls retrieved for this task. "
                    "Use them when advising dataset replacements or step adjustments:\n"
                )
                prompt += json.dumps(review_facts(compact_rc_ops), ensure_ascii=False, separators=(",", ":")) + "\n\n"

        # Commit 5: 展示 execution_contract 的结构化验证结果（无论成功或失败路径）
        if execution_contract:
            validations = execution_contract.get("step_tool_validations", [])
            score = execution_contract.get("tool_reachability_score", 1.0)
            compatibility_passed = execution_contract.get(
                "implementation_compatibility_passed",
                False,
            )
            weakest_step_id = execution_contract.get("weakest_step_id")
            # plan_dag_valid = execution_contract["plan_dag_valid"]
            # plan_dag_issues = execution_contract["plan_dag_issues"]
            manifest = execution_contract.get("data_access_manifest", [])

            prompt += "# Resource Check Validation Summary\n"
            prompt += f"Plan-level tool reachability score (min of all steps): {score}\n"
            prompt += f"Selected implementations operation-compatible: {compatibility_passed}\n"
            if weakest_step_id is not None:
                prompt += f"Weakest step ID: {weakest_step_id}\n"
            # prompt += f"Plan DAG valid: {plan_dag_valid}\n\n"

            if validations:
                prompt += "## Step Tool Validation Scores\n"
                for v in validations:
                    prompt += (
                        f"- Step {v.get('step_id', '?')}: "
                        f"score={v.get('score', '?')}, "
                        f"level={v.get('validation_level', '?')}, "
                        f"fn={v.get('function_name', 'N/A')}, "
                        f"pkg={v.get('package', 'N/A')}"
                    )
                    gap = v.get("gap_type", "")
                    if gap:
                        prompt += f", gap={gap}"
                    prompt += (
                        f", operation_compatible={v.get('operation_compatible', False)}, "
                        f"compatibility_status={v.get('operation_compatibility_status', '')}"
                    )
                    prompt += "\n"
                prompt += "\n"

            # if plan_dag_issues:
                # prompt += "## Plan DAG Issues\n"
                # for issue in plan_dag_issues:
                    # prompt += f"- {json.dumps(issue, ensure_ascii=False)}\n"
                # prompt += "\n"

            if manifest:
                manifest = [{key: row[key] for key in (
                    "requirement_id", "source", "id", "dataset_title", "access_mode",
                    "spatial_coverage", "temporal_coverage", "constraint_report", "connectivity_probe",
                ) if key in row} for row in manifest if isinstance(row, dict)]
                prompt += "## Asset sources and access evidence\n"
                prompt += json.dumps(manifest, ensure_ascii=False) + "\n"

        # For shared_input_operations compare the fields actually used by each branch.
        prompt += """
Use the bound ID and its catalog evidence for version, fields and native support.
Never infer a different edition from memory or invent an asset ID. Treat absent
metadata as unknown. Distinguish acquisition dates, baseline and paired test dates.
Compare native support to the actual statistical unit. Aggregating finer inputs is
valid; interpolation cannot create independent samples. If existing signals suffice,
patch filters, aggregation, contrasts or tools without replacing products.
Check the directional prediction, broader question and proxy interpretation separately.
A valid primary association cannot establish a different temporal operator or attribution.
Verify calibration on the exact asset, dated changes independent of the response,
and matched validation errors for superiority claims. A conditional fallback that
loses the estimand cannot support the decision. Request missing native observations
when no transformation of existing fields can recover the quantity.
Trace each side of the frozen contrast to the actual source fields and transforms.
Shared provenance alone is fine. If the claim requires distinct signals, verify
that the second branch really observes a distinct signal or validates its recovery.
A renamed trend of a clipped signal cannot recover changes lost to clipping.
Do not credit implicit calibration, unused fields or an unimplemented correction.
If a necessary observation is missing, request that signal and its use, not a
guessed replacement. Cite the incompatible catalog fact before alleging a mismatch.
"""
        if prior_refinement_history:
            prompt += "# Prior Refinement Rounds (recheck against current evidence)\n"
            prompt += json.dumps(prior_refinement_history, ensure_ascii=False, separators=(',', ':')) + "\n"
            # 4. Only flag genuinely unfixed errors or newly introduced execution/DAG/semantic defects. If prior directives were reasonably satisfied and no blocking defect remains, output `mode=final_review`, `should_replan=false`, and `semantic_alignment_issues=[]`.
            prompt += """Cross-round consistency rules:
1. Step numbers are local to a revision. Completed edits describe past changes only. Review the current operations independently against the accepted claim. A removed operation has no current target. Ground each new adjustment in current inputs, operation and outputs.
2. Keep supported decisions. Retract obsolete objections when the current product facts or computation resolve them. A past approval cannot validate an unsupported proxy. Recheck the entire frozen comparison after local fixes.
3. **Avoid Unresolvable Dataset Loops & Self-Contradictions**: Do NOT repeat a `dataset_actions` request for an external dataset that prior rounds already failed to resolve or already replaced with an accepted proxy, unless you provide a concrete distinct alternative or the step has no executable operationalization. Never remove a dataset/step in `step_level_adjustments` while simultaneously requesting the same dataset in `dataset_actions`.
4. Only flag genuinely unfixed errors or newly introduced execution/semantic defects. If prior directives were reasonably satisfied and no blocking defect remains, output `mode=final_review`, `should_replan=false`, and `semantic_alignment_issues=[]`.

"""

        prompt += """# Joint Mechanism, Plan and Data Acceptance
Refinement owns scientific review and acceptance of this candidate plan. Review the
accepted Idea, current task_plan and actual asset evidence together in one loop.
First trace the hypothesis through mechanism-relevant operations, controls and falsification
tests to the final outputs. Then check actual input capabilities for each operation.
For every gap distinguish:
- Derivable with current observations: request step_level_adjustments for the missing
  intermediate operation. Specify its inputs, output and consuming test step, including
  common spatial support, temporal windows (judge the actual period against the frozen
  claim; a shorter period than the planner preferred is valid if required events,
  duration and comparisons remain supported), units, QA/missingness and aggregation rules
  where relevant. Recheck whether these transformations preserve the target comparison
  and mechanism (e.g. mixed pixels or temporal averaging can destroy identifiability).
- A genuinely absent observable or incompatible support that processing cannot recover:
  request dataset_actions and the associated integration/analysis step changes. Explain
  why the existing observations cannot supply the necessary signal.
Unprocessed or not-yet-merged datasets are not by themselves missing observations.
A proposal need not have executed its processing or demonstrated the hypothesis already;
it MUST specify a scientifically adequate, connected route to perform that test.
Do not demand empirical proof of every assumption before planning. Check necessary
assumptions through appropriate controls, sensitivity tests or justified applicability limits.
Do not audit identifiers, idea types or expected benefits as observable scientific claims.
On subsequent rounds read prior directives and inspect their implementation in the current
plan. Recheck affected downstream operations as well as the edited step. Do not require
verbatim repetition of claims or operation text. Final acceptance requires both mechanism
coverage and adequate data-to-test operations, even when ResourceCheck reports success.
Use the existing feedback fields and step/requirement IDs; do not rewrite the Idea.

# Idea-Authoritative Data Sufficiency Review
First classify the accepted idea from its own semantics:
- Base-data-only: the provided base dataset is sufficient to test the core hypothesis,
  mechanism-relevant comparison, every mechanism-chain link, and the falsification condition.
- External-signal-dependent: the accepted idea explicitly depends on one or more external
  signals beyond the provided base dataset.

Apply these rules:
1. `required_datasets: []` is valid for a base-data-only idea when the task plan can test the
   core hypothesis, required comparison, mechanism chain, and falsification condition with the base dataset.
2. Never require driver, exposure, impact, validation, or any other auxiliary dataset merely
   to increase the number of data sources or make the plan look more discovery-oriented.
3. For an external-signal-dependent idea, check that each external signal explicitly required
   by the accepted idea, or logically necessary to operationalize its fixed hypothesis,
   mechanism, comparison, observable, or falsification condition, appears in
   `required_datasets` and is operationalized by task-plan steps through `inputs` entries
   whose `source_kind` is `required_dataset`.
4. Candidate datasets and proposed controls are non-binding evidence.
   They are not `required_datasets` unless the accepted idea explicitly depends on them.
5. A plan may add operational bridge variables, preprocessing datasets, controls, validation
   references, or intermediate indicators when they are necessary to make the accepted idea
   executable and do not change the idea's scientific claim, mechanism, study object,
   target observable, comparison, or falsification condition.
6. An external requirement that is neither explicitly idea-dependent nor an allowed
   operational bridge is a plan-contract issue; ask TASK_PLANNING to remove or correct it.
   A missing idea-dependent or logically necessary bridge signal is also a plan issue; ask
   TASK_PLANNING to add and operationalize the requirement.
7. Audit observability hop by hop: trace `idea.theoretical_mechanism.mechanism_chain`,
   `assumptions`, and `computability_and_falsifiability` against `task_plan`. Check whether
   each intermediate mechanism signal, key confound control, falsification covariate, and
   necessary operational bridge can be derived or observed from `base_dataset` or the bound
   `required_datasets`. If any necessary signal is missing, request `mode=replan_feedback`
   and `should_replan=true` even if the original `required_datasets` omitted it. If the existing
   data cover the hypothesis, comparison, mechanism chain, and falsification condition, do not
   require auxiliary external data.
8. For each missing signal, use `dataset_actions`: write the signal or dataset to add and
   its intended integration step (e.g. `Step 4`) in `action` when known. In `reason`, name the
   mechanism link or falsification test it supports, explain why current data cannot supply it,
   and give concrete physical observables or product keywords for retrieval. Use
   `step_level_adjustments` for any necessary preprocessing or changes to analysis inputs.

Only an actual plan/data-contract mismatch should trigger `mode=replan_feedback` and
`should_replan=true`. Reuse `feedback_summary`, `step_level_adjustments`, and
`dataset_actions`; do not invent new fields and do not propose changes to the accepted idea.

"""

        prompt += """# Semantic Alignment Check
After confirming executability and data sufficiency, check whether task_plan faithfully
operationalizes the accepted idea. The idea is the semantic authority; the plan is the only
object that may be changed by this review.

Populate `semantic_alignment_issues` ONLY when ALL of the following are true:
1. Evaluate the plan semantics separately from tool or data access issues.
2. The task_plan omits, contradicts, or exceeds semantics already fixed by the accepted idea.
3. The issue is NOT a missing dataset, unavailable tool, or step execution failure
   (those belong in step_level_adjustments / dataset_actions).

Three issue types:
- `plan_mechanism_mismatch`: task_plan uses a mechanism or analytical path that contradicts
  the mechanism fixed by the accepted idea.
- `missing_idea_operationalization`: task_plan omits a hypothesis, comparison, observable,
  or falsification condition fixed by the accepted idea.
- `plan_scope_overreach`: task_plan introduces claims, mechanisms, study objects, target
  observables, comparisons, or falsification conditions beyond the accepted idea.

Do NOT mark a plan as unfaithful merely because it adds operational bridge steps or datasets
needed to execute a top-level idea. Treat these additions as allowed when they only connect,
preprocess, control, validate, or derive intermediate variables for the accepted idea and do
not introduce a new scientific claim or change the idea semantics listed above.

For each issue, specify:
- `affected_step_ids`: task-plan step IDs that require correction
- `severity`: high | medium | low
- `reason`: why the plan is not faithful to the accepted idea
- `evidence`: cite the accepted idea semantics and specific task-plan steps
- `plan_fix`: tell TASK_PLANNING how to adjust steps, data requirements, or tools
- `repair_constraints`: the machine-checkable required operation, preferred/forbidden
  function names, and required input/output semantics that the repaired plan must satisfy

If no semantic alignment issues exist, output an empty array `[]` for `semantic_alignment_issues`.
Never request an idea-field edit or make the idea conform to the current plan.

"""

        if technical_failure:
            prompt += """# Task
Review the current task plan and produce a **targeted** replan feedback report for TASK_PLANNING.

Requirements:
1. Do NOT rewrite the task plan directly — TASK_PLANNING is the sole plan author.
2. Inspect the actual source and access evidence for each required measurement.
3. Preserve already bound datasets whenever possible. Do not replace a bound dataset unless there is a clear blocking reason.
4. For each failed step (score < 0.6 OR operation_compatible=false), output a specific `step_level_adjustments` entry with:
   - `step_id`: the failing step
   - `action`: one of replace_tool, replace_function, change_task_type, add_conversion_step, remove_step
   - `reason`: why this specific fix is needed
   - `suggested_replacement`: concrete alternative (tool name, function, or task_type)
   - `repair_constraints`: REQUIRED for every non-keep step. `required_operation` MUST be a
     short non-empty phrase describing the key operation the repaired step must perform
     (e.g. `zonal statistics`, `point sampling`, `Pearson correlation`). Even if you have no
     specific preferred/forbidden functions or semantic requirements, you MUST still fill in
     `required_operation`. Use empty arrays only for list dimensions that genuinely do not apply.
5. For steps that passed both checks (score >= 0.6 AND operation_compatible=true) and need no integration or scientific corrections, use action=keep.
6. Distinguish gap types:
   - coverage_gap (task_type valid but function not found): suggest replace_function or replace_tool
   - capability_gap (task_type not in closed set): suggest change_task_type
7. If the plan is executable but violates the idea-authoritative sufficiency rules above, still output `replan_feedback` with `should_replan=true`, and use `dataset_actions` to identify missing, unjustified, or incorrectly operationalized external requirements.
8. Preserve the original research goal and all valid steps.
9. Set mode to `replan_feedback` and should_replan to true.
"""
        else:
            prompt += """# Task
Independently review the current plan and product evidence.

Requirements:
1. Confirm executability, idea fidelity, and data sufficiency under the idea-authoritative rules above.
2. If the task plan or data contract does not operationalize the accepted idea, output `mode=replan_feedback` and `should_replan=true`.
3. Complete the hop-by-hop mechanism audit. Use `dataset_actions` for missing external observations needed for the frozen test, and for unjustified requirements. Give the missing signal and target step in `action`, and its scientific role, current data gap, and concrete retrieval clues in `reason`.
4. For each step, output a step_level_adjustments entry with action=keep if it passed and does not need structural reframing.
5. Output `mode=final_review` and `should_replan=false` when the plan is executable and faithful to the idea. This includes sufficient base-data-only plans with `required_datasets: []`.
"""
        # 1. `measurement`: verify observable/proxy validity, error and circularity risk, actual DAG lineage
        # adjustment, or orthogonal contrast connected in the DAG ancestor cone of the test step.
        # verify the actual inputs and contrast in the test lineage; reject an unimplemented
        prompt += """
# Structured Action Contract
An empty `dataset_actions` or `tool_actions` list is valid when no corresponding issue exists.
Every item that is present in either list must contain:
- `action`: a non-empty instruction describing what TASK_PLANNING should change.
- `reason`: a non-empty explanation grounded in the accepted idea, current plan, or resource diagnostics.
For `dataset_actions`, put the dataset and any target step references in the action and reason text.

Every `step_level_adjustments` and `semantic_alignment_issues` item must include `repair_constraints`.
For every non-keep step, `required_operation` MUST be a short non-empty phrase describing what the
repaired step must do (e.g. `independent group comparison`, `Pearson correlation`, `zonal statistics`,
`point sampling`). A replacement suggestion is advisory prose unless it is also copied into
`preferred_function_names`; the currently rejected function belongs in `forbidden_function_names`.
Use empty arrays for list dimensions that genuinely do not apply, but `required_operation` must
never be empty for non-keep steps.
`issue_id` is assigned deterministically by the runtime after generation; do not spend output
tokens inventing one.

# Independent Three-Item Scientific Review (`scientific_review`)
Populate `scientific_review` (`measurement`, `test`, `rival`) strictly from the `Accepted Idea`,
`Actual Dataset Bindings & Scale/Coverage Evidence`, and final `task_plan` step inputs/operations.
Never trust planner self-claims or unbacked verification prose:
In each finding cite the actual calculation or contrast, not merely relevant products.
For a residual, reconstruct the equation with units and reference period. Fail direct
stock-minus-flow arithmetic, including cumulative flows treated as stored components
without a balance. Check which unobserved components remain in the residual.
For a transition claim, identify the two within-unit periods and the change estimator
for each predicted response. Fail a single full-period contrast of static groups.
For an external mask or control, name the bound source and input path. A product
mentioned only in prose cannot support a pass. Request missing data explicitly.
1. `measurement`: verify observable/proxy validity, error and circularity risk, the planned measurements
   (no target-outcome leakage into proxy definition or calibration without a held-out split; no
   validating a proxy by whether the hypothesis test passes), and actual bound dataset fit (role,
   temporal overlap, spatial overlap, resolution, non-duplication of base dataset unless using an
   orthogonal channel or independent held-out split).
2. `test`: verify that the hypothesis test comparison and falsification criterion test the anchored
   claim at its target scale. Never accept downgrading a mechanistic/directional claim or fine-scale
   contrast into descriptive summaries or coarse aggregates (`claim_fidelity="downgraded"` -> `verdict="fail"`).
3. `rival`: verify that the strongest plausible rival explanation (`competing_prediction`, key
   confounders) is addressed by a distinguishing control, conditioning, stratification, covariate
   adjustment, or orthogonal contrast used in the comparison.
Judge the strength of inference actually claimed. Do not upgrade prediction or
association to causal attribution. Request revision only for defects that change
the interpretation of the frozen test. Explain why the current contrast fails before
prescribing new evidence. For a rival, require a discriminating test. State what the two explanations predict
differently, the comparison and rejection rule. Use step_patch for design gaps;
describe the missing discrimination and leave method selection to StepPlan.
Accept an equivalent implemented contrast even if a previous suggestion named a different product. Reserve dataset_actions
for indispensable inputs (say why existing observations cannot distinguish the rival)
or invalid bindings. A suggested product is not itself a requirement. After redesign,
verify the actual inputs and contrast in the ordered plan; reject an unimplemented
control, circular evidence, or an optional "if available" test.
ResourceCheck verifies product availability. Trace multiple aliases of a primary product
to their actual fields. Require a distinct channel, independent split or a contrast with
divergent predictions. Reusing the same signal under a new name cannot isolate a rival.
Route every `verdict="fail"` via `route` (`step_patch`, `dataset_reselection`, or `both`) into
concrete `step_level_adjustments` / `semantic_alignment_issues` and/or `dataset_actions` (naming any
rejected product ID, required role, temporal/spatial overlap, resolution, and retrieval keywords),
and set `mode="replan_feedback"` and `should_replan=true`.
"""
        return review_facts(prompt)

    def _build_plan_refinement_system_prompt(self) -> str:
        # "bindings, and final step lineage without trusting planner self-assessments. "
        return (
            "You are a geospatial analysis plan reviewer. "
            "Your job is to critically examine a task execution plan and produce either a final review "
            "or a structured replan feedback report for TASK_PLANNING. "
            "The accepted idea is frozen. Review the plan and its evidence. Preserve valid tests in must_preserve. Request changes only for specific defects supported by the plan or product facts. When changing a measurement, trace the consequences through comparisons and final decision rules. "
            "Independently verify measurement (proxy independent verification, circularity/error, "
            "and actual bound data role/spatiotemporal/resolution fit), test (anchored comparison, "
            "falsification rule, and no claim/scale downgrade), and rival (strongest competing "
            "explanation and connected distinguishing control) from the Accepted Idea, actual "
            "bindings, and final step descriptions without trusting planner self-assessments. "
            "Distinguish missing processing steps from genuinely missing observations; "
            "unexecuted alignment is not evidence of infeasibility, but an omitted or invalid "
            "alignment or mechanism-control step requires targeted repair before acceptance. "
            "You receive step-level tool validation scores and failure diagnostics. "
            "When producing replan_feedback, focus on TARGETED per-step fixes — "
            "do not suggest rewriting the entire plan. Flag steps that failed "
            "reachability (score < 0.6) or operation compatibility, or need to integrate a missing signal. Leave steps that pass "
            "both checks and need no scientific or data integration changes untouched (action=keep). "
            "Distinguish coverage_gap (function not found for valid task_type) from "
            "capability_gap (task_type itself not in the closed set). "
            "Treat the accepted idea as immutable semantic authority. After executability checks, "
            "verify that the plan operationalizes the idea; when it does not, populate plan-side "
            "semantic_alignment_issues for TASK_PLANNING. Keep execution issues (missing datasets, "
            "unavailable tools, step failures) strictly out of semantic_alignment_issues. "
            "Audit mechanism_chain hop by hop against the plan, using assumptions and "
            "computability_and_falsifiability to check intermediates, confound controls, "
            "falsification covariates, and operational bridges. If a necessary signal cannot "
            "be observed or derived from base_dataset or the bound required_datasets, set "
            "mode=replan_feedback and should_replan=true. Use dataset_actions: in action name "
            "the missing signal and target step when known; in reason explain the scientific "
            "need, existing data gap, and concrete observable or product search terms. Use "
            "step_level_adjustments for necessary preprocessing or analysis input changes. "
            "If the available data suffice for the hypothesis, comparison, mechanism chain, "
            "and falsification, do not require auxiliary external data. A sufficient "
            "base-data-only plan is valid. "
            "When prior_refinement_history is provided, enforce cross-round consistency: "
            "treat earlier directives already carried out by TASK_PLANNING as settled "
            "(action=keep), avoid flip-flopping between alternative designs across rounds, "
            "and keep step_level_adjustments consistent with dataset_actions. "
            "Return valid JSON matching the required schema. "
            "Never rewrite the task plan directly — TASK_PLANNING is the sole plan author."
        )

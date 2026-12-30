"""Physical observations for independent review. Never mutate the execution proof."""
import re

REVIEW_GUIDANCE = """
# Independent dataset suitability review
Decide independently for each hypothesis test, control and falsifier. Use actual
asset IDs, fields, units, extent, dates, cadence and the operations consuming them.
Exact one-to-one matching is unnecessary. Accept containment: a larger region or
longer continuous interval covering the required subset, a richer set of fields,
or finer spatial or temporal data supporting the required coarser analysis.
Check the direction of containment, quality masks, gaps and physical meaning.
For each requested measure, independently compare its definition with the selected
native field, unit, denominator and scale factor. Cite field-level evidence and
any conversion in your finding. Do not borrow another band's unit. A missing
label alone does not establish incompatibility. When the meaning cannot be
established, request field documentation or an independent validation step
before acceptance. Reject a demonstrated physical mismatch.
For example, clip to the study region, aggregate daily values to monthly means
or totals as appropriate, area-weight fine pixels to the target grid, and convert
percent to fraction when definitions agree. Verify matching and downstream use.
If feasible processing is missing or wrong, request a step correction only.
Upsampling cannot create independent finer observations. Partial overlap cannot
satisfy a fixed full window. Never assume omitted controls or measurements exist.
Catalog alternatives are leads only. Verify how the current plan tests the original
claim after any removal. If essential observations are absent or incompatible,
request a dataset action and its integration step. Explain the evidence for your decision.
"""

_EXCLUDE = {
    "dataset_binding_proof", "binding_proof", "binding_status", "bind_status",
    "resolution_status", "bind_status_reason", "binding_strength", "binding_verdict",
    "resolution_source", "identity_check", "blocking_reasons", "verification_gaps",
    "dataset_resolution_report", "dataset_resolution_failures", "resolution_log",
    "resource_check_passed", "guaranteed_datasets", "unbound_class", "failure_status",
    "frozen_constraints_satisfied", "needs_step_plan_replan", "penalty_report",
    "step_plan_generation_audit", "dataset_resolution_failure", "repair_context",
    "unresolvable_dataset_names", "unresolvable_dataset_details", "missing_datasets",
    "primary_data_status", "is_strong_binding", "binding_notes", "binding_score", "binding_confidence", "unresolvable_datasets",
}
_FACTS = ("catalog_window", "catalog_band_sample", "catalog_cadence",
          "requested_window", "catalog_bbox", "catalog_resolution", "pending_measure_review")
_LABEL = re.compile(r"\b(?:resolved_strong|resolved_weak|unresolved_semantic|strongly_bound|strong_binding_accepted|binding_proof_reuse)\b", re.I)


def review_facts(value):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in _EXCLUDE or (key == "status" and isinstance(item, str) and _LABEL.search(item)):
                continue
            if key == "constraint_report" and isinstance(item, dict):
                item = {k: v for k, v in item.items() if k in _FACTS}
            result[key] = review_facts(item)
        proof = value.get("dataset_binding_proof")
        if isinstance(proof, dict) and not result.get("resolved_dataset") and proof.get("resolved_dataset"):
            result["resolved_dataset"] = review_facts(proof["resolved_dataset"])
        return result
    if isinstance(value, (list, tuple)):
        return [review_facts(row) for row in value]
    if isinstance(value, str):
        return _LABEL.sub("", value)
    return value


def catalog_options(audits):
    """Project the latest planning search separately from actual plan inputs."""
    if not audits or not isinstance(audits[-1], dict):
        return []
    options = {}
    for key, audit in audits[-1].items():
        if not key.startswith("dataset_requirement_resolution") or not isinstance(audit, dict):
            continue
        for rid, report in (audit.get("dataset_resolution_report") or {}).items():
            if not isinstance(report, dict):
                continue
            product = report.get("best_candidate")
            if not isinstance(product, dict):
                continue
            asset = product.get("id") or product.get("ee_id")
            if not asset:
                continue
            facts = review_facts(report.get("constraint_report") or {})
            fields = facts.get("catalog_band_sample") or {}
            if not isinstance(fields, dict):
                fields = {}
            options[rid, asset] = {
                "requirement_id": rid, "asset": asset, "title": product.get("title"),
                "description": str(product.get("description") or "")[:600],
                **{k: facts[k] for k in _FACTS if k in facts and k != "catalog_band_sample"},
                "fields": fields if fields.get("asset") in (None, asset) else {},
            }
    return review_facts(list(options.values()))


def operational_feedback(feedback):
    """A resolver label alone cannot force a replan. Preserve actual execution failures."""
    if not feedback:
        return {}
    if (feedback.get("dataset_resolution_failures") and
            not any(feedback.get(key) for key in (
                "terminal_rule", "missing_datasets", "unavailable_tools", "step_failures",
                "affected_steps", "suggested_task_type", "suggested_conversion_task",
            ))):
        return {}
    return feedback

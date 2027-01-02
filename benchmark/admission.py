"""Benchmark 生成产物准入；不执行模型或修复源产物。"""

import json
from pathlib import Path
from typing import Any, Dict

def has_plan_content(value) -> bool:
    """只判断是否生成计划内容，不判定表示格式或计划质量。"""
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return any(has_plan_content(item) for item in value.values())
    if isinstance(value, list):
        return any(has_plan_content(item) for item in value)
    return False


def load_admitted_portfolio(full_output_path: Path) -> tuple[dict, list[tuple[int, dict]]]:
    """Every input follows the same plan contract, independent of its origin."""
    output = json.loads(full_output_path.read_text(encoding="utf-8"))
    if output.get("boundary_reached") is False:
        raise ValueError("Incomplete input")
    admitted = []
    for i, app in enumerate(output["applications"]):
        if not isinstance(app, dict) or not has_plan_content(app.get("task_plan")):
            continue
        if not isinstance(app["task_plan"], list) or not isinstance(app.get("required_datasets", []), list):
            raise ValueError(f"Expected structured plan and requirements at {i}")
        admitted.append((i, {**app, "required_datasets": app.get("required_datasets", []),
                             "idea_id": str(app.get("idea_id") or f"proposal_{i}")}))
    if not admitted or len({a["idea_id"] for _, a in admitted}) != len(admitted):
        raise ValueError("Expected plans with distinct proposal IDs")
    return output, admitted


def project_idea_fields(app: Dict[str, Any]) -> Dict[str, Any]:
    """把 application 投影成与 Paper Idea 同形的 8 字段；不改变源产物。"""
    idea_cand = app.get("idea_candidate") or {}
    if not isinstance(idea_cand, dict):
        idea_cand = {}

    research_question = (
        app.get("research_question")
        or idea_cand.get("research_question")
        or app.get("application_name", "")
    )

    mech = idea_cand.get("theoretical_mechanism") or {}
    if isinstance(mech, str):
        hypothesis = mech
        mechanism = mech
    elif isinstance(mech, dict):
        hypothesis = (
            mech.get("core_hypothesis")
            or mech.get("hypothesis")
            or mech.get("mechanism_chain", "")
        )
        mechanism = (
            mech.get("mechanism_chain")
            or mech.get("causal_path")
            or mech.get("description", "")
        )
    else:
        hypothesis = ""
        mechanism = ""

    anchor = idea_cand.get("knowledge_anchor_and_motivation") or {}
    if isinstance(anchor, dict):
        target = anchor.get("target_variable") or anchor.get("dependent_variable") or ""
        predictors = anchor.get("predictors") or anchor.get("independent_variables") or []
    else:
        target = ""
        predictors = []
    if isinstance(predictors, str):
        predictors = [predictors]

    req_datasets = app.get("required_datasets") or []
    if isinstance(req_datasets, list) and req_datasets:
        data_sources = []
        for rd in req_datasets:
            if isinstance(rd, dict):
                name = rd.get("entity") or rd.get("dataset_name") or rd.get("name") or str(rd)
                data_sources.append(name)
            else:
                data_sources.append(str(rd))
    else:
        grounding = app.get("idea_dataset_grounding") or []
        data_sources = [
            (g.get("dataset_name") or g.get("name") or str(g))
            if isinstance(g, dict) else str(g)
            for g in grounding
        ]

    # 保留完整计划内容；不因字段名或表示形式丢弃 步骤。
    task_plan = app.get("task_plan")
    if isinstance(task_plan, str):
        analytical_approach = task_plan
    elif task_plan:
        analytical_approach = json.dumps(task_plan, ensure_ascii=False)
    else:
        analytical_approach = app.get("approach_description") or app.get("application_description", "")

    value = idea_cand.get("novelty_constraints_and_value") or {}
    if isinstance(value, dict):
        expected_contribution = (
            value.get("expected_contribution")
            or value.get("system_value")
            or value.get("novelty_statement", "")
        )
    elif isinstance(value, str):
        expected_contribution = value
    else:
        expected_contribution = app.get("rationale", "")

    falsification_condition = (
        idea_cand.get("falsification_condition")
        or idea_cand.get("rejection_criteria")
        or ""
    )

    return {
        "research_question": str(research_question),
        "hypothesis": str(hypothesis),
        "mechanism": str(mechanism),
        "key_variables": {
            "target": str(target),
            "predictors": [str(p) for p in predictors] if predictors else [],
        },
        "data_sources": [str(d) for d in data_sources] if data_sources else [],
        "analytical_approach": str(analytical_approach),
        "expected_contribution": str(expected_contribution),
        "falsification_condition": str(falsification_condition),
    }

"""Export the completed local run archives to the global evolution canvas."""
import json
from collections import Counter, defaultdict
from pathlib import Path

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
TYPES = ("state_reconstruction", "behavior_pattern", "relationship_mechanism",
         "anomaly_discrepancy", "impact_assessment")
FIELDS = ("research_question", "core_hypothesis", "theoretical_mechanism")
AXES = {
    "feasibility": ("idea_operational_coherence", "mechanism_soundness", "claim_defensibility"),
    "value": ("novelty_frontier", "discovery_leverage", "combination_essentiality"),
}
STOPS = {"revision_stalled", "fv_plateau", "plateau", "no_fv_gain"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def session_folder(path):
    return path.parent.parent if path.parent.name == path.name.split(".")[0] else path.parent


def export():
    nodes = []
    counts = Counter()
    sessions = defaultdict(list)

    def add(parent, label, kind, details, state=""):
        node = {"id": len(nodes), "parent": parent, "label": label,
                "kind": kind, "state": state, "details": details}
        nodes.append(node)
        return node["id"]

    root = add(None, "DataHypGen", "root", {})
    paths = sorted((REPO / "results").rglob("traj_*.json"))
    for path in paths:
        data = read(path)
        if data.get("state") == "completed":
            sessions[data["id"]].append((path, data))
        else:
            counts["non_completed_files"] += 1

    datasets = {}
    for session_id, copies in sorted(sessions.items()):
        aliases = sorted({session_folder(path) for path, _ in copies},
                         key=lambda p: (len(p.parts), str(p)))
        folder = aliases[0]
        path, data = max(copies, key=lambda item: (item[1].get("update_time", 0), item[0].stat().st_size))
        audit = data["planning_audit"]
        portrait = data.get("dataset_portrait", {})
        context = portrait.get("resolved_profile_context", {})
        name = context.get("dataset_name") or folder.name
        task_key = (folder.parent if folder.name == "generation" else folder).name.lower()
        if task_key not in datasets:
            datasets[task_key] = add(root, task_key.replace("_", " "), "dataset",
                                   {"Dataset": name, "Archive": str(folder.relative_to(REPO)), "Runs": []})
        dataset = datasets[task_key]
        nodes[dataset]["details"]["Runs"].append(session_id)
        profile = add(dataset, "Dataset Profiling", "profile", {
            "Run": session_id, "Source": str(path.relative_to(REPO)),
            "Metadata": context, "Features": portrait.get("dataset_features"),
            "Statistical analysis": portrait.get("analysis"),
            "Profiling": portrait.get("portrait_text")})
        gaps = data.get("domain_knowledge", {}).get("gaps")
        raw = data.get("literature_review_raw")
        literature = add(profile, "Literature & Gap Synthesis", "literature", {
            "Retrieved papers": len(raw) if isinstance(raw, list) else None,
            "Retained papers": len(data.get("literature_review", [])),
            "Research gaps": len(gaps) if isinstance(gaps, list) else None,
            "Gap records": gaps})
        traces = {row["idea_id"]: row for row in audit.get("idea_maturation_traces", [])}
        apps = {row["idea_id"]: row for row in data.get("application_records", [])}
        findings_path = next((alias / "findings.json" for alias in aliases
                              if (alias / "findings.json").is_file()), None)
        # Task-level findings can only be attached when their archive maps to one completed run.
        findings = {}
        if findings_path and sum(any(session_folder(p) == findings_path.parent for p, _ in files)
                                 for files in sessions.values()) == 1:
            findings = {row["idea_id"]: row for row in read(findings_path)}
        selection = {row["idea_type"]: row for row in audit.get("idea_selection_audit", [])}
        generated = {row["idea_type"]: row for row in audit.get("idea_generation_audit", {})
                     .get("idea_generation_audit", [])}
        for kind in TYPES:
            triage = selection.get(kind, {})
            digests = {row["idea_id"]: row for row in triage.get("candidate_digest", [])}
            ids = dict.fromkeys([*generated.get(kind, {}).get("idea_ids", []),
                                 *triage.get("candidate_idea_ids", []), *digests,
                                 *(key for key, row in traces.items() if row.get("idea_type") == kind)])
            for idea_id in ids:
                counts["generated"] += 1
                trace = traces.get(idea_id)
                digest = digests.get(idea_id, {})
                details = {"Paradigm": kind.replace("_", " ").title(), "Candidate": idea_id,
                           "Screening record": digest,
                           "Selection rationale": triage.get("selection_rationale")}
                label = kind.replace("_", " ").title()
                if trace is None:
                    chosen = triage.get("selected_idea_id")
                    filtered = (bool(chosen) and chosen != idea_id) or digest.get("selected") is False
                    add(literature, f"{label} · {idea_id.rsplit('_', 1)[-1]}", "candidate",
                        details, "filtered" if filtered else "unknown")
                    counts["filtered" if filtered else "unknown"] += 1
                    continue
                counts["entered"] += 1
                versions = trace.get("candidate_versions", [])
                rounds = trace.get("rounds", [])
                selected = trace.get("best_selection", {}).get("best_version")
                app = apps.get(idea_id, {})
                resource = (app.get("resource_check") or {}).get("execution_contract") or {}
                passed = resource.get("resource_check_passed")
                if isinstance(passed, bool):
                    counts["resource_recorded"] += 1
                    counts["resource_passed"] += int(passed)
                stop = trace.get("online_stop_reason")
                parent = literature
                previous = {}
                for i, version in enumerate(versions):
                    round_id = version.get("source_round")
                    incoming = next((r for r in rounds if r.get("round") == round_id), {})
                    next_round = versions[i + 1].get("source_round") if i + 1 < len(versions) else None
                    questioning = [r for r in rounds if r["round"] > round_id and
                                   (next_round is None or r["round"] <= next_round)]
                    title = version["version"]
                    if i:
                        sources = [node["id"] for node in nodes
                                   if node["kind"] == "axis" and nodes[node["parent"]]["parent"] == parent]
                        parent = add(parent, "Critique synthesis", "revision", {
                            "Source round": round_id,
                            "Revision package": incoming.get("revision_package"),
                            "Acceptance": incoming.get("acceptance"),
                            "Applied field updates": incoming.get("applied_idea_field_updates")})
                        nodes[parent]["merge_from"] = sources
                    idea = version.get("idea", {})
                    fv = version.get("selection_fv", {})
                    is_selected = title == selected
                    parent = add(parent, f"{label} · {title}" if i == 0 else title, "version", {
                        **(details if i == 0 else {}), "Version": title, "Idea": idea,
                        "FV": fv, "Acceptance": incoming.get("acceptance"),
                        "Questioning": [{k: r[k] for k in ("round", "socratic_dual_tree",
                            "questioning_findings", "revision_package", "accepted", "acceptance",
                            "selection_fv_axes") if k in r} for r in questioning],
                        "Diff": {field: [previous.get(field), idea.get(field)] for field in FIELDS
                                 if previous and previous.get(field) != idea.get(field)},
                        "Selected": is_selected, "ResourceCheck": passed if is_selected else None,
                        "Findings": findings.get(idea_id) if is_selected else None},
                        "selected" if is_selected else "")
                    if is_selected:
                        add(parent, "Selected h*", "selection", {
                            "Version": title, "FV": fv, "ResourceCheck": passed,
                            "ResourceCheck recorded": isinstance(passed, bool),
                            "Selection audit": trace.get("best_selection"),
                            "Findings": findings.get(idea_id)}, "selected")
                    for side, dimensions in AXES.items():
                        recorded = defaultdict(list)
                        for round_data in questioning:
                            for node in (round_data.get("socratic_dual_tree") or {}).get("new_nodes", []):
                                if node.get("dimension") in dimensions:
                                    recorded[node["dimension"]].append(node)
                        branch_id = add(parent, side.title(), "axis-group", {"Version": title})
                        for axis in dimensions:
                            scores = [{"Round": row["round"], "Score": row["selection_fv_axes"][axis]}
                                      for row in questioning if axis in (row.get("selection_fv_axes") or {})]
                            add(branch_id, axis.replace("_", " ").title(), "axis", {
                                "Questioning nodes": recorded[axis], "Archived scores": scores,
                                "Critic record": "Recorded" if recorded[axis] else "No archived question for this version"},
                                "" if recorded[axis] else "unrecorded")
                    terminal = any(r.get("accepted") is False for r in questioning)
                    if next_round is None and (terminal or stop in STOPS):
                        add(parent, "Sleeping", "terminal", {"Stop reason": stop,
                            "Rejected rounds": [r["round"] for r in questioning if r.get("accepted") is False]},
                            "sleeping")
                    previous = idea
                if not versions:
                    add(literature, f"{label} · V₀ unavailable", "candidate", details, "unknown")

    nodes[root]["details"] = {
        "Datasets / tasks": len(datasets), "Completed runs": len(sessions),
        "Generated ideas": counts["generated"], "Entered evolution": counts["entered"],
        "Evolution entry rate": counts["entered"] / counts["generated"] if counts["generated"] else None,
        "Filtered candidates": counts["filtered"], "Unknown screening outcome": counts["unknown"],
        "ResourceCheck passed": counts["resource_passed"], "Recorded ResourceChecks": counts["resource_recorded"],
        "ResourceCheck pass rate": counts["resource_passed"] / counts["resource_recorded"] if counts["resource_recorded"] else None,
        "Trajectory files scanned": len(paths), "Excluded non-completed files": counts["non_completed_files"],
        "Duplicate completed snapshots": len(paths) - counts["non_completed_files"] - len(sessions)}
    payload = json.dumps({"nodes": nodes}, ensure_ascii=False, separators=(",", ":"))
    (SITE / "global_evolution_forest.json").write_text(payload + "\n", encoding="utf-8")
    # The adjacent script serves the exact same data when opened via file://.
    (SITE / "global_evolution_data.js").write_text("window.GLOBAL_EVOLUTION = " + payload + ";\n", encoding="utf-8")
    print(json.dumps(nodes[root]["details"], indent=2))


if __name__ == "__main__":
    export()

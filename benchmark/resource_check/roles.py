"""One pre-scoring decision for the data dependencies of each proposal."""
import hashlib
import re
from pathlib import Path

POLICY = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_EXTENSION = re.compile(r'\b(?:sensitivity (?:test|check|analysis|analyses)|robustness|supplementary|optional|exploratory|secondary analysis|context only|if available|ancillary|illustrative)\b|敏感性分析|稳健性|可选|补充分析',re.I)
_CORE = re.compile(r'\b(?:primary|main input|essential|indispensable|mandatory|main (?:analysis|model|test|contrast|outcome)|core|dependent variable|target|outcome|dependent|independent variable|response|covariate|confounder|control variable|main predictor|response variable|exposure|ground truth|treatment|counterfactual|predictor|control group|key contrast)\b|主要结果|目标变量|核心|必要对照|因变量|自变量',re.I)
_USAGE = re.compile(r'\b(?:use[ds]?|using|derive[ds]?|extract|fit|compute|estimate|predict|regress|model|calculate|train|measure|from)\b|利用|使用|提取|计算|构建',re.I)


def step_text(raw):
    if isinstance(raw, str):
        return raw
    if not isinstance(raw,dict):
        return ''
    return ' '.join(str(raw.get(k) or '') for k in ('step_name','description','step','operation')).strip()


def _refs(step):
    return [i for i in (step.get('inputs') or []) if isinstance(i,dict)] if isinstance(step,dict) else []


def _mentions(text, name):
    if not name:
        return False
    return bool(re.search(r'(?<![a-z0-9_])'+re.escape(name)+r'(?![a-z0-9_])',text,re.I))


def assess_dependencies(app):
    plan = app.get('task_plan') or []
    decisions = []
    extension_steps = set()
    needed_steps = set()
    linked = {}
    for n,step in enumerate(plan):
        text = step_text(step)
        if _EXTENSION.search(text) and not re.search(r'\b(?:primary|main analysis|main model|core test)\b|主分析',text,re.I):
            extension_steps.add(n)
        if isinstance(step,dict):
            linked[str(step.get('id',n+1))] = n
    # An auxiliary branch feeding a primary step belongs to the primary analysis.
    needed_steps.update(set(range(len(plan))) - extension_steps)
    queue = list(needed_steps)
    while queue:
        n = queue.pop()
        for item in _refs(plan[n]):
            if item.get('source_kind') in ('step','step_output','previous_step'):
                parent = linked.get(str(item.get('source_step_id',item.get('source_id'))))
                if parent is not None and parent not in needed_steps:
                    needed_steps.add(parent)
                    queue.append(parent)
    if not needed_steps:
        needed_steps.update(range(len(plan)))
    for idx,req in enumerate(app.get('required_datasets') or [],1):
        if not isinstance(req,dict):
            raise ValueError(f'Invalid dataset requirement {idx}')
        level = req.get('execution_requirement_level')
        if level not in ('required','recommended','optional'):
            raise ValueError(f'Invalid level for requirement {idx}')
        rid = str(req.get('id') or f'required_{idx}').strip()
        names = {str(req.get(k) or '').strip() for k in ('name','canonical_requirement_name','dataset_name')}
        reasons = []
        if level == 'required':
            reasons.append('declared_required')
        for n,step in enumerate(plan):
            if n not in needed_steps:
                continue
            text = step_text(step)
            for inp in _refs(step):
                if str(inp.get('source_id','')).strip()!=rid or inp.get('source_kind','required_dataset')!='required_dataset':
                    continue
                role = str(inp.get('role','')).replace('_',' ')
                if not _EXTENSION.search(role) and (_CORE.search(role) or _CORE.search(text) or _USAGE.search(text) or not role):
                    reasons.append(f'primary_input:step_{n+1}')
            for clause in re.split(r'[.;。\n；]',text):
                if _EXTENSION.search(clause):
                    continue
                linked_name = any(_mentions(clause,x) for x in names)
                linked_id = not rid.isdecimal() and _mentions(clause,rid)
                if (linked_name or linked_id) and (_CORE.search(clause) or _USAGE.search(clause)):
                    reasons.append(f'primary_use:step_{n+1}')
        decisions.append({'requirement_id':rid,'declared_level':level,'mandatory':bool(reasons),
                          'role_evidence':list(dict.fromkeys(reasons))})
    if len({r['requirement_id'] for r in decisions})!=len(decisions):
        raise ValueError('Duplicate dataset requirement ID')
    return decisions, needed_steps

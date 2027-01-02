"""Supply only the declared inputs and method descriptions needed by a recipe."""

import re

from .demands import _NEGATIVE
from .roles import step_text


# Read only the scientific design. Execution history, previous reviews,
# tool hints and later plan steps cannot supply an evaluation criterion.
_DESIGN_FIELDS = {
    'computability_and_falsifiability': (
        'observable_variable', 'mechanism_relevant_contrast', 'falsification_condition'),
    'core_hypothesis': ('directional_statement',),
    'theoretical_mechanism': ('mechanism_chain', 'core_hypothesis'),
}


def _design_records(proposal):
    for key in ('application_context', 'research_question'):
        yield key, proposal.get(key)
    idea = proposal.get('idea_candidate')
    if not isinstance(idea, dict):
        return
    yield 'idea_candidate.research_question', idea.get('research_question')
    for section, fields in _DESIGN_FIELDS.items():
        value = idea.get(section)
        if isinstance(value, dict):
            for field in fields:
                yield f'idea_candidate.{section}.{field}', value.get(field)
        elif section == 'core_hypothesis':
            yield 'idea_candidate.core_hypothesis', value


def _positive(pattern, text):
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 120):match.start()]
        clause = re.split(r'[.!?;\n]', prefix)[-1]
        if not _NEGATIVE.search(clause + match[0]):
            return match
    return None


def _fields(record, keys):
    return ' '.join(record[k] for k in keys if isinstance(record.get(k), str))


def _sources(step):
    if isinstance(step, dict):
        for item in step.get('inputs') or ():
            if isinstance(item, dict) and (item.get('source_kind') == 'step_output'
                                           or item.get('source_step_id') is not None):
                yield str(item.get('source_step_id', item.get('source_id', '')))


_SHARED_TRAINING = re.compile(
    r'\bsame\s+hyperparameters\s+and\s+training\s+split\s+as\s+(?:the\s+)?baselines?\b', re.I)


def _ancestors(earlier, current):
    refs = set(_sources(current))
    if not refs:
        # Sequential plans without a declared input graph.
        return range(len(earlier))
    producers = {}
    for i, step in enumerate(earlier):
        if isinstance(step, dict):
            names = [step.get('id', i + 1)]
            names.extend(x.get('id') if isinstance(x, dict) else x
                         for x in step.get('outputs') or ())
            for name in names:
                if name is None or not str(name).strip():
                    continue
                producers.setdefault(str(name), set()).add(i)
    # Resolve a shared training configuration only when exactly one
    # preceding baseline model artifact is identifiable.
    request = _fields(current, ('description', 'step', 'operation'))
    if _positive(_SHARED_TRAINING, request):
        baseline = [str(out['id']) for step in earlier if isinstance(step, dict)
                    for out in step.get('outputs') or () if isinstance(out, dict)
                    and out.get('data_type') in ('model', 'model_artifact', 'trained_model')
                    and re.search(r'(?:^|[_ -])baseline(?:[_ -]|$)', str(out.get('id', '')), re.I)]
        if len(baseline) == 1:
            refs.add(baseline[0])
    result = set()
    queue = [(r, len(earlier)) for r in refs]
    while queue:
        ref, limit = queue.pop()
        candidates = [j for j in producers.get(ref, ()) if j < limit]
        if len(candidates) != 1 or candidates[0] in result:
            continue
        j = candidates[0]
        result.add(j)
        queue.extend((r, j) for r in _sources(earlier[j]))
    return sorted(result)


def evidence_for(step, earlier, proposal, upstream, protocol):
    """Bind each prerequisite group to a single traceable source."""
    evidence = []
    if upstream:
        texts = [(f'step {i+1}', step_text(earlier[i])) for i in _ancestors(earlier, step)]
        for patterns in upstream:
            for source, text in texts:
                found = [_positive(p, text) for p in patterns]
                if all(found):
                    evidence.append((source, [m[0] for m in found]))
                    break
            else:
                return None
    if protocol:
        records = [(k, proposal.get(k)) for k in ('approach_description', 'application_description', 'rationale')]
        # A conditional branch can specify a calculation. Dataset
        # availability is checked separately by the resource checker.
        for i, dataset in enumerate(proposal.get('required_datasets') or (), 1):
            if not isinstance(dataset, dict):
                continue
            key = f'dataset {i}'
            records.append((key, _fields(dataset, ('name', 'identifier', 'canonical_requirement_name',
                                                   'dataset_name', 'query', 'research_justification'))))
            records.append((key + ' condition', dataset.get('condition')))
            clauses = dataset.get('constraints') or []
            for clause in clauses if isinstance(clauses, list) else [clauses]:
                records.append((key + ' constraint', clause.get('text') if isinstance(clause, dict) else clause))
        records.extend(_design_records(proposal))
        for p in protocol:
            for source, text in records:
                if isinstance(text, str) and (m := _positive(p, text)):
                    evidence.append((source, [m[0]]))
                    break
            else:
                return None
    return [{'source': key, 'matches': [s[:160] for s in hits]} for key, hits in evidence]

"""Compare anonymous result directories, weighting tasks equally on each axis."""
import argparse
import csv
import hashlib
import sys
import json
from math import prod, isfinite
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as driver
from resource_check.roles import POLICY
from benchmark_layout import canonical_task_ids
from depth_evaluation import DEPTH_FINGERPRINT
from semantic_reference_retrieval import REFERENCE_DIRECTION_POLICY, load_retrieval_config

B = Path(__file__).resolve().parents[1]
ALIGNMENT = 'alignment_depth_evaluation.json'
AXES = ('Alignment', 'Depth', 'RC')


def average(values):
    valid = [x for x in values if x is not None]
    return fmean(valid) if valid else None


def task_scores(ad, rc, rounds):
    values = {k: [] for k in AXES}
    if ad:
        if ad.get('status') != 'evaluated':
            raise ValueError('Incomplete assessment, resume evaluation first')
        for idea in ad['ideas']:
            reviews = idea['reviews']
            if [r['round'] for r in reviews] != list(range(1, rounds+1)):
                raise ValueError('Wrong assessment count')
            for key, nums in [('Alignment', [r['alignment'] for r in reviews]),
                              ('Depth', [r['depth']['depth_score'] for r in reviews])]:
                if any(type(x) not in (int, float) or not isfinite(x) or not 1 <= x <= 10
                       for x in nums if x is not None):
                    raise ValueError('Invalid 1-10 judgment')
                if None not in nums:
                    values[key].append(fmean(nums))
    if rc:
        for row in rc['per_application']:
            passed = row['final_rc_passed']
            if type(passed) is not bool:
                raise ValueError('Invalid resource verdict')
            values['RC'].append(int(passed))
    return {k: average(v) for k,v in values.items()} | {k+'_n':len(v) for k,v in values.items()}


def aggregate(rows):
    out = {'Weighting':'equal_tasks'}
    for key in AXES:
        vals = [r[key] for r in rows if r[key] is not None]
        out[key+'_tasks'] = len(vals)
        out[key] = fmean(vals) / (1 if key == 'RC' else 10) if vals else None
    out['Volume'] = prod(out[k] for k in AXES) if all(out[k] is not None for k in AXES) else None
    return out


def summarize(inputs, reference, destination, allow_partial):
    if reference not in inputs:
        raise ValueError('Unknown reference label')
    tasks = canonical_task_ids(B)
    protocol = driver.rc_protocol()
    config = B/'semantic_retrieval_config.json'
    cfg = load_retrieval_config(config)
    expected = {'role_policy_sha256': POLICY, 'graph_sha256': driver.digest(B/'graph/grouped_reference_graph_v2.json'),
                'retrieval_config_sha256': driver.digest(config)}
    table, details = [], []
    for name, root in inputs.items():
        start = len(details)
        for tid in tasks:
            path = root/tid
            parts = []
            for file, hashes in [(ALIGNMENT, expected), (driver.RC_NAME, protocol)]:
                target = path/file
                if not target.is_file():
                    parts.append(None)
                    continue
                data = json.loads(target.read_bytes())
                provenance = data['provenance']
                if (data['task_id'] != tid or any(provenance.get(k) != v for k,v in hashes.items())
                        or provenance['prompt_sha256'] != driver.digest(B/'dataset/task_inputs'/tid/'prompt.json')):
                    raise ValueError(f'Incompatible source or configuration: {target}')
                if file == ALIGNMENT and (data.get('reference_direction_policy') != REFERENCE_DIRECTION_POLICY
                        or data['depth_protocol']['fingerprint'] != DEPTH_FINGERPRINT
                        or data['frozen_retrieval_config'] != cfg.to_dict()):
                    raise ValueError(f'Incompatible review protocol: {target}')
                parts.append(data)
            ad, rc = parts
            if ad and rc and (ad['provenance']['full_output_sha256'] != rc['provenance']['full_output_sha256']
                    or [x['idea_id'] for x in ad['ideas']] != [x['idea_id'] for x in rc['per_application']]):
                raise ValueError(f'Different proposal sets: {path}')
            if not (ad and rc) and not allow_partial:
                raise ValueError(f'Missing result for {name}/{tid}. Use --allow-partial for diagnostics.')
            details.append({'System':name, 'Task':tid, **task_scores(ad, rc, cfg.assessment_rounds)})
        table.append({'System':name, **aggregate(details[start:])})
    base = next(row['Volume'] for row in table if row['System']==reference)
    for row in table:
        row['Relative'] = row['Volume']/base if base and row['Volume'] is not None else None
    destination.mkdir(parents=True,exist_ok=True)
    prefix = 'preview_' if allow_partial else ''
    for filename, rows in [('main_table',table),('task_metrics',details)]:
        with (destination/(prefix+filename+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(table, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result', action='append', required=True, metavar='LABEL=DIR')
    p.add_argument('--reference', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--allow-partial', action='store_true')
    args = p.parse_args()
    inputs = {}
    for raw in args.result:
        label, sep, path = raw.partition('=')
        if not label or label in inputs or not sep or not path or not Path(path).is_dir():
            p.error('Supply unique labels and existing directories')
        inputs[label] = Path(path)
    summarize(inputs, args.reference, args.output, args.allow_partial)

"""Offline integrity checks. Optional --systems runs actual alignment entry points in dry-run mode."""
import argparse
import tempfile
import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_layout import canonical_task_ids
import semantic_reference_retrieval as sr

B = Path(__file__).resolve().parents[1]
FIELDS = ('research_question', 'hypothesis_mechanism', 'variables_usage', 'method_paradigm')


def read(path):
    return json.loads((B / path).read_bytes())


def check_input(task, prompt, count):
    """All readers must see the same ordered observations and paths."""
    members = prompt.get('datasets') or [prompt]
    if len(members) != count:
        raise ValueError(f'{task}: expected {count} input members')
    descriptions = [m['data_description'] for m in members]
    paths = [m.get('data_path') or d.get('data_path') for m, d in zip(members, descriptions)]
    for n, (description, path) in enumerate(zip(descriptions, paths), start=1):
        fields = ('dataset_name', 'variables', 'observation', 'spatial_coverage')
        unit = description.get('unit_of_measurement') or {}
        if (not all(description.get(field) for field in fields)
                or not unit.get('primary_measurement') or not unit.get('unit')):
            raise ValueError(f'{task} member {n}: missing observation or measurement')
        if path != description.get('data_path'):
            raise ValueError(f'{task} member {n}: inconsistent product path')
        if not path and not (description.get('source_family') and description.get('catalog_url')):
            raise ValueError(f'{task} member {n}: no product or catalog reference')
    for key, expected in [('data_descriptions', descriptions), ('data_paths', paths),
                          ('anchor_components', paths)]:
        if key in prompt and prompt[key] != expected:
            raise ValueError(f'{task}: inconsistent {key}')
    if 'anchor_asset' in prompt and prompt['anchor_asset'].get('components') != members:
        raise ValueError(f'{task}: inconsistent anchor components')


def verify():
    tasks = canonical_task_ids(B)
    graph = read('graph/graph.json')
    index = read('graph/grouped_reference_graph_v2.json')
    sr.validate_graph_freshness(index, B)
    sr.load_retrieval_config(B / 'semantic_retrieval_config.json')
    if set(tasks) != set(graph['tasks']) or len(tasks) != len(set(tasks)):
        raise ValueError('Manifest and graph task IDs differ or repeat')
    papers = read('dataset/seed_papers.json')['papers']
    seeds = {row['task_id']: row for row in papers}
    manifest = {row['new_task_id']: row for row in read('dataset/task_groups.json')['tasks']}
    if set(seeds) != set(tasks) or len(seeds) != len(papers):
        raise ValueError('Each task must have one seed record')
    products = {row['product_id'] for row in index['products']}
    reverse = {k: set(v) for k, v in index['product_to_instances'].items()}
    if set(reverse) != products or len(products) != len(index['products']):
        raise ValueError('Product index mismatch')
    for row in index['research_instances']:
        for product in row['product_ids']:
            reverse[product].remove(row['instance_id'])
    if any(reverse.values()):
        raise ValueError('Unmatched product-to-instance link')
    seen = set()
    task_papers = set()
    for task in tasks:
        prompt = read(f'dataset/task_inputs/{task}/prompt.json')
        check_input(task, prompt, manifest[task]['required_dataset_count'])
        names = index.get('anchor_product_names', {}).get(task, {})
        members = (prompt.get('anchor_asset') or {}).get('components') or prompt.get('datasets') or [prompt]
        paths = [m.get('data_description', m).get('data_path') or m.get('data_path') for m in members]
        if not all(key in paths for key in names):
            raise ValueError(f'{task}: anchor mismatch')
        sub, seed = sr.scope_graph_for_task(index, task)
        record = graph['tasks'][task]
        if not seed or seed != record['seed_doi'] or not sub['research_instances']:
            raise ValueError(f'{task}: invalid seed or empty pool')
        if (seeds[task]['doi'] != seed or manifest[task]['doi'] != seed
                or seeds[task]['year'] != record['seed_year']):
            raise ValueError(f'{task}: seed metadata does not match graph')
        refs = set(record['references'])
        for row in sub['research_instances']:
            paper = row['paper_id']
            key = (task, row['research_instance_id'])
            source = graph['research_instances'][key[1]]
            year = row['paper']['year']
            seed_year = record['seed_year']
            relation = 'earlier' if year < seed_year else 'later' if year > seed_year else 'same_year'
            if row['seed_year'] != seed_year or row['year_relative_to_seed'] != relation:
                raise ValueError(f'{key}: inconsistent publication year')
            if (paper not in refs or paper == seed or key in seen
                    or source['paper_id'] != paper or paper not in graph['papers']
                    or not all(row[k] and row[k] == source[k] for k in FIELDS)):
                raise ValueError(f'{task}: invalid pair {paper}')
            seen.add(key)
            task_papers.add((task, paper))
    if len(seen) != len(index['research_instances']):
        raise ValueError('Unrouted rows in scoring index')
    print(f"tasks={len(tasks)} papers={len(graph['papers'])} task_papers={len(task_papers)} task_instances={len(seen)}")
    return tasks


def dry_run(root):
    with tempfile.TemporaryDirectory() as output:
        run = subprocess.run([sys.executable, '-B', B/'scripts/evaluate.py',
            '--input', root.resolve(), '--output', output, '--dry-run'], cwd=B.parent,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if run.returncode:
            raise RuntimeError(f'{root}: {run.stdout[-1600:]}')
        print(root.name, *[line for line in run.stdout.splitlines()
                          if 'RC dry-run' in line or 'Semantic Alignment completed' in line])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--systems', nargs='*', type=Path, metavar='INPUT_DIR')
    args = parser.parse_args()
    tasks = verify()
    if args.systems == []:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'single_dataset/task_002/full_output.json'
            path.parent.mkdir(parents=True)
            path.write_bytes((B/'examples/submission/single_dataset/task_002/full_output.json').read_bytes())
            dry_run(Path(tmp))
    elif args.systems:
        with concurrent.futures.ThreadPoolExecutor(3) as executor:
            list(executor.map(dry_run, args.systems))

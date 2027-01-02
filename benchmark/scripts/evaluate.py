"""Evaluate one anonymous directory with Alignment, Depth and Resource Feasibility."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import yaml
from dotenv import load_dotenv

B = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(B))
sys.path.insert(0, str(B / "scripts"))
from admission import load_admitted_portfolio
from benchmark_layout import canonical_task_ids
from resource_check import checker
from resource_check.operations import counts_as_operation

RC_CONFIG = B / 'configs/resource_check.yaml'
RC_NAME = 'resource_check_evaluation.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rc_protocol():
    folder = B / 'resource_check'
    state = hashlib.sha256()
    for path in sorted(folder.rglob('*')):
        if path.is_file() and path.suffix in {'.py', '.db', '.json', '.md'}:
            state.update(path.relative_to(folder).as_posix().encode() + b'\0')
            state.update(bytes.fromhex(digest(path)))
    return {'config_sha256': digest(RC_CONFIG), 'checker_sha256': state.hexdigest()}


def input_diagnostics(task, applications, engine):
    for _, proposal in applications:
        for step in engine.check_tools(proposal['task_plan'], proposal=proposal):
            if counts_as_operation(step) and not step['reachability_passed']:
                yield f"{task} / {proposal['idea_id']} / step {step['step_id']}: {step['operation_status']}"


async def run_rc(engine, apps, prompt):
    checked, audit = await engine.evaluate(apps, prompt)
    rows = []
    if len(checked) != len(apps):
        raise ValueError('Resource checker returned an incomplete result')
    for original, app in zip(apps, checked):
        contract = app['resource_check']['execution_contract']
        passed = contract['resource_check_passed']
        if not isinstance(passed, bool) or original['idea_id'] != app['idea_id']:
            raise ValueError('Unexpected resource verdict or proposal ID')
        rows.append({'idea_id': app['idea_id'], 'final_rc_passed': passed, 'evidence': contract})
    total = len(rows)
    count = sum(r['final_rc_passed'] for r in rows)
    return {'per_application': rows, 'audit': audit,
            'metrics': {'core': {'final_pass_count': count, 'total_applications': total,
                                 'final_pass_rate': count / total}}}


async def evaluate(args):
    if args.input.resolve() == args.output.resolve():
        raise ValueError('Use separate input and output directories')
    load_dotenv(B / ".env", override=False)
    tasks = [t for t in canonical_task_ids(B) if (args.input / t / 'full_output.json').is_file()
             and (args.task_id is None or t == args.task_id)]
    if not tasks:
        raise ValueError('No matching input tasks')
    if args.axes != 'alignment_depth':
        protocol = rc_protocol()
        engine = checker.ExperimentResourceChecker(yaml.safe_load(RC_CONFIG.read_text()))
        count = 0
        for tid in tasks:
            source = args.input / tid / 'full_output.json'
            prompt = B / 'dataset/task_inputs' / tid / 'prompt.json'
            output = args.output / tid / RC_NAME
            prov = {**protocol, 'full_output_sha256': digest(source), 'prompt_sha256': digest(prompt)}
            _, admitted = load_admitted_portfolio(source)
            if args.dry_run:
                for warning in input_diagnostics(tid, admitted, engine):
                    print(warning, file=sys.stderr)
                count += len(admitted)
                continue
            if output.exists() and not args.force:
                old = json.loads(output.read_bytes())
                if old.get('provenance') == prov and old.get('task_id') == tid:
                    continue
            result = await run_rc(engine, [a for _, a in admitted], json.loads(prompt.read_bytes()))
            output.parent.mkdir(parents=True, exist_ok=True)
            tmp = output.with_suffix('.writing')
            tmp.write_text(json.dumps(dict(result, task_id=tid, provenance=prov), ensure_ascii=False))
            tmp.replace(output)
            count += len(admitted)
        print('RC dry-run' if args.dry_run else 'RC checked', count)
    if args.axes != 'resource_check':
        command = [sys.executable, '-B', str(B/'scripts/assess_research.py'),
                   '--input', str(args.input), '--output', str(args.output)]
        for key in ('embedding_api_key_env', 'embedding_base_url_env'):
            if getattr(args, key, None):
                command.extend(['--' + key.replace('_', '-'), getattr(args, key)])
        if args.task_id:
            command += ['--task-id', args.task_id]
        if args.force:
            command.append('--force')
        if args.dry_run:
            command.append('--dry-run')
        subprocess.run(command, check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--task-id')
    p.add_argument('--embedding-api-key-env')
    p.add_argument('--embedding-base-url-env')
    p.add_argument('--axes', choices=['all', 'resource_check', 'alignment_depth'], default='all')
    p.add_argument('--force', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    asyncio.run(evaluate(p.parse_args()))

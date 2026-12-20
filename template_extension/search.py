"""Independent MCTS batch runner using USPTO + prepared custom reaction templates."""
import argparse
import csv
import json
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .prepare_templates import sha


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python run.py --task retrosynthesis --method custom", description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--custom-templates', type=Path, default=os.getenv('HEC_CUSTOM_TEMPLATES') or None)
    parser.add_argument('--mcts-dir', type=Path, default=Path(os.getenv("HEC_SYNAI_MODEL_ROOT", Path(__file__).resolve().parents[1] / "models/synai_module/models")) / "mcts")
    parser.add_argument('--stock', type=Path, help='Defaults to MCTS_DIR/stock_full.hdf5')
    parser.add_argument('--custom-weight', type=float, default=0.2)
    parser.add_argument('--custom-cutoff', type=int, default=25)
    parser.add_argument('--max-applications', type=int, default=100)
    parser.add_argument('--max-transforms', type=int, default=6)
    parser.add_argument('--iterations', type=int, default=300)
    parser.add_argument('--time-limit', type=int, default=180)
    parser.add_argument('--max-routes', type=int, default=40)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--validate-only', action='store_true', help='Load/check configuration and models without search')
    args = parser.parse_args(argv)
    if args.custom_templates is None:
        parser.error('Supply --custom-templates or set HEC_CUSTOM_TEMPLATES')
    if not 0 <= args.custom_weight <= 1:
        parser.error('--custom-weight must be in [0,1]')
    for name in ('custom_cutoff','max_applications','max_transforms','iterations','time_limit','max_routes','limit'):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f'{name} must be positive')
    if args.max_applications < args.custom_cutoff:
        parser.error('--max-applications must be >= --custom-cutoff')
    return args


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not {'compound_id','smiles'}.issubset(fields):
            raise ValueError('CSV requires unique columns compound_id and smiles')
        rows, seen = [], set()
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError('Malformed CSV')
            row['compound_id'] = row['compound_id'].strip()
            row['smiles'] = row['smiles'].strip()
            if not row['compound_id'] or row['compound_id'] in seen:
                raise ValueError('Missing/duplicate compound_id')
            seen.add(row['compound_id'])
            rows.append(row)
    if not rows:
        raise ValueError('Empty input')
    return rows


def configuration(args):
    root = args.mcts_dir.resolve()
    stock = (args.stock or root / 'stock_full.hdf5').resolve()
    paths = {'model': root / 'uspto_model.onnx', 'template': root / 'uspto_unique_templates.csv.gz',
             'filter': root / 'uspto_filter_model.onnx', 'stock': stock,
             'custom_templates': args.custom_templates.resolve()}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    config = {
        'search': {'max_transforms': args.max_transforms, 'iteration_limit': args.iterations,
                   'time_limit': args.time_limit, 'return_first': False},
        'expansion': {'mixed': {'type': 'template_extension.custom_policy.MixedTemplateStrategy',
                                'model': str(paths['model']), 'template': str(paths['template']),
                                'custom_templates': str(paths['custom_templates']),
                                'custom_weight': args.custom_weight, 'custom_cutoff': args.custom_cutoff,
                                'max_applications': args.max_applications}},
        'filter': {'uspto': str(paths['filter'])},
        'stock': {'full': str(stock)},
        'post_processing': {'min_routes': 1, 'max_routes': args.max_routes, 'all_routes': False},
    }
    return config, paths


def convert_route(raw):
    """Flatten a single AiZynth route, retaining reaction provenance separately."""
    steps, leaves = [], []
    def visit(node):
        if node.get('type') != 'mol' or not node.get('smiles'):
            raise ValueError('Unexpected AiZynth route node')
        clean = {'smiles': node['smiles']}
        children = node.get('children') or []
        if not children:
            leaves.append((node['smiles'], bool(node.get('in_stock', False))))
            return clean
        if len(children) != 1 or children[0].get('type') != 'reaction':
            raise ValueError('Expected one reaction per molecule in a selected route')
        reaction = children[0]
        precursors = reaction.get('children') or []
        if not precursors:
            raise ValueError('Reaction has no precursors')
        steps.append({'product': node['smiles'], 'reactants': [child['smiles'] for child in precursors],
                      'metadata': reaction.get('metadata', {})})
        clean['children'] = [visit(child) for child in precursors]
        return clean
    tree = visit(raw)
    if not steps:
        return None
    hits = sum(hit for _, hit in leaves)
    return {'route': tree, 'leaf_count': len(leaves), 'stock_hit_count': hits,
            'stock_hit_rate': hits / len(leaves), 'missing_leaf_count': len(leaves) - hits,
            'missing_leaves': sorted({s for s, hit in leaves if not hit}),
            'reaction_step_count': len(steps), 'steps': steps,
            'uses_custom_template': any(s['metadata'].get('policy_name') == 'custom' for s in steps)}


def run(args):
    import numpy as np
    import yaml
    from importlib.metadata import version
    from rdkit import Chem, rdBase
    from aizynthfinder.aizynthfinder import AiZynthFinder
    from aizynthfinder.analysis.utils import RouteSelectionArguments
    rows = read_rows(args.input)
    config, paths = configuration(args)
    out = args.output_dir.resolve()
    if not args.validate_only and not args.resume and out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Use a new/empty output directory or --resume')
    signature = {'schema_version': 1, 'config': config, 'seed': args.seed,
                 'input_sha256': sha(args.input), 'assets': {k: sha(p) for k,p in paths.items()},
                 'code': {name: sha(Path(__file__).with_name(name)) for name in
                          ('search.py','custom_policy.py','prepare_templates.py')},
                 'versions': {'aizynthfinder': version('aizynthfinder'), 'rdkit': rdBase.rdkitVersion,
                              'numpy': np.__version__}}
    completed = []
    if args.resume:
        manifest = json.loads((out / 'run_config.json').read_text(encoding='utf-8'))
        if manifest['signature'] != signature:
            raise ValueError('Changed inputs/config/software; use a new directory')
        expected = {row['compound_id']: row for row in rows}
        seen = set()
        with (out / 'results.jsonl').open(encoding='utf-8') as stream:
            for number, line in enumerate(stream, 1):
                try:
                    record = json.loads(line)
                    cid = record['input']['compound_id']
                    if cid in seen or record['input'] != expected.get(cid):
                        raise ValueError('Duplicate/mismatched saved input')
                    seen.add(cid)
                    completed.append(record)
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f'Invalid results.jsonl line {number}') from exc
    print('Loading independent mixed-template policy and stock...', flush=True)
    finder = AiZynthFinder(configdict=config)
    finder.expansion_policy.select('mixed')
    finder.filter_policy.select('uspto')
    finder.stock.select('full')
    if args.validate_only:
        print('Model, stock and policy configuration loaded successfully. No search performed.')
        return 0
    if not args.resume:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'run_config.json').write_text(json.dumps({'signature': signature,
            'created_at': datetime.now(timezone.utc).isoformat()}, indent=2), encoding='utf-8')
        (out / 'effective_config.yml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    done = {record['input']['compound_id'] for record in completed}
    selected = rows[:args.limit] if args.limit else rows
    pending = [row for row in selected if row['compound_id'] not in done]
    fields = ['compound_id','status','strict_routes','partial_routes','routes_using_custom','elapsed_seconds','error']
    def summary(record):
        details = record.get('result', {}).get('route_details', [])
        return {'compound_id': record['input']['compound_id'], 'status': record['status'],
                'strict_routes': sum(r['missing_leaf_count'] == 0 for r in details),
                'partial_routes': sum(r['missing_leaf_count'] > 0 for r in details),
                'routes_using_custom': sum(r['uses_custom_template'] for r in details),
                'elapsed_seconds': record['elapsed_seconds'], 'error': record.get('error','')}
    with (out / 'results.jsonl').open('a' if args.resume else 'x', encoding='utf-8') as stream, \
            (out / 'summary.csv').open('w', encoding='utf-8', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary(record) for record in completed)
        for index, row in enumerate(pending, 1):
            print(f'[{index}/{len(pending)}] {row["compound_id"]} starting', flush=True)
            started = time.perf_counter()
            record = {'input': row}
            fatal = False
            try:
                mol = Chem.MolFromSmiles(row['smiles']) if row['smiles'] else None
                if mol is None:
                    record['status'] = 'invalid_smiles'
                else:
                    random.seed(args.seed)
                    np.random.seed(args.seed)
                    record['canonical_smiles'] = Chem.MolToSmiles(mol, isomericSmiles=True)
                    finder.target_smiles = record['canonical_smiles']
                    finder.tree_search(show_progress=True)
                    finder.build_routes(selection=RouteSelectionArguments(nmin=1, nmax=args.max_routes, return_all=False))
                    details = [entry for raw in finder.routes.dicts if (entry := convert_route(raw)) is not None]
                    strict = [json.dumps(r['route']) for r in details if r['missing_leaf_count'] == 0]
                    partial = [r for r in details if r['missing_leaf_count'] > 0]
                    policy = finder.expansion_policy['mixed']
                    record['result'] = {'routes': strict, 'partial_candidates': partial, 'route_details': details,
                                        'search_stats': finder.search_stats,
                                        'custom_stats': dict(policy.custom.stats) if policy.custom else {},
                                        'custom_error_examples': policy.custom.error_examples if policy.custom else []}
                    record['status'] = 'strict_stock_routes' if strict else 'partial_stock_routes' if partial else 'no_route'
            except Exception as exc:
                record['status'] = 'error'
                record['error'] = f'{type(exc).__name__}: {exc}'
                record['traceback'] = traceback.format_exc()
                print(record['traceback'], file=sys.stderr, flush=True)
                fatal = any(s in str(exc).lower() for s in ('device-side assert','illegal memory access'))
            record['elapsed_seconds'] = round(time.perf_counter() - started, 3)
            stream.write(json.dumps(record, ensure_ascii=False, default=lambda v: v.item()) + '\n')
            stream.flush()
            writer.writerow(summary(record))
            csvfile.flush()
            print(f'  {record["status"]}, {record["elapsed_seconds"]} s', flush=True)
            if fatal:
                return 2
    return 0


def main(argv=None):
    return run(parse_args(argv))

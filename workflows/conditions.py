"""Condition prediction for single reactions or planned routes."""
import argparse
import ast
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python run.py --task conditions", description='Predict conditions for single-step reactions.')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--reaction', help='Reactants>>product; quote this argument')
    source.add_argument('--input', type=Path, help='UTF-8 CSV: reaction_id,reaction')
    p.add_argument('--project-root', type=Path, default=ROOT / 'models/synai_module')
    p.add_argument('--model-dir', type=Path, help='Default under model root: condition')
    p.add_argument('--condition-db', type=Path, help='Default under model root: rxn_retrieval/uspto_rxn_insight.gzip')
    p.add_argument('--name-cache', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--no-similar-fallback', action='store_true')
    return p.parse_args(argv)


def read_rows(args):
    if args.reaction:
        rows = [{'reaction_id': 'RXN001', 'reaction': args.reaction}]
    else:
        with args.input.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not {'reaction_id', 'reaction'}.issubset(reader.fieldnames or []):
                raise ValueError('CSV requires reaction_id,reaction columns')
            rows = list(reader)
    seen = set()
    for row in rows:
        for key in ('reaction_id', 'reaction'):
            row[key] = (row.get(key) or '').strip()
        if not row['reaction_id'] or row['reaction_id'] in seen:
            raise ValueError('Missing or duplicate reaction_id')
        seen.add(row['reaction_id'])
    if not rows:
        raise ValueError('Empty input')
    return rows


def main(argv=None):
    args = parse_args(argv)
    rows = read_rows(args)
    root = args.project_root.resolve()
    assets = Path(os.getenv('HEC_SYNAI_MODEL_ROOT', root / 'models'))
    model_dir = (args.model_dir or assets / 'condition').resolve()
    name_cache = args.name_cache or model_dir / 'name2smiles_cache_20260113.json'
    condition_db = args.condition_db or assets / 'rxn_retrieval/uspto_rxn_insight.gzip'
    required = [root / 'synai_core/chemistry/tools/condition_pred.py', name_cache,
                model_dir / 'labels', model_dir / 'library']
    required += [model_dir / ('MPNN_' + name) for name in
                 ('cat', 'solv0', 'solv1', 'reag0', 'reag1', 'reag2')]
    if not args.no_similar_fallback:
        required.append(condition_db)
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    out = args.output_dir.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Use a new or empty output directory')
    os.environ['SYNAI_CONDITION_MODEL_ROOT'] = str(model_dir)
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / 'synai_core/chemistry'))
    import pandas as pd
    from tools import condition_pred as cp

    records = [dict(row, status='pending') for row in rows]
    valid = []
    for i, row in enumerate(rows):
        reaction = row['reaction']
        if reaction.count('>>') != 1 or not cp.can_parse(reaction):
            records[i].update(status='invalid_reaction', error='Expected valid reactants>>product')
        else:
            valid.append(i)
    out.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    (out / 'run_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    cache = cp.load_name_cache(name_cache)
    conditions = {}
    if valid:
        frame = pd.DataFrame({'reaction': [rows[i]['reaction'] for i in valid]})
        raw_path = out / 'input_valid.csv'
        frame.to_csv(raw_path, index=False)
        print(f'Mapping and extracting templates for {len(valid)} reactions', flush=True)
        mapped = cp.ReactionMappingJob(cp.MappingConfig(
            input_csv=raw_path, output_csv=out / 'mapped.csv')).run()
        templates = cp.process_mapped_data(mapped, out / 'templates.csv')
        ids = [int(value) for value in templates['id']]
        if len(ids) != len(set(ids)) or any(i < 1 or i > len(valid) for i in ids):
            raise ValueError('Template extraction returned inconsistent reaction IDs')
        kept = [valid[i - 1] for i in ids]
        for i in valid:
            records[i]['status'] = 'template_failed'
        if kept:
            # The predictor numbers output rows from 1 after template filtering.
            # Decode against exactly that subset, then restore original IDs.
            aligned_path = out / 'input_aligned.csv'
            pd.DataFrame({'reaction': [rows[i]['reaction'] for i in kept]}).to_csv(aligned_path, index=False)
            prediction_path = out / 'condition_predictions.json'
            print(f'Predicting conditions for {len(kept)} template-valid reactions', flush=True)
            cp.generate_condition_predictions(aligned_path, out / 'templates.csv',
                                              out / 'mpnn_preds.csv', prediction_path)
            decoded = cp.process_condition_predictions(aligned_path, prediction_path, cache)
            if len(decoded) != len(kept):
                raise ValueError('Condition prediction row count mismatch')
            conditions.update(zip(kept, decoded))
        db = None if args.no_similar_fallback else pd.read_parquet(condition_db)
        for i in valid:
            condition = conditions.get(i, {})
            fields = ('catalyst', 'solvent', 'reagent')
            sources = {key: 'mpnn' if not cp.is_missing(condition.get(key)) else 'missing'
                       for key in fields}
            if db is not None and any(value == 'missing' for value in sources.values()):
                try:
                    fallback = cp.retrieve_sim_condition(
                        pd.DataFrame({'reaction': [rows[i]['reaction']]}), db, cache)[0]
                    for key in fields:
                        if sources[key] == 'missing' and not cp.is_missing(fallback.get(key)):
                            condition[key] = fallback[key]
                            sources[key] = 'similar_reaction'
                except Exception as exc:
                    records[i]['fallback_error'] = str(exc)
            has_condition = any(value != 'missing' for value in sources.values())
            records[i].update(
                status='conditions_found' if has_condition else 'no_conditions',
                template_status='ok' if i in conditions else 'failed',
                conditions={key: condition.get(key) if sources[key] != 'missing' else None for key in fields},
                field_sources=sources, model_score=condition.get('_condition_score'))
    with (out / 'results.jsonl').open('w', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    with (out / 'summary.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['reaction_id', 'reaction', 'status', 'catalyst', 'solvent', 'reagent'])
        writer.writeheader()
        for record in records:
            writer.writerow({**{key: record[key] for key in ('reaction_id', 'reaction', 'status')},
                             **record.get('conditions', {})})
    print(f'Saved {len(records)} records to {out}', flush=True)


def read_input(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'compound_id', 'smiles'}.issubset(reader.fieldnames or []):
            raise ValueError('Input requires compound_id,smiles')
        rows = list(reader)
    seen = set()
    for row in rows:
        if None in row or any(v is None for v in row.values()):
            raise ValueError('Malformed CSV row')
        for key in ('compound_id', 'smiles'):
            row[key] = row[key].strip()
        if not row['compound_id'] or row['compound_id'] in seen or not row['smiles']:
            raise ValueError('Empty input value or duplicate compound_id')
        seen.add(row['compound_id'])
    if not rows:
        raise ValueError('Empty input')
    return rows


def normalize(raw, canonical):
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = ast.literal_eval(raw)

    def visit(node, ancestors, depth):
        if not isinstance(node, dict) or node.get('type') == 'reaction' or depth > 100:
            raise ValueError('Expected molecule-only route tree')
        smi = canonical(node.get('smiles'))
        if not smi or smi in ancestors:
            raise ValueError('Invalid molecule or cyclic route')
        children = node.get('children') or []
        if not isinstance(children, list):
            raise ValueError('Invalid children')
        result = {'smiles': smi}
        if children:
            result['children'] = sorted(
                [visit(c, ancestors | {smi}, depth + 1) for c in children],
                key=lambda n: json.dumps(n, sort_keys=True))
        return result

    result = visit(raw, set(), 0)
    if not result.get('children'):
        raise ValueError('Zero-step tree')
    return result


def candidates(record):
    source = record.get('result') or {}
    groups = {key: source.get(key, []) for key in
              ('routes', 'partial_candidates', 'incomplete_candidates')}
    for group, items in groups.items():
        if not isinstance(items, list):
            raise ValueError('Invalid candidate list')
        for index, item in enumerate(items, 1):
            raw = item['route'] if isinstance(item, dict) and 'route' in item else item
            yield raw, {'group': group, 'index': index}


def collect_reactions(tree, reactions):
    children = tree.get('children', [])
    if not children:
        return
    # Sort individual reactant components; preserve stereochemical SMILES.
    reactants = sorted(s for child in children for s in child['smiles'].split('.'))
    reaction = '.'.join(reactants) + '>>' + tree['smiles']
    key = 'RXN_' + hashlib.sha256(reaction.encode()).hexdigest()
    reactions[key] = reaction
    tree['reaction_id'] = key
    for child in children:
        collect_reactions(child, reactions)


def annotate(tree, predictions):
    if 'reaction_id' in tree:
        tree['condition_prediction'] = copy.deepcopy(predictions.get(tree['reaction_id'], {
            'status': 'missing_prediction', 'conditions': {}}))
    for child in tree.get('children', []):
        annotate(child, predictions)


def save_jsonl(path, records):
    with path.open('w', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')


def plan_first(argv=None):
    p = argparse.ArgumentParser(prog="python run.py --task conditions --plan-first", description='Plan MCTS routes and recommend conditions for each unique reaction.')
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--project-root', type=Path, default=ROOT / 'models/synai_module')
    p.add_argument('--mcts-config', type=Path)
    p.add_argument('--stock', default='full')
    p.add_argument('--top-k', type=int, default=6, help='First K unique valid routes in source order')
    p.add_argument('--limit', type=int)
    p.add_argument('--condition-batch-size', type=int, default=32)
    p.add_argument('--condition-model-dir', type=Path)
    p.add_argument('--condition-db', type=Path)
    p.add_argument('--name-cache', type=Path)
    p.add_argument('--no-similar-fallback', action='store_true')
    args = p.parse_args(argv)
    if args.top_k < 1 or args.condition_batch_size < 1 or (args.limit is not None and args.limit < 1):
        p.error('Counts must be positive')
    all_rows = read_input(args.input)
    rows = all_rows[:args.limit] if args.limit else all_rows
    out = args.output_dir.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error('Use a new or empty output directory')
    sys.path.insert(0, str(args.project_root.resolve()))
    from rdkit import Chem

    def canonical(smi):
        if not isinstance(smi, str) or not smi:
            return None
        mol = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else None

    out.mkdir(parents=True, exist_ok=True)
    selected_input = out / 'compounds_selected.csv'
    with selected_input.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config['input_sha256'] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    (out / 'run_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    command = [sys.executable, '-u', str(ROOT / 'run.py'), '--task', 'retrosynthesis', '--method', 'mcts',
               '--input', str(selected_input), '--output-dir', str(out / 'retrosynthesis'),
               '--project-root', str(args.project_root), '--stock', args.stock,
               '--mcts-config', str(args.mcts_config or Path(os.getenv('HEC_SYNAI_MODEL_ROOT', args.project_root / 'models')) / 'mcts/autogen.yml')]
    print('Stage 1: original MCTS route search', flush=True)
    subprocess.run(command, check=True)
    source_path = out / 'retrosynthesis/results.jsonl'
    source = {}
    allowed = {row['compound_id']: row for row in all_rows}
    with source_path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            original = record['input']
            key = original['compound_id']
            if key in source or key not in allowed:
                raise ValueError('Duplicate or unexpected compound ID: ' + key)
            expected, found = canonical(allowed[key]['smiles']), canonical(original['smiles'])
            if expected != found or (expected is None and allowed[key]['smiles'] != original['smiles']):
                raise ValueError('Source/input molecule mismatch: ' + key)
            source[key] = record
    outputs, reactions = [], {}
    for row in rows:
        record = source.get(row['compound_id'])
        entry = {'input': row, 'source_record': record, 'routes': [], 'rejected_routes': []}
        seen = set()
        if record:
            for raw, origin in candidates(record):
                try:
                    tree = normalize(raw, canonical)
                    if tree['smiles'] != canonical(row['smiles']):
                        raise ValueError('Route target mismatch')
                    sig = json.dumps(tree, sort_keys=True)
                    if sig in seen:
                        continue
                    seen.add(sig)
                    collect_reactions(tree, reactions)
                    entry['routes'].append({'route_id': len(entry['routes']) + 1, 'origin': origin, 'route': tree})
                    if len(entry['routes']) >= args.top_k:
                        break
                except (ValueError, TypeError, KeyError, SyntaxError, RecursionError) as exc:
                    entry['rejected_routes'].append({**origin, 'error': str(exc)})
        entry['route_status'] = 'routes_found' if entry['routes'] else ('no_usable_route' if record else 'missing_record')
        outputs.append(entry)
    save_jsonl(out / 'routes_before_conditions.jsonl', outputs)
    reaction_rows = [{'reaction_id': key, 'reaction': rxn} for key, rxn in reactions.items()]
    with (out / 'reactions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['reaction_id', 'reaction'])
        writer.writeheader()
        writer.writerows(reaction_rows)
    predictions = {}
    print(f'Stage 2: conditions for {len(reactions)} unique reaction steps', flush=True)
    for start in range(0, len(reaction_rows), args.condition_batch_size):
        part = reaction_rows[start:start + args.condition_batch_size]
        batch_input = out / f'reactions_{start:06d}.csv'
        with batch_input.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['reaction_id', 'reaction'])
            writer.writeheader()
            writer.writerows(part)
        batch_out = out / f'conditions_{start:06d}'
        command = [sys.executable, '-u', str(ROOT / 'run.py'), '--task', 'conditions',
                   '--input', str(batch_input), '--output-dir', str(batch_out), '--project-root', str(args.project_root)]
        for option, value in [('--model-dir', args.condition_model_dir), ('--condition-db', args.condition_db), ('--name-cache', args.name_cache)]:
            if value:
                command += [option, str(value)]
        if args.no_similar_fallback:
            command.append('--no-similar-fallback')
        subprocess.run(command, check=True)
        expected = {r['reaction_id']: r['reaction'] for r in part}
        received = {}
        with (batch_out / 'results.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                pred = json.loads(line)
                key = pred['reaction_id']
                if key in received or key not in expected or pred['reaction'] != expected[key]:
                    raise ValueError('Condition result/input mismatch')
                received[key] = pred
        if set(received) != set(expected):
            raise ValueError('Missing condition records')
        predictions.update(received)
    for entry in outputs:
        for candidate in entry['routes']:
            annotate(candidate['route'], predictions)
    save_jsonl(out / 'results.jsonl', outputs)
    print(f'Finished: {out / "results.jsonl"}', flush=True)

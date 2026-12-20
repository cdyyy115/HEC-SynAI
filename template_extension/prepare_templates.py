"""Prepare read-only extracted Journal/ORD templates for an independent policy."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def discover(root):
    # Explicit completed step-6 artifacts, never raw reactions or extraction drafts.
    groups = [
        ('journal', root / 'journal_data/Journal_template_experiment/batch_results'),
        ('journal_ringbreaker', root / 'journal_data/Journal_ringbreaker_experiment/batch_results'),
        ('ord', root / 'ORD_template_experiment/batch_results_new'),
        ('ord_2', root / 'ORD_template_2/batch_results_new'),
    ]
    sources = []
    for label, folder in groups:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for run in sorted(folder.iterdir()):
            if not run.is_dir():
                continue
            # Include all global snapshots; exact SMARTS dedup and max support
            # prevent double-counting overlapping ORD snapshots/worker ranges.
            files = sorted(run.glob('merged*/**/global_unique_templates.tsv'))
            scope = 'global_snapshot'
            if not files:
                files = sorted(run.glob('chunks/*/*/06_unique_templates.tsv'))
                scope = 'available_step6_chunks_not_full_dataset_claim'
            for file in files:
                sources.append((label, file, scope))
    if not sources:
        raise ValueError('No completed step-6 template files found')
    return sources


def compile_template(smarts):
    from rdkit import Chem
    from rdkit.Chem import rdChemReactions
    reaction = rdChemReactions.ReactionFromSmarts(smarts)
    if reaction is None or reaction.GetNumReactantTemplates() != 1 or reaction.GetNumProductTemplates() < 1:
        raise ValueError('Requires one target query on left of >> and at least one precursor on right')
    _, errors = reaction.Validate(silent=True)
    if errors:
        raise ValueError(f'RDKit reaction validation errors: {errors}')
    # Own the query: some RDKit builds invalidate the borrowed template when
    # the parent ChemicalReaction is destroyed.
    return Chem.Mol(reaction.GetReactantTemplate(0))


def prepare(args):
    from rdkit import rdBase
    out = args.output_dir.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Use a new/empty output directory')
    sources = discover(args.source_root)
    old = set()
    with gzip.open(args.uspto_templates, 'rt', encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            old.add(row['retro_template'].strip())
    merged, provenance, rejected, files = {}, [], [], []
    rows_seen = 0
    for index, (label, path, scope) in enumerate(sources, 1):
        file_id = f'source_{index:04d}'
        files.append({'file_id': file_id, 'label': label, 'path': str(path.resolve()),
                      'sha256': sha(path), 'scope': scope})
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, delimiter='\t')
            if not {'retro_template', 'template_id'}.issubset(reader.fieldnames or []):
                raise ValueError(f'Missing columns: {path}')
            for line, row in enumerate(reader, 2):
                rows_seen += 1
                smarts = row['retro_template'].strip()
                tid = hashlib.sha256(smarts.encode()).hexdigest()
                support = int(row.get('unique_core_reaction_count') or row.get('experiment_count') or 1)
                if support < 1:
                    raise ValueError(f'Invalid support in {path}:{line}')
                provenance.append({'template_id': tid, 'source_file_id': file_id, 'line': line,
                                   'original_template_id': row['template_id'], 'source_counts': {
                                       k: v for k, v in row.items() if k.endswith('_count')},
                                   'already_in_uspto': smarts in old})
                if tid not in merged:
                    merged[tid] = {'template_id': tid, 'retro_template': smarts, 'support': support,
                                   'sources': {label}, 'already_in_uspto': smarts in old}
                else:
                    merged[tid]['support'] = max(merged[tid]['support'], support)
                    merged[tid]['sources'].add(label)
        if index % 50 == 0:
            print(f'Read {index}/{len(sources)} source files', flush=True)
    accepted = []
    duplicate_count = 0
    for index, row in enumerate(merged.values(), 1):
        if row.pop('already_in_uspto'):
            duplicate_count += 1
            continue
        try:
            compile_template(row['retro_template'])
        except (ValueError, RuntimeError) as exc:
            rejected.append({'template_id': row['template_id'], 'error': str(exc)})
            continue
        row['sources'] = sorted(row['sources'])
        accepted.append(row)
        if index % 10000 == 0:
            print(f'Checked {index}/{len(merged)} unique SMARTS', flush=True)
    if not accepted:
        raise ValueError('No new parseable single-target templates')
    accepted.sort(key=lambda row: (-row['support'], row['template_id']))
    out.mkdir(parents=True, exist_ok=True)
    def write_jsonl(name, rows):
        with (out / name).open('x', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    write_jsonl('custom_templates.jsonl', accepted)
    write_jsonl('template_provenance.jsonl', provenance)
    write_jsonl('rejected_templates.jsonl', rejected)
    manifest = {'source_files': files, 'source_rows': rows_seen, 'unique_exact_smarts': len(merged),
                'excluded_uspto_exact_duplicates': duplicate_count, 'rejected_count': len(rejected),
                'accepted_count': len(accepted), 'rdkit_version': rdBase.rdkitVersion,
                'uspto_sha256': sha(args.uspto_templates), 'builder_sha256': sha(Path(__file__)),
                'template_sha256': sha(out / 'custom_templates.jsonl'),
                'support_policy': 'max per-source unique_core_reaction_count; fallback experiment_count; not summed',
                'validation': 'upstream step6 artifacts + RDKit syntax/single target; no new reaction replay'}
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ('source_rows','unique_exact_smarts','excluded_uspto_exact_duplicates','rejected_count','accepted_count')}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python run.py --task retrosynthesis --method prepare", description=__doc__)
    parser.add_argument('--source-root', required=True, type=Path)
    parser.add_argument('--uspto-templates', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    prepare(parser.parse_args(argv))

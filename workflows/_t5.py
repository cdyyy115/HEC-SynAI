"""Standalone serial DirectMultiStep/T5 generation from a UTF-8 compound CSV."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


SUMMARY_FIELDS = [
    "compound_id", "name", "input_smiles", "canonical_smiles",
    "status", "route_count", "elapsed_seconds", "error",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python run.py --task retrosynthesis --method t5", description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="UTF-8 CSV containing compound_id and smiles")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path,
                        default=Path(os.getenv("HEC_SYNAI_MODEL_ROOT", Path(__file__).resolve().parents[1] / "models/synai_module/models")) / "t5",
                        help="Directory containing vocab.yaml and MODEL_NAME.ckpt")
    parser.add_argument("--model-name", default="t5_small")
    parser.add_argument("--beam-size", type=int, default=25)
    parser.add_argument("--n-steps", type=int, default=None,
                        help="Optional DMS step conditioning; not a maximum-depth filter")
    parser.add_argument("--starting-material", default=None,
                        help="Optional starting-material SMILES applied to every target")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Select only the first N input records")
    parser.add_argument("--compound-id", action="append",
                        help="Select an ID for diagnosis; repeat for multiple IDs")
    parser.add_argument("--resume", action="store_true",
                        help="Skip recorded targets, including errors and no-route results")
    parser.add_argument("--validate-only", action="store_true",
                        help="Check CSV structure/IDs only, without loading chemistry dependencies")
    args = parser.parse_args(argv)
    for option in ("beam_size", "n_steps", "limit"):
        value = getattr(args, option)
        if value is not None and value < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    return args


def read_compounds(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not {"compound_id", "smiles"}.issubset(fields):
            raise ValueError("CSV requires unique column names including compound_id and smiles")
        rows, seen = [], set()
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV record near line {line}")
            row["compound_id"] = row["compound_id"].strip()
            row["smiles"] = row["smiles"].strip()
            if not row["compound_id"] or row["compound_id"] in seen:
                raise ValueError(f"Empty or duplicate compound_id near line {line}")
            seen.add(row["compound_id"])
            rows.append(row)
    if not rows:
        raise ValueError("Input contains no compounds")
    return rows


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_backend():
    import numpy as np
    import torch
    from importlib.metadata import version
    from rdkit import Chem
    from directmultistep.generate import generate_routes

    def canonicalize(smiles):
        if not smiles or not smiles.strip():
            return None
        mol = Chem.MolFromSmiles(smiles.strip())
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else None

    def seed_everything(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    versions = {name: version(name) for name in ("directmultistep", "torch", "numpy")}
    return canonicalize, generate_routes, seed_everything, versions


class InputRejected(ValueError):
    def __init__(self, status, message, details):
        super().__init__(message)
        self.status = status
        self.details = details


def make_input_guard(processor, tokenize_smile, tokenize_path_string):
    """Apply conservative per-field limits from the supplied model vocabulary.

    Use the installed DMS tokenizer, including its special tokens. These are
    configuration limits, not a claim about a custom model's embedding sizes.
    Never truncate a SMILES string to make it fit.
    """
    limits = {
        "target": processor.product_max_length,
        "starting_material": processor.sm_max_length,
        "decoder_prefix": processor.seq_out_max_length,
    }
    if any(not isinstance(n, int) or n <= 0 for n in limits.values()):
        raise ValueError("Invalid sequence limits in model vocabulary")
    vocab_size = len(processor.idx_to_token)
    if set(processor.idx_to_token) != set(range(vocab_size)):
        raise ValueError("Model vocabulary indices must be contiguous from zero")
    for token, idx in processor.token_to_idx.items():
        if not isinstance(idx, int) or processor.idx_to_token.get(idx) != token:
            raise ValueError(f"Inconsistent vocabulary entry: {token!r}")

    def check(target, starting_material=None):
        fields = [("target", tokenize_smile(target))]
        if starting_material is not None:
            fields.append(("starting_material", tokenize_smile(starting_material)))
        prefix = "{'smiles':'" + target + "','children':[{'smiles':'"
        fields.append(("decoder_prefix", tokenize_path_string(prefix, add_eos=False)))
        details = {name: {"tokens": len(tokens), "limit": limits[name]}
                   for name, tokens in fields}
        for name, tokens in fields:
            # Decoder must have room for at least one newly generated token.
            too_long = len(tokens) >= limits[name] if name == "decoder_prefix" else len(tokens) > limits[name]
            if too_long:
                raise InputRejected("input_too_long",
                                    f"{name}: {len(tokens)} tokens exceed usable configured capacity {limits[name]}",
                                    details)
            unknown = sorted(set(tokens) - set(processor.token_to_idx))
            if unknown:
                raise InputRejected("unsupported_tokens", f"{name}: unknown tokens {unknown!r}", details)
        return details
    return check


def load_input_guard(vocab):
    from directmultistep.utils.dataset import RoutesProcessing, tokenize_smile, tokenize_path_string
    return make_input_guard(RoutesProcessing(metadata_path=vocab), tokenize_smile, tokenize_path_string)


def is_fatal_cuda_error(exc):
    message = str(exc).lower()
    return any(marker in message for marker in (
        "device-side assert", "device side assert", "cudaerrorassert",
        "srcindex < srcselectdimsize", "illegal memory access", "unspecified launch failure",
        "cuda error: an illegal instruction", "cuda error: misaligned address",
    ))


def summary_row(record):
    return {
        "compound_id": record["input"]["compound_id"],
        "name": record["input"].get("name", ""),
        "input_smiles": record["input"]["smiles"],
        "canonical_smiles": record.get("canonical_smiles", ""),
        "status": record["status"],
        "route_count": len(record.get("routes", [])),
        "elapsed_seconds": record["elapsed_seconds"],
        "error": record.get("error", ""),
    }


def run(args):
    rows = read_compounds(args.input)
    if args.compound_id:
        unknown = set(args.compound_id) - {row["compound_id"] for row in rows}
        if unknown:
            raise ValueError(f"Unknown compound IDs: {sorted(unknown)}")
    if args.validate_only:
        print(f"CSV valid: {len(rows)} records, unique IDs. SMILES chemistry not checked.")
        return 0

    out = args.output_dir.resolve()
    manifest = out / "run_config.json"
    results_path = out / "results.jsonl"
    if out.exists() and not out.is_dir():
        raise ValueError(f"Output is not a directory: {out}")
    if args.resume:
        if not manifest.is_file() or not results_path.is_file():
            raise ValueError("--resume requires an existing run_config.json and results.jsonl")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("Output directory is not empty; use --resume or a new directory")

    model_dir = args.model_dir.resolve()
    vocab = model_dir / "vocab.yaml"
    checkpoint = model_dir / f"{args.model_name}.ckpt"
    for path in (vocab, checkpoint):
        if not path.is_file():
            raise FileNotFoundError(f"Missing model asset: {path}")

    canonicalize, generate_routes, seed_everything, versions = load_backend()
    check_input = load_input_guard(vocab)
    starting_material = args.starting_material
    if starting_material is not None:
        starting_material = canonicalize(starting_material)
        if not starting_material:
            raise ValueError("Invalid --starting-material SMILES")
    signature = {
        "schema_version": 2,
        "input_sha256": file_hash(args.input),
        "checkpoint_sha256": file_hash(checkpoint),
        "vocab_sha256": file_hash(vocab),
        "runner_sha256": file_hash(Path(__file__)),
        "versions": versions,
        "model_name": args.model_name,
        "beam_size": args.beam_size,
        "n_steps": args.n_steps,
        "starting_material": starting_material,
        "commercial_stock": None,
        "seed": args.seed,
    }
    completed = []
    if args.resume:
        if json.loads(manifest.read_text(encoding="utf-8")).get("signature") != signature:
            raise ValueError("Input, model, software, or generation parameters changed; use a new output directory")
        expected = {row["compound_id"]: row for row in rows}
        seen = set()
        with results_path.open(encoding="utf-8") as handle:
            for line, text in enumerate(handle, 1):
                try:
                    record = json.loads(text)
                    cid = record["input"]["compound_id"]
                    if cid in seen or record["input"] != expected.get(cid):
                        raise ValueError("Duplicate or mismatched record")
                    summary_row(record)
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"Invalid results.jsonl line {line}; inspect before resuming") from exc
                seen.add(cid)
                completed.append(record)
    else:
        out.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({
            "signature": signature,
            "input_file": str(args.input.resolve()),
            "model_dir": str(model_dir),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    done = {r["input"]["compound_id"] for r in completed}
    selected = rows if args.limit is None else rows[:args.limit]
    if args.compound_id:
        selected = [row for row in selected if row["compound_id"] in args.compound_id]
    pending = [row for row in selected if row["compound_id"] not in done]
    print(f"Selected: {len(selected)}, skipped: {len(selected) - len(pending)}, pending: {len(pending)}", flush=True)
    with results_path.open("a" if args.resume else "x", encoding="utf-8") as results, \
            (out / "summary.csv").open("w", encoding="utf-8", newline="") as summary:
        writer = csv.DictWriter(summary, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_row(record) for record in completed)
        summary.flush()
        for index, row in enumerate(pending, 1):
            print(f"[{index}/{len(pending)}] {row['compound_id']} starting", flush=True)
            started = time.perf_counter()
            record = {"input": row, "routes": []}
            fatal = False
            try:
                smiles = canonicalize(row["smiles"])
                if not smiles:
                    record["status"] = "invalid_smiles"
                else:
                    record["canonical_smiles"] = smiles
                    record["input_check"] = check_input(smiles, starting_material)
                    seed_everything(args.seed)
                    routes = generate_routes(
                        smiles,
                        n_steps=args.n_steps,
                        starting_material=starting_material,
                        model=args.model_name,
                        beam_size=args.beam_size,
                        commercial_stock=None,
                        config_path=vocab,
                        ckpt_dir=model_dir,
                    )
                    if not isinstance(routes, (list, tuple)):
                        raise TypeError(f"Unexpected DMS result type: {type(routes).__name__}")
                    # Preserve all returned candidates without eval or additional clustering.
                    json.dumps(routes, ensure_ascii=False)
                    record["routes"] = list(routes)
                    record["status"] = "routes_found" if routes else "no_route"
            except InputRejected as exc:
                record["status"] = exc.status
                record["error"] = str(exc)
                record["input_check"] = exc.details
            except Exception as exc:
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["traceback"] = traceback.format_exc()
                print(record["traceback"], file=sys.stderr, flush=True)
                fatal = is_fatal_cuda_error(exc)
                record["fatal_cuda_error"] = fatal
            record["elapsed_seconds"] = round(time.perf_counter() - started, 3)
            results.write(json.dumps(record, ensure_ascii=False) + "\n")
            results.flush()
            writer.writerow(summary_row(record))
            summary.flush()
            print(f"  {record['status']}: {len(record['routes'])} routes, {record['elapsed_seconds']} s", flush=True)
            if record.get("error"):
                print(f"  {record['error']}", flush=True)
            if fatal:
                print("Fatal CUDA error saved. Stopping before the next target; restart the process. "
                      "--resume skips this recorded error; use a new output directory to retry it.",
                      file=sys.stderr, flush=True)
                return 2
    print(f"Finished: {out}", flush=True)
    return 0


def main(argv=None):
    try:
        return run(parse_args(argv))
    except KeyboardInterrupt:
        print("\nInterrupted. Completed records saved; use --resume to continue.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Batch failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

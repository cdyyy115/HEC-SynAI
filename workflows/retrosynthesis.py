"""Run stock-aware MCTS searches serially for a UTF-8 compound CSV.

This runner does not call an LLM, predict conditions, or render route images.
Heavy chemistry dependencies are imported only after argument/input validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_FIELDS = [
    "compound_id", "name", "input_smiles", "canonical_smiles", "status",
    "strict_route_count", "partial_route_count", "best_partial_stock_hit_rate",
    "elapsed_seconds", "error",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python run.py --task retrosynthesis --method mcts", description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "examples/compounds.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/mcts")
    parser.add_argument("--project-root", type=Path, default=ROOT / "models/synai_module",
                        help="Directory containing the synai_core package")
    parser.add_argument("--mcts-config", type=Path,
                        help="Override the MCTS YAML path (model/stock paths inside it must exist)")
    parser.add_argument("--stock", default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Process only the first N CSV rows")
    parser.add_argument("--resume", action="store_true",
                        help="Skip all recorded rows, including errors and no-route results")
    parser.add_argument("--validate-only", action="store_true",
                        help="Check CSV columns and IDs only; no chemistry/model loading")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


def read_compounds(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"compound_id", "smiles"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain compound_id and smiles columns")
        rows = []
        seen = set()
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV record near line {line}")
            compound_id = row["compound_id"].strip()
            if not compound_id or compound_id in seen:
                raise ValueError(f"Missing or duplicate compound_id near line {line}: {compound_id!r}")
            seen.add(compound_id)
            row["compound_id"] = compound_id
            row["smiles"] = row["smiles"].strip()
            rows.append(row)
    if not rows:
        raise ValueError("Input CSV has no compound records")
    return rows


def load_backend(args):
    project = args.project_root.resolve()
    if not (project / "synai_core").is_dir():
        raise FileNotFoundError(f"synai_core not found under {project}; set --project-root")
    sys.path.insert(0, str(project))
    from synai_core.config import ensure_legacy_import_path, seed_everything
    ensure_legacy_import_path()
    from synai_core.chemistry.tools import mcts_syn
    from rdkit import Chem

    config = (args.mcts_config or Path(mcts_syn.MCTS_CONFIG_PATH)).resolve()
    if not config.is_file():
        raise FileNotFoundError(f"MCTS YAML not found: {config}; set --mcts-config")
    mcts_syn.MCTS_CONFIG_PATH = str(config)

    def canonicalize(smiles):
        if not smiles:
            return None
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else None

    profile = {
        "max_transforms": mcts_syn.BALANCED_MAX_TRANSFORMS,
        "iteration_limit": mcts_syn.BALANCED_ITERATION_LIMIT,
        "time_limit": mcts_syn.BALANCED_TIME_LIMIT,
        "max_strict_routes": mcts_syn.MAX_RETURNED_ROUTES,
        "max_partial_routes": mcts_syn.MAX_PARTIAL_ROUTES,
    }
    return canonicalize, mcts_syn.mcts_retrosynthesis_hybrid_search, seed_everything, config, profile


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def summary_row(record):
    source = record["input"]
    result = record.get("result") or {}
    partial = result.get("partial_candidates") or []
    return {
        "compound_id": source["compound_id"],
        "name": source.get("name", ""),
        "input_smiles": source["smiles"],
        "canonical_smiles": record.get("canonical_smiles", ""),
        "status": record["status"],
        "strict_route_count": len(result.get("routes") or []),
        "partial_route_count": len(partial),
        "best_partial_stock_hit_rate": max((p["stock_hit_rate"] for p in partial), default=""),
        "elapsed_seconds": record["elapsed_seconds"],
        "error": record.get("error", ""),
    }


def run(args):
    rows = read_compounds(args.input)
    if args.validate_only:
        print(f"CSV valid: {len(rows)} records; unique IDs; UTF-8. SMILES chemistry not checked.")
        return 0

    canonicalize, search, seed_everything, config, profile = load_backend(args)
    # Per-target seeding makes skipped records independent of the RNG history.
    signature = {
        "schema_version": 1,
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "mcts_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "mcts_source_sha256": hashlib.sha256(
            (args.project_root / "synai_core/chemistry/tools/mcts_syn.py").read_bytes()
        ).hexdigest(),
        "stock": args.stock, "seed": args.seed, "profile": profile,
    }
    out = args.output_dir.resolve()
    if out.exists() and not out.is_dir():
        raise ValueError(f"Output is not a directory: {out}")
    if not args.resume and out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory is not empty: {out}; use --resume or a new directory")

    config_path = out / "run_config.json"
    results_path = out / "results.jsonl"
    completed = []
    if args.resume:
        if not config_path.is_file() or not results_path.is_file():
            raise ValueError("--resume requires run_config.json and results.jsonl from a previous run")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous.get("signature") != signature:
            raise ValueError("Input/search configuration differs from the saved run; use a new output directory")
        with results_path.open(encoding="utf-8") as handle:
            for line, text in enumerate(handle, 1):
                try:
                    completed.append(json.loads(text))
                except ValueError as exc:
                    raise ValueError(f"Invalid results.jsonl line {line}; inspect it before resuming") from exc
    else:
        out.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps({
            "signature": signature,
            "input_file": str(args.input.resolve()),
            "project_root": str(args.project_root.resolve()),
            "mcts_config": str(config),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    done = {record["input"]["compound_id"] for record in completed}
    selected = rows if args.limit is None else rows[:args.limit]
    pending = [row for row in selected if row["compound_id"] not in done]
    print(f"Selected: {len(selected)}; skipped: {len(selected)-len(pending)}; pending: {len(pending)}", flush=True)
    print(f"Search profile: {profile}; stock: {args.stock}", flush=True)
    # Rebuild the derived summary on resume, including records flushed before an interruption.
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as summary, \
            results_path.open("a" if args.resume else "x", encoding="utf-8") as results:
        writer = csv.DictWriter(summary, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_row(record) for record in completed)
        summary.flush()
        for index, row in enumerate(pending, 1):
            started = time.perf_counter()
            record = {"input": row}
            print(f"[{index}/{len(pending)}] {row['compound_id']} starting", flush=True)
            try:
                smiles = canonicalize(row["smiles"])
                if not smiles:
                    record["status"] = "invalid_smiles"
                else:
                    record["canonical_smiles"] = smiles
                    seed_everything(args.seed)
                    result = search(target_smiles=smiles, stock=args.stock)
                    record["result"] = result
                    record["status"] = (
                        "strict_stock_routes" if result["routes"] else
                        "partial_stock_routes" if result["partial_candidates"] else "no_route"
                    )
            except Exception as exc:
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
            record["elapsed_seconds"] = round(time.perf_counter() - started, 3)
            results.write(json.dumps(record, ensure_ascii=False, default=json_default) + "\n")
            results.flush()
            writer.writerow(summary_row(record))
            summary.flush()
            print(f"  {record['status']} ({record['elapsed_seconds']} s)", flush=True)
    print(f"Finished. Results: {results_path}; summary: {out / 'summary.csv'}", flush=True)
    return 0


def main(argv=None):
    try:
        return run(parse_args(argv))
    except KeyboardInterrupt:
        print("\nInterrupted. Completed records were saved; use --resume to continue.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Batch failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def hybrid(argv=None):
    """Run extended MCTS, independent T5 generation and stock-aware merging."""
    parser = argparse.ArgumentParser(
        prog="python run.py --task retrosynthesis --method hybrid",
        description=hybrid.__doc__,
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--custom-templates", type=Path, default=os.getenv("HEC_CUSTOM_TEMPLATES") or None)
    parser.add_argument("--custom-weight", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args(argv)
    if not 0 <= args.custom_weight <= 1 or args.top_k < 1:
        parser.error("Use a template weight in [0, 1] and a positive top-k")
    if not args.custom_templates:
        parser.error("Supply --custom-templates or set HEC_CUSTOM_TEMPLATES")
    assets = Path(os.getenv("HEC_SYNAI_MODEL_ROOT", ROOT / "models/synai_module/models"))
    stock = assets / "mcts/stock_full.hdf5"
    for path in (args.input, args.custom_templates, stock, assets / "t5/vocab.yaml", assets / "t5/t5_small.ckpt"):
        if not path.is_file():
            raise FileNotFoundError(path)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-u", str(ROOT / "run.py"), "--task", "retrosynthesis",
               "--input", str(args.input), "--method"]
    # Release model memory between stages, as in the original separate runs.
    subprocess.run(command + [
        "custom", "--output-dir", str(out / "mcts"), "--custom-templates", str(args.custom_templates),
        "--custom-weight", str(args.custom_weight), "--max-transforms", "6", "--iterations", "300",
        "--time-limit", "180", "--max-routes", "40", "--seed", "42",
    ], check=True)
    subprocess.run(command + [
        "t5", "--output-dir", str(out / "t5"), "--model-name", "t5_small", "--beam-size", "25",
    ], check=True)
    subprocess.run(command + [
        "merge", "--output-dir", str(out / "merged"), "--mcts-results", str(out / "mcts/results.jsonl"),
        "--t5-results", str(out / "t5/results.jsonl"), "--stock", str(stock), "--top-k", str(args.top_k),
    ], check=True)
    return 0

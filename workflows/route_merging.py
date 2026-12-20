"""Merge saved batch MCTS/T5 JSONL results without inference or service imports."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python run.py --task retrosynthesis --method merge", description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Original compound_id,smiles CSV")
    parser.add_argument("--mcts-results", required=True, type=Path)
    parser.add_argument("--t5-results", required=True, type=Path)
    parser.add_argument("--stock", required=True, type=Path, help="HDF5 with full InChIKeys")
    parser.add_argument("--stock-key", default="table")
    parser.add_argument("--stock-column", default="inchi_key")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    return args


def load_compounds(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not {"compound_id", "smiles"}.issubset(fields):
            raise ValueError("CSV requires unique columns including compound_id and smiles")
        rows, seen = [], set()
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError("Malformed CSV record")
            row["compound_id"] = row["compound_id"].strip()
            row["smiles"] = row["smiles"].strip()
            cid = row["compound_id"]
            if not cid or cid in seen:
                raise ValueError(f"Missing or duplicate compound_id: {cid!r}")
            seen.add(cid)
            rows.append(row)
    if not rows:
        raise ValueError("Empty input CSV")
    return rows


def load_results(path, rows, canonical):
    expected = {r["compound_id"]: r for r in rows}
    records = {}
    with path.open(encoding="utf-8-sig") as handle:
        for line, text in enumerate(handle, 1):
            try:
                record = json.loads(text)
                source = record["input"]
                cid = source["compound_id"]
                if cid not in expected or cid in records:
                    raise ValueError(f"Unknown or duplicate ID: {cid}")
                original = expected[cid]["smiles"]
                provided = source["smiles"]
                if not isinstance(provided, str):
                    raise ValueError("Input SMILES is not a string")
                if original != provided and (not canonical(original) or canonical(original) != canonical(provided)):
                    raise ValueError(f"Target mismatch for {cid}; do not mix datasets")
                if record.get("canonical_smiles") and canonical(record["canonical_smiles"]) != canonical(original):
                    raise ValueError(f"Canonical target mismatch for {cid}")
                if not isinstance(record.get("status"), str):
                    raise ValueError("Missing source status")
                records[cid] = record
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}, line {line}: {exc}") from exc
    return records


def load_chemistry():
    from rdkit import Chem, rdBase

    @lru_cache(maxsize=100000)
    def canonical(smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else None

    @lru_cache(maxsize=100000)
    def inchikey(smiles):
        mol = Chem.MolFromSmiles(smiles)
        key = Chem.MolToInchiKey(mol) if mol is not None else ""
        if not key:
            raise ValueError(f"Cannot produce InChIKey: {smiles}")
        return key

    return canonical, inchikey, rdBase.rdkitVersion


def load_stock(path, key, column):
    import pandas as pd
    frame = pd.read_hdf(path, key=key)
    if column not in frame.columns:
        raise ValueError(f"Stock column {column!r} missing; found {list(frame.columns)}")
    values = frame[column]
    if values.isna().any():
        raise ValueError("Stock contains null InChIKeys")
    stock = {value.decode("ascii") if isinstance(value, bytes) else str(value) for value in values}
    if not stock or any(not re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", value) for value in stock):
        raise ValueError("Stock must contain full, nonempty InChIKeys")
    return stock, pd.__version__


def normalize_route(raw, canonical):
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = ast.literal_eval(raw)  # Older DMS output is a Python dict literal.

    def visit(node, ancestors, depth):
        if depth > 100 or not isinstance(node, dict):
            raise ValueError("Malformed or excessively deep route")
        if node.get("type") == "reaction":
            raise ValueError("Expected molecule-only tree, not raw AiZynth reaction nodes")
        smiles = canonical(node.get("smiles"))
        if not smiles:
            raise ValueError("Invalid molecule in route")
        if smiles in ancestors:
            raise ValueError("Repeated molecule on an ancestor path (cyclic route)")
        children = node.get("children", [])
        if children is None:
            children = []
        if not isinstance(children, list):
            raise ValueError("Route children must be a list")
        result = {"smiles": smiles}
        if children:
            clean = [visit(child, ancestors | {smiles}, depth + 1) for child in children]
            result["children"] = sorted(clean, key=route_signature)
        return result

    route = visit(raw, set(), 0)
    if not route.get("children"):
        raise ValueError("Zero-step target-only tree is not a synthesis route")
    return route


def route_signature(route):
    return json.dumps(route, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def evaluate(route, stock, inchikey):
    leaves, steps, max_depth = [], 0, 0

    def visit(node, depth):
        nonlocal steps, max_depth
        max_depth = max(max_depth, depth)
        if node.get("children"):
            steps += 1
            for child in node["children"]:
                visit(child, depth + 1)
        else:
            key = inchikey(node["smiles"])
            leaves.append({"smiles": node["smiles"], "inchi_key": key, "in_stock": key in stock})

    visit(route, 0)
    hits = sum(leaf["in_stock"] for leaf in leaves)
    missing = sorted({leaf["smiles"] for leaf in leaves if not leaf["in_stock"]})
    return {
        "route_type": "strict_stock" if hits == len(leaves) else "partial_stock",
        "leaf_count": len(leaves), "stock_hit_count": hits,
        "stock_hit_rate": hits / len(leaves), "missing_leaf_count": len(leaves) - hits,
        "missing_leaves": missing, "leaf_stock": leaves,
        "reaction_step_count": steps, "max_depth": max_depth,
    }


def candidates(record, source):
    if record is None:
        return
    if source == "t5":
        groups = {"routes": record.get("routes", [])}
    else:
        result = record.get("result") or {}
        if not isinstance(result, dict):
            raise ValueError("MCTS result must be a dictionary")
        groups = {key: result.get(key, []) for key in ("routes", "partial_candidates", "incomplete_candidates")}
    for group, items in groups.items():
        if not isinstance(items, list):
            raise ValueError(f"{source}.{group} must be a list")
        for index, item in enumerate(items, 1):
            raw = item.get("route") if group != "routes" and isinstance(item, dict) else item
            yield raw, {"source": source, "group": group, "index": index}


def merge_target(row, source_records, canonical, inchikey, stock, top_k):
    target = canonical(row["smiles"])
    result = {"input": row, "canonical_smiles": target, "source_records": {},
              "rejected_routes": [], "candidate_count": 0}
    merged = {}
    for source, record in source_records.items():
        result["source_records"][source] = {
            "status": record["status"] if record else "missing_record",
            "error": record.get("error") if record else None,
            "elapsed_seconds": record.get("elapsed_seconds") if record else None,
        }
        for raw, origin in candidates(record, source):
            result["candidate_count"] += 1
            try:
                route = normalize_route(raw, canonical)
                if route["smiles"] != target:
                    raise ValueError("Route root does not match target")
                signature = route_signature(route)
                if signature not in merged:
                    merged[signature] = {"route": route, "sources": [], "origins": [],
                                         **evaluate(route, stock, inchikey)}
                entry = merged[signature]
                if source not in entry["sources"]:
                    entry["sources"].append(source)
                entry["origins"].append(origin)
            except (ValueError, SyntaxError, TypeError, KeyError, RecursionError) as exc:
                result["rejected_routes"].append({**origin, "error": str(exc)})
    ranked = sorted(merged.values(), key=lambda r: (
        r["route_type"] != "strict_stock", -r["stock_hit_rate"], -r["stock_hit_count"],
        r["missing_leaf_count"], r["reaction_step_count"], r["max_depth"], route_signature(r["route"])))
    for rank, entry in enumerate(ranked, 1):
        entry["route_id"] = rank
        entry["sources"].sort()
    result["all_routes"] = ranked
    result["routes"] = ranked[:top_k]
    result["unique_route_count"] = len(ranked)
    result["status"] = ("invalid_smiles" if target is None else
                        "strict_stock_routes" if ranked and ranked[0]["route_type"] == "strict_stock" else
                        "partial_stock_routes" if ranked else "no_merged_route")
    return result


def run(args):
    out = args.output_dir.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Use a new or empty output directory; source results are never overwritten")
    rows = load_compounds(args.input)
    canonical, inchikey, rdkit_version = load_chemistry()
    paths = {"input": args.input, "mcts": args.mcts_results, "t5": args.t5_results, "stock": args.stock}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    # Hash before and after loading: reject files changing while a merge is being prepared.
    hashes = {name: digest(path) for name, path in paths.items()}
    mcts = load_results(args.mcts_results, rows, canonical)
    t5 = load_results(args.t5_results, rows, canonical)
    print("Loading stock (CPU/RAM only)...", flush=True)
    stock, pandas_version = load_stock(args.stock, args.stock_key, args.stock_column)
    for name, path in paths.items():
        if digest(path) != hashes[name]:
            raise ValueError(f"{name} changed while loading; merge after generation has stopped")
    output = [merge_target(row, {"mcts": mcts.get(row["compound_id"]), "t5": t5.get(row["compound_id"])},
                           canonical, inchikey, stock, args.top_k) for row in rows]
    out.mkdir(parents=True, exist_ok=True)
    config = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
              "files": {name: {"path": str(path.resolve()), "sha256": hashes[name]} for name, path in paths.items()},
              "runner_sha256": digest(Path(__file__)), "rdkit_version": rdkit_version,
              "pandas_version": pandas_version, "stock_key": args.stock_key, "stock_column": args.stock_column,
              "stock_size": len(stock), "top_k": args.top_k,
              "ranking": "strict first, hit rate desc, hit count desc, missing count asc, steps asc, depth asc",
              "stock_matching": "full InChIKey membership; leaf occurrences; no price/availability filters"}
    (out / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fields = ["compound_id", "status", "mcts_status", "t5_status", "candidate_count", "rejected_count",
              "unique_route_count", "selected_count", "strict_count", "partial_count", "shared_count"]
    with (out / "results.jsonl").open("x", encoding="utf-8") as result_file, \
            (out / "summary.csv").open("x", encoding="utf-8", newline="") as summary:
        writer = csv.DictWriter(summary, fieldnames=fields)
        writer.writeheader()
        for record in output:
            result_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            selected = record["routes"]
            writer.writerow({"compound_id": record["input"]["compound_id"], "status": record["status"],
                             "mcts_status": record["source_records"]["mcts"]["status"],
                             "t5_status": record["source_records"]["t5"]["status"],
                             "candidate_count": record["candidate_count"],
                             "rejected_count": len(record["rejected_routes"]),
                             "unique_route_count": record["unique_route_count"], "selected_count": len(selected),
                             "strict_count": sum(r["route_type"] == "strict_stock" for r in selected),
                             "partial_count": sum(r["route_type"] == "partial_stock" for r in selected),
                             "shared_count": sum(len(r["sources"]) == 2 for r in selected)})
    print(f"Merged {len(output)} targets; stock contains {len(stock)} unique keys. Output: {out}")
    return 0


def main(argv=None):
    try:
        return run(parse_args(argv))
    except Exception as exc:
        print(f"Merge failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

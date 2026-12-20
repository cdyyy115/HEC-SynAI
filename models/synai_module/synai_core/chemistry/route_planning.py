from __future__ import annotations

import json
import pickle as pkl

import pandas as pd
from langgraph.config import get_stream_writer

from synai_core.config import ensure_legacy_import_path
from synai_core.session import result_url, session_id_from_config, session_output_dir

ensure_legacy_import_path()
from directmultistep.utils.web_visualize import create_tree_from_path_string
from tools.condition_pred import (
    MappingConfig,
    ReactionMappingJob,
    combine_reactions_to_tree,
    generate_condition_predictions,
    is_missing,
    process_condition_predictions,
    process_mapped_data,
    retrieve_sim_condition,
    route2reactions,
)
from tools.mcts_syn import mcts_retrosynthesis_hybrid_search
from tools.route_cluster import remove_repetitions
from tools.route_vis import draw_tree_from_path_string


MANIFEST_FILENAME = "route_result.json"
NO_ROUTE_MESSAGE = (
    "The search returned no routes. The available templates may not cover the target, "
    "the search may have reached its limits, or the model may not support this target."
)


def _write_route_result(pkl_path, route_info) -> None:
    """Materialize the compatibility result file, including empty results."""
    with open(pkl_path, "wb") as file_obj:
        pkl.dump(route_info, file_obj)


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _write_manifest(path, manifest) -> None:
    path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )


def _iter_route_nodes(route):
    yield route
    for child in route.get("children") or []:
        yield from _iter_route_nodes(child)


def _route_leaf_count(route) -> int:
    return sum(1 for node in _iter_route_nodes(route) if not node.get("children"))


def _route_step_count(route) -> int:
    return sum(1 for node in _iter_route_nodes(route) if node.get("children"))


def _strict_route_entries(route_strings):
    route_dicts = [json.loads(route_string) for route_string in route_strings]
    route_dicts = remove_repetitions(route_dicts)
    entries = []
    for index, route in enumerate(route_dicts, 1):
        leaf_count = _route_leaf_count(route)
        entries.append(
            {
                "route_id": index,
                "route_type": "strict_stock",
                "route": route,
                "reaction_step_count": _route_step_count(route),
                "leaf_count": leaf_count,
                "stock_hit_count": leaf_count,
                "stock_hit_rate": 1.0,
                "missing_leaf_count": 0,
                "missing_leaves": [],
                "condition_status": "pending",
                "artifacts": {},
            }
        )
    return entries


def _partial_route_entries(search_result):
    candidates = search_result.get("partial_candidates") or []
    entries = []
    for index, candidate in enumerate(candidates, 1):
        entries.append(
            {
                "route_id": index,
                "route_type": "partial_stock",
                "route": candidate["route"],
                "reaction_step_count": candidate["reaction_step_count"],
                "leaf_count": candidate["leaf_count"],
                "stock_hit_count": candidate["stock_hit_count"],
                "stock_hit_rate": candidate["stock_hit_rate"],
                "missing_leaf_count": candidate["missing_leaf_count"],
                "missing_leaves": candidate["missing_leaves"],
                "condition_status": "pending",
                "artifacts": {},
            }
        )
    return entries


def _stream_search_result(entries, result_type, custom_wrt) -> None:
    custom_wrt("\n### Route selection\n\n")
    if result_type == "strict_stock_routes":
        custom_wrt(
            f"**Routes with all starting materials in stock: {len(entries)}.** "
            "These routes will proceed to condition recommendation.\n"
        )
    else:
        custom_wrt(
            "No route had all starting materials in stock. The routes below are ranked first by "
            "the fraction of starting materials in stock, then by the number in stock.\n\n"
            "> Note: Each reaction tree is complete, but some starting materials are missing from the stock database. "
            "The system will still recommend conditions. Verify how to source the missing materials before proceeding.\n"
        )

    for entry in entries:
        custom_wrt(
            f"\n**Route {entry['route_id']}**\n\n"
            f"- Stock coverage: {'Full' if entry['route_type'] == 'strict_stock' else 'Partial'}\n"
            f"- Reaction steps: {entry['reaction_step_count']}\n"
            f"- Starting materials in stock: {entry['stock_hit_count']}/{entry['leaf_count']} "
            f"({entry['stock_hit_rate']:.1%})\n"
        )
        if entry["missing_leaves"]:
            custom_wrt("- Starting materials missing from stock:\n")
            for smiles in entry["missing_leaves"]:
                custom_wrt(f"  - `{smiles}`\n")


def _recommend_route_conditions(
    route_dict,
    route_index,
    runtime,
    output_dir,
    session_id,
):
    single_rxn_list = route2reactions(route_dict)
    df_rxns = pd.DataFrame(single_rxn_list, columns=["reaction"])
    single_rxn_path = output_dir / f"single_rxn_{route_index}.csv"
    df_rxns.to_csv(single_rxn_path, index=False)

    output_map_path = output_dir / f"mapped_{route_index}.csv"
    map_cfg = MappingConfig(
        input_csv=single_rxn_path,
        output_csv=output_map_path,
    )
    mapped_data = ReactionMappingJob(map_cfg).run()

    tpl_path = output_dir / f"template_{route_index}.csv"
    process_mapped_data(mapped_data, tpl_path)

    cond_dct_path = output_dir / f"condition_predictions_{route_index}.json"
    mpnn_csv_path = output_dir / f"mpnn_preds_{route_index}.csv"
    generate_condition_predictions(
        single_rxn_path,
        tpl_path,
        mpnn_csv_path,
        cond_dct_path,
    )

    conditions_ml = process_condition_predictions(
        single_rxn_path,
        cond_dct_path,
        runtime.name_cache,
    )
    conditions_sim = retrieve_sim_condition(
        df_rxns,
        runtime.condition_db,
        runtime.name_cache,
    )
    for rxn_ml, rxn_sim in zip(conditions_ml, conditions_sim):
        for rxn_key in ["catalyst", "solvent", "reagent"]:
            if is_missing(rxn_ml.get(rxn_key)):
                rxn_ml[rxn_key] = (
                    rxn_sim.get(rxn_key)
                    if not is_missing(rxn_sim.get(rxn_key))
                    else "N/A"
                )

    rxn_cond_tree_path = output_dir / f"reaction_condition_tree_{route_index}.json"
    rxn_cond_tree = combine_reactions_to_tree(
        conditions_ml,
        rxn_cond_tree_path,
    )
    img_filename = f"route_{route_index}"
    draw_tree_from_path_string(
        path_string=json.dumps(rxn_cond_tree),
        save_path=output_dir / img_filename,
        width=360,
        height=260,
        x_margin=70,
        y_margin=40,
        theme="light",
        scale=1,
    )

    image_url = result_url(
        runtime.settings,
        session_id,
        f"{img_filename}.svg",
    )
    rxn_obj = create_tree_from_path_string(json.dumps(route_dict))
    artifacts = {
        "route_image": f"{img_filename}.svg",
        "single_reactions": single_rxn_path.name,
        "mapped_reactions": output_map_path.name,
        "templates": tpl_path.name,
        "condition_predictions": cond_dct_path.name,
        "condition_tree": rxn_cond_tree_path.name,
    }
    return image_url, rxn_obj.__str__(), artifacts


def plan_synthesis_route_impl(target_molecule: str, config, runtime) -> str:
    session_id = session_id_from_config(config)
    custom_wrt = get_stream_writer()
    output_dir = session_output_dir(runtime.settings, session_id)
    pkl_path = output_dir / "rxn_info_dct.pkl"
    manifest_path = output_dir / MANIFEST_FILENAME

    rxn_info_dct = {}
    _write_route_result(pkl_path, rxn_info_dct)

    from synai_core.chemistry.molecule_io import canonicalize_smiles

    target_smiles = canonicalize_smiles(target_molecule)
    if target_smiles is None:
        manifest = {
            "schema_version": "1.0",
            "result_type": "invalid_target",
            "target_smiles": target_molecule,
            "route_count": 0,
            "routes": [],
        }
        _write_manifest(manifest_path, manifest)
        custom_wrt(
            "\nCould not identify a valid molecular structure in the image. "
            "Upload a clearer structure image or enter a valid SMILES string.\n"
        )
        return str(pkl_path)

    custom_wrt(
        "\n## Retrosynthetic planning\n\n"
        f"- Target molecule: `{target_smiles}`\n"
        "- Stock policy: Prefer routes with full stock coverage. If none qualify, show the best partial matches.\n"
        "- Search parameters: max_transforms=6, iteration_limit=300, time_limit=180 s\n"
    )

    with runtime.settings.route_semaphore:
        custom_wrt("\n### 1. Route search\n\nRunning MCTS retrosynthesis search...\n")
        search_result = mcts_retrosynthesis_hybrid_search(
            target_smiles=target_smiles
        )
        custom_wrt("Route search complete.\n")

        if search_result["routes"]:
            result_type = "strict_stock_routes"
            entries = _strict_route_entries(search_result["routes"])
        else:
            result_type = "partial_stock_routes"
            entries = _partial_route_entries(search_result)

        if not entries:
            result_type = "no_route"

        manifest = {
            "schema_version": "1.0",
            "result_type": result_type,
            "target_smiles": target_smiles,
            "route_count": len(entries),
            "ranking_policy": (
                "strict_stock_first; partial_stock_hit_rate_desc; "
                "stock_hit_count_desc; missing_leaf_count_asc; "
                "reaction_step_count_asc"
            ),
            "mcts_profile": search_result["profile"],
            "mcts_search_stats": search_result["search_stats"],
            "routes": entries,
        }
        _write_manifest(manifest_path, manifest)

        if not entries:
            custom_wrt(f"\n### Search results\n\n{NO_ROUTE_MESSAGE}\n")
            return str(pkl_path)

        _stream_search_result(entries, result_type, custom_wrt)
        custom_wrt(
            "\n### 2. Reaction condition recommendations\n\n"
            f"Routes to process in sequence: {len(entries)}.\n"
        )

        for entry in entries:
            index = entry["route_id"]
            custom_wrt(
                f"\n- Route {index}/{len(entries)}: Recommending reaction conditions...\n"
            )
            entry["condition_status"] = "processing"
            _write_manifest(manifest_path, manifest)
            try:
                image_url, route_tree, artifacts = _recommend_route_conditions(
                    entry["route"],
                    index,
                    runtime,
                    output_dir,
                    session_id,
                )
            except Exception as exc:
                entry["condition_status"] = "failed"
                entry["condition_error"] = str(exc)
                _write_manifest(manifest_path, manifest)
                custom_wrt(f"  - Condition recommendation failed for route {index}: {exc}\n")
                continue

            entry["condition_status"] = "completed"
            entry["artifacts"] = artifacts
            rxn_info_dct[image_url] = route_tree
            _write_route_result(pkl_path, rxn_info_dct)
            _write_manifest(manifest_path, manifest)
            custom_wrt(f"  - Condition recommendation complete for route {index}.\n")

    completed = sum(
        entry["condition_status"] == "completed" for entry in entries
    )
    failed = len(entries) - completed
    custom_wrt(
        "\n### Planning complete\n\n"
        f"- Stock coverage: {'Full' if result_type == 'strict_stock_routes' else 'Partial'}\n"
        f"- Routes shown: {len(entries)}\n"
        f"- Routes with successful condition recommendations: {completed}\n"
        f"- Routes with failed condition recommendations: {failed}\n"
    )
    return str(pkl_path)

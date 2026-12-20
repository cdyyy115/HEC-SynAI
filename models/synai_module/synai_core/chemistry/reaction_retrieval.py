from __future__ import annotations

import re 
from typing import List

import cairosvg
from langgraph.config import get_stream_writer

from synai_core.config import ensure_legacy_import_path
from synai_core.session import result_url, session_id_from_config, session_output_dir

ensure_legacy_import_path()
from tools.rxn_retrieval import draw_rxn, extract_reactions_with_ids_from_tree, retrieve_reactions


def _prepared_target_reaction_ids(query_route: str) -> List[int] | None:
    match = re.search(r"Target Reaction IDs:\s*(ALL|\[[^\]]*\])", query_route, re.IGNORECASE)
    if not match or match.group(1).upper() == "ALL":
        return None
    return [int(raw_id) for raw_id in re.findall(r"\d+", match.group(1))]


def retrieve_similar_reactions_impl(query_route: str, reaction_ids: List[int], config, runtime):
    session_id = session_id_from_config(config)
    custom_wrt = get_stream_writer()
    output_dir = session_output_dir(runtime.settings, session_id)

    rxn_id_to_str = extract_reactions_with_ids_from_tree(query_route)
    prepared_target_ids = _prepared_target_reaction_ids(query_route)
    if prepared_target_ids is not None:
        # The query preparer adds this line when the user explicitly selects
        # Reaction IDs. Trust it over model-inferred tool arguments.
        reaction_ids = prepared_target_ids
    if not reaction_ids:
        # No explicit user selection means "retrieve all reactions in the
        # provided route"; keep this as the default behavior.
        reaction_ids = list(rxn_id_to_str.keys())
        
    target_rxn_id_dct = {}
    missing_rxn_ids = []
    for rxn_id in reaction_ids:
        if rxn_id not in rxn_id_to_str:
            missing_rxn_ids.append(rxn_id)
            continue
        target_rxn_id_dct[rxn_id_to_str[rxn_id]] = rxn_id

    if missing_rxn_ids:
        custom_wrt(f"\nNo reactions found for Reaction ID(s): {missing_rxn_ids}\n")
    if not target_rxn_id_dct:
        custom_wrt("\nNo valid reactions were available for retrieval.\n")
        return

    sim_rxn_dict = retrieve_reactions(list(target_rxn_id_dct.keys()), runtime.rxn_db)
    for query_rxn, results in sim_rxn_dict.items():
        query_rxn_id = target_rxn_id_dct[query_rxn]
        custom_wrt(f"\n**Query Reaction ID {query_rxn_id}:**\n`{query_rxn}`\n")

        query_reaction_svg = draw_rxn(query_rxn, query_rxn_id)
        query_save_path = output_dir / f"query_{query_rxn_id}.png"
        cairosvg.svg2png(
            bytestring=query_reaction_svg.encode("utf-8"),
            background_color="white",
            write_to=str(query_save_path),
        )
        custom_wrt(f"![query_{query_rxn_id}]({result_url(runtime.settings, session_id, f'query_{query_rxn_id}.png')})\n")

        if results is None:
            custom_wrt("No similar reactions retrieved.")
            continue

        for idx, res in enumerate(results):
            custom_wrt(f"**Retrieved Reaction ID {idx}:**\n```\n")
            custom_wrt(f"Reaction: {res['reaction']}\n")
            if res["catalyst"]:
                custom_wrt(f"Catalyst: {res['catalyst']}\n")
            if res["reagent"]:
                custom_wrt(f"Reagent: {res['reagent']}\n")
            if res["solvent"]:
                custom_wrt(f"Solvent: {res['solvent']}\n")
            custom_wrt(f"Reference: {res['reference']}\n")
            custom_wrt(f"Similarity: {res['sims']:.2f}\n```\n")

            reaction_svg = draw_rxn(
                res["reaction"],
                query_rxn_id,
                idx,
                mcs_query_rxn=query_rxn,
            )
            filename = f"query{query_rxn_id}_retrieve{idx}.png"
            retrieve_save_path = output_dir / filename
            cairosvg.svg2png(
                bytestring=reaction_svg.encode("utf-8"),
                background_color="white",
                write_to=str(retrieve_save_path),
            )
            custom_wrt(f"![query{query_rxn_id}_retrieve{idx}]({result_url(runtime.settings, session_id, filename)})\n\n")

    custom_wrt("\n")

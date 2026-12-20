from __future__ import annotations

import json
import os
import pickle as pkl
import re
from pathlib import Path
from typing import List

from langgraph.config import get_stream_writer

from synai_core.prompts import ANALYSIS_PROMPT


NO_ROUTE_ANALYSIS_MESSAGE = (
    "No routes have condition recommendations yet. Route analysis cannot proceed."
)


def _load_route_manifest(result_path: Path) -> dict:
    manifest_path = result_path.with_name("route_result.json")
    if not manifest_path.is_file():
        return {}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}


def analyze_synthesis_routes_impl(
    rxn_pkl_path: str, analysis_model
) -> List[str]:
    custom_wrt = get_stream_writer()
    result_path = Path(rxn_pkl_path)

    if not result_path.is_file():
        message = "Cannot analyze routes because the route planning results file is missing."
        custom_wrt(f"\n{message}\n")
        return [message]

    with result_path.open("rb") as file_obj:
        rxn_info_dct = pkl.load(file_obj)
    manifest = _load_route_manifest(result_path)

    if not rxn_info_dct:
        custom_wrt(f"\n{NO_ROUTE_ANALYSIS_MESSAGE}\n")
        return [NO_ROUTE_ANALYSIS_MESSAGE]

    result_type = manifest.get("result_type")
    custom_wrt(
        "\n## Route analysis\n\n"
        f"Analyzing routes with recommended conditions: {len(rxn_info_dct)}.\n"
    )
    if result_type == "partial_stock_routes":
        custom_wrt(
            "\n> Note: These routes have partial stock coverage. Check the list of missing "
            "starting materials for each route before assessing its feasibility.\n"
        )

    analysis_contents = []
    for route_id, (reaction_img_url, rxn_str_tree) in enumerate(
        rxn_info_dct.items(), 1
    ):
        route_num = os.path.basename(reaction_img_url).split(".")[0].split("_")[-1]
        reaction_img_name = f"Route{route_num}"
        custom_wrt("\n")

        route_metadata = next(
            (
                route
                for route in manifest.get("routes", [])
                if str(route.get("route_id")) == str(route_num)
            ),
            {},
        )
        stock_context = ""
        if route_metadata.get("route_type") == "partial_stock":
            stock_context = (
                "\nThis is a partial-stock route. "
                f"Starting-material stock coverage is "
                f"{route_metadata.get('stock_hit_count', 0)}/"
                f"{route_metadata.get('leaf_count', 0)}. "
                "Explicitly mention the procurement risk from missing starting "
                "materials in the overall assessment. Missing starting materials: "
                + ", ".join(route_metadata.get("missing_leaves", []))
            )

        analysis_query = (
            f"Analyze the following reaction tree {route_id}:{rxn_str_tree}"
            f"{stock_context}"
        )
        response = analysis_model.invoke(
            [
                ("system", ANALYSIS_PROMPT),
                ("human", analysis_query),
            ]
        )

        rxn_id = 0
        rxn_str_tree_new = ""
        for node in rxn_str_tree.splitlines():
            children_match = re.search(r"Children: \[(.*?)\]", node)
            children = children_match.group(1) if children_match else ""
            if children:
                node_parts = node.split("SMILES")
                node_parts.insert(1, f"Reaction ID: {rxn_id}, SMILES")
                rxn_id += 1
                node = "".join(node_parts)
            rxn_str_tree_new += node + "\n"

        rxn_str_tree_re = re.sub(r"'([^']+)'", r"\1", rxn_str_tree_new)
        rxn_str_tree_re = rxn_str_tree_re.replace(
            "Node", "Compound"
        ).replace("Children", "Reactants")
        if rxn_str_tree_re.endswith("\n"):
            rxn_str_tree_re = rxn_str_tree_re[:-1] + "."

        custom_wrt(
            f"\n\n**Reaction route**\n```\n{rxn_str_tree_re}\n```\n"
        )
        custom_wrt(f"![{reaction_img_name}]({reaction_img_url})\n")
        custom_wrt(
            "[Open the route diagram]"
            f"({reaction_img_url})"
        )
        analysis_contents.append(response.content)

    custom_wrt("\n")
    return analysis_contents

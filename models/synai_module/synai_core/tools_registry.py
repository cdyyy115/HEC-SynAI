from __future__ import annotations

from typing import List

from langchain.tools import tool
from langchain_core.runnables import RunnableConfig


def create_tools(runtime, analysis_model) -> List:
    def plan_synthesis_route(target_molecule: str, config: RunnableConfig) -> str:
        """Plan synthetic routes for a target molecule and return the pickle path containing route data."""
        from .chemistry.route_planning import plan_synthesis_route_impl

        return plan_synthesis_route_impl(target_molecule, config, runtime)

    def analyze_synthesis_routes(rxn_pkl_path: str) -> List[str]:
        """Analyze retrosynthesis routes from the pickle path created by plan_synthesis_route."""
        from .chemistry.route_analysis import analyze_synthesis_routes_impl

        return analyze_synthesis_routes_impl(rxn_pkl_path, analysis_model)

    def retrieve_similar_reactions(query_route: str, reaction_ids: List[int], config: RunnableConfig):
        """Retrieve similar literature reactions for selected Reaction IDs in a route."""
        from .chemistry.reaction_retrieval import retrieve_similar_reactions_impl

        return retrieve_similar_reactions_impl(query_route, reaction_ids, config, runtime)

    def retrieve_analogue_routes(
        query_smiles: str,
        config: RunnableConfig,
        threshold: float = 0.6,
        top_k: int = 3,
    ) -> str:
        """Retrieve known synthetic routes of structurally similar compounds."""
        from .chemistry.analogue_routes import retrieve_analogue_routes_impl

        return retrieve_analogue_routes_impl(query_smiles, config, runtime, threshold, top_k)

    return [
        tool(plan_synthesis_route),
        tool(analyze_synthesis_routes),
        tool(retrieve_similar_reactions),
        tool(retrieve_analogue_routes),
    ]

"""Stock-aware MCTS retrosynthesis with ranked partial-route fallback."""

import json
import threading
from typing import Any, Dict, List, Tuple

from aizynthfinder.aizynthfinder import AiZynthFinder
from aizynthfinder.analysis.utils import RouteSelectionArguments
from directmultistep.utils.pre_process import filter_mol_nodes
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from synai_core.paths import DEFAULT_MCTS_CONFIG_PATH

try:
    from route_cluster import PathwayClusterer, ReactionPathway
except ImportError:
    from .route_cluster import PathwayClusterer, ReactionPathway


MCTS_CONFIG_PATH = str(DEFAULT_MCTS_CONFIG_PATH)
_FINDER = None
_FINDER_INIT_LOCK = threading.Lock()
_FINDER_RUN_LOCK = threading.Lock()

MAX_RETURNED_ROUTES = 6
MAX_ROUTE_STEPS = 8
MAX_ROUTE_SIMILARITY = 0.72

# Fixed profile selected by the 20-target offline benchmark.
BALANCED_MAX_TRANSFORMS = 6
BALANCED_ITERATION_LIMIT = 300
BALANCED_TIME_LIMIT = 180
INCOMPLETE_CANDIDATE_LIMIT = 10
MAX_PARTIAL_ROUTES = 6
MAX_PARTIAL_ROUTE_SIMILARITY = 0.85

PROTECTING_GROUP_SMARTS = [
    "CC(C)(C)OC(=O)N",
    "O=C(OCH2c1ccccc1)N",
    "O=C(OCC1c2ccccc2-c2ccccc21)N",
    "[Si](C)(C)C",
    "C1COC(C)O1",
    "COC(C)(C)",
]
PROTECTING_GROUP_PATTERNS = [
    Chem.MolFromSmarts(smarts) for smarts in PROTECTING_GROUP_SMARTS
]
STOCK_KEYS = ("in_stock", "is_in_stock", "stock", "is_solved")


def _get_finder() -> AiZynthFinder:
    global _FINDER
    if _FINDER is None:
        with _FINDER_INIT_LOCK:
            if _FINDER is None:
                _FINDER = AiZynthFinder(configfile=MCTS_CONFIG_PATH)
    return _FINDER


def _filter_mol_nodes_with_stock(route: Dict[str, Any]) -> Dict[str, Any]:
    filtered_route = filter_mol_nodes(route)

    def annotate_stock(
        source_node: Dict[str, Any], filtered_node: Dict[str, Any]
    ) -> None:
        for key in STOCK_KEYS:
            if key in source_node:
                filtered_node[key] = source_node[key]

        source_children = source_node.get("children")
        filtered_children = filtered_node.get("children") or []
        if not isinstance(source_children, list) or not source_children:
            return

        reaction_node = source_children[0]
        reaction_children = (
            reaction_node.get("children")
            if isinstance(reaction_node, dict)
            else None
        )
        if not isinstance(reaction_children, list):
            return

        for source_child, filtered_child in zip(
            reaction_children, filtered_children
        ):
            annotate_stock(source_child, filtered_child)

    annotate_stock(route, filtered_route)
    return filtered_route


def _strip_route_metadata(route: Dict[str, Any]) -> Dict[str, Any]:
    clean_route = {"smiles": route["smiles"]}
    children = route.get("children")
    if children:
        clean_route["children"] = [
            _strip_route_metadata(child) for child in children
        ]
    return clean_route


def _iter_nodes(route: Dict[str, Any]):
    yield route
    for child in route.get("children") or []:
        yield from _iter_nodes(child)


def _leaf_nodes(route: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [node for node in _iter_nodes(route) if not node.get("children")]


def _reaction_steps(
    route: Dict[str, Any],
) -> List[Tuple[str, List[str]]]:
    steps = []
    for node in _iter_nodes(route):
        children = node.get("children") or []
        if children:
            steps.append(
                (
                    node.get("smiles", ""),
                    [child.get("smiles", "") for child in children],
                )
            )
    return steps


def _max_depth(route: Dict[str, Any], depth: int = 0) -> int:
    children = route.get("children") or []
    if not children:
        return depth
    return max(_max_depth(child, depth + 1) for child in children)


def _canonical_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return ""
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def _mol_complexity(smiles: str) -> float:
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return 100.0
    return (
        Descriptors.HeavyAtomCount(mol)
        + 1.5 * rdMolDescriptors.CalcNumRings(mol)
        + 0.8 * rdMolDescriptors.CalcNumRotatableBonds(mol)
        + 2.0
        * len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    )


def _has_protecting_group(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return False
    return any(
        pattern is not None and mol.HasSubstructMatch(pattern)
        for pattern in PROTECTING_GROUP_PATTERNS
    )


def _node_in_stock(node: Dict[str, Any]) -> bool:
    for key in STOCK_KEYS:
        value = node.get(key)
        if value is True:
            return True
        if isinstance(value, str) and value.strip().lower() in {
            "true",
            "yes",
            "available",
        }:
            return True
    return False


def _route_is_solved(route: Dict[str, Any]) -> bool:
    leaves = _leaf_nodes(route)
    return bool(leaves) and all(_node_in_stock(node) for node in leaves)


def _stock_coverage(route: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize how many terminal starting materials are in stock."""
    leaves = _leaf_nodes(route)
    hit_leaves = [leaf for leaf in leaves if _node_in_stock(leaf)]
    missing_leaves = [leaf for leaf in leaves if not _node_in_stock(leaf)]
    leaf_count = len(leaves)
    hit_count = len(hit_leaves)
    return {
        "leaf_count": leaf_count,
        "stock_hit_count": hit_count,
        "stock_hit_rate": hit_count / leaf_count if leaf_count else 0.0,
        "missing_leaf_count": len(missing_leaves),
        "missing_leaves": list(
            dict.fromkeys(
                leaf.get("smiles", "")
                for leaf in missing_leaves
                if leaf.get("smiles")
            )
        ),
    }


def _route_similarity(
    route_a: Dict[str, Any], route_b: Dict[str, Any]
) -> float:
    mols_a = {
        _canonical_smiles(node.get("smiles", ""))
        for node in _iter_nodes(route_a)
    }
    mols_b = {
        _canonical_smiles(node.get("smiles", ""))
        for node in _iter_nodes(route_b)
    }
    mols_a.discard("")
    mols_b.discard("")
    if not mols_a or not mols_b:
        return 0.0
    mol_sim = len(mols_a & mols_b) / len(mols_a | mols_b)

    steps_a = {
        (
            _canonical_smiles(product),
            tuple(
                sorted(
                    _canonical_smiles(reactant)
                    for reactant in reactants
                )
            ),
        )
        for product, reactants in _reaction_steps(route_a)
    }
    steps_b = {
        (
            _canonical_smiles(product),
            tuple(
                sorted(
                    _canonical_smiles(reactant)
                    for reactant in reactants
                )
            ),
        )
        for product, reactants in _reaction_steps(route_b)
    }
    if not steps_a or not steps_b:
        return mol_sim
    step_sim = len(steps_a & steps_b) / len(steps_a | steps_b)
    return 0.65 * step_sim + 0.35 * mol_sim


def _score_route(route: Dict[str, Any]) -> Tuple[float, bool]:
    nodes = list(_iter_nodes(route))
    steps = _reaction_steps(route)
    leaf_nodes = _leaf_nodes(route)

    if not steps or not _route_is_solved(route):
        return -1000.0, False

    if any(not _canonical_smiles(node.get("smiles", "")) for node in nodes):
        return -1000.0, False

    invalid_steps = 0
    for product, reactants in steps:
        product_can = _canonical_smiles(product)
        reactant_cans = [
            _canonical_smiles(reactant) for reactant in reactants
        ]
        if (
            product_can in reactant_cans
            or len(set(reactant_cans)) < len(reactant_cans)
        ):
            invalid_steps += 1

    n_steps = len(steps)
    depth = _max_depth(route)
    branch_count = sum(
        1 for _, reactants in steps if len(reactants) > 1
    )
    leaf_complexity = sum(
        _mol_complexity(node.get("smiles", "")) for node in leaf_nodes
    ) / len(leaf_nodes)
    protecting_intermediates = sum(
        1
        for node in nodes[1:]
        if node.get("children")
        and _has_protecting_group(node.get("smiles", ""))
    )

    score = 100.0
    score -= 9.0 * n_steps
    score -= 4.0 * max(depth - 3, 0)
    score -= 28.0 * invalid_steps
    score -= 7.0 * protecting_intermediates
    score -= 0.45 * max(leaf_complexity - 18.0, 0)
    score += 12.0
    score += 2.5 * min(branch_count, 3)

    keep = invalid_steps == 0 and n_steps <= MAX_ROUTE_STEPS
    return score, keep


def _filter_rank_routes(
    routes: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], float]]:
    scored = []
    for route in routes:
        score, keep = _score_route(route)
        if keep:
            scored.append((route, score))

    if not scored:
        return []

    scored.sort(key=lambda item: item[1], reverse=True)
    selected = []
    for route, score in scored:
        if any(
            _route_similarity(route, kept_route) >= MAX_ROUTE_SIMILARITY
            for kept_route, _ in selected
        ):
            continue
        selected.append((route, score))
        if len(selected) >= max(
            MAX_RETURNED_ROUTES * 2, MAX_RETURNED_ROUTES
        ):
            break
    return selected


def _partial_candidate_sort_key(candidate: Dict[str, Any]) -> Tuple:
    """Prefer high stock coverage, then simpler and shorter routes."""
    return (
        candidate["stock_hit_rate"],
        candidate["stock_hit_count"],
        -candidate["missing_leaf_count"],
        -candidate["reaction_step_count"],
    )


def _select_partial_candidates(
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Rank partial routes and retain a useful, structurally diverse subset."""
    ranked = sorted(candidates, key=_partial_candidate_sort_key, reverse=True)
    selected = []
    for candidate in ranked:
        route = candidate["route"]
        if any(
            _route_similarity(route, kept["route"])
            >= MAX_PARTIAL_ROUTE_SIMILARITY
            for kept in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) >= MAX_PARTIAL_ROUTES:
            break
    return selected


def _run_search(
    finder: AiZynthFinder, target_smiles: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run one balanced search and retain strict or incomplete routes."""
    finder.target_smiles = target_smiles
    finder.tree_search(show_progress=True)
    finder.build_routes()

    solved_routes = []
    for route in finder.routes.dicts:
        route_dict = _filter_mol_nodes_with_stock(route)
        if _route_is_solved(route_dict):
            solved_routes.append(route_dict)
    if solved_routes:
        return solved_routes, []

    selection = RouteSelectionArguments(
        nmin=INCOMPLETE_CANDIDATE_LIMIT,
        nmax=INCOMPLETE_CANDIDATE_LIMIT,
        return_all=False,
    )
    finder.build_routes(selection=selection)
    incomplete_candidates = []
    seen = set()
    for raw_route in finder.routes.dicts:
        route = _filter_mol_nodes_with_stock(raw_route)
        coverage = _stock_coverage(route)
        missing_leaves = coverage["missing_leaves"]
        if not missing_leaves:
            continue
        clean_route = _strip_route_metadata(route)
        signature = json.dumps(clean_route, sort_keys=True)
        if signature in seen:
            continue
        seen.add(signature)
        incomplete_candidates.append(
            {
                "route": clean_route,
                "missing_leaves": missing_leaves,
                "reaction_step_count": len(_reaction_steps(route)),
                "leaf_count": coverage["leaf_count"],
                "stock_hit_count": coverage["stock_hit_count"],
                "stock_hit_rate": coverage["stock_hit_rate"],
                "missing_leaf_count": coverage["missing_leaf_count"],
            }
        )
    incomplete_candidates.sort(
        key=_partial_candidate_sort_key, reverse=True
    )
    return [], incomplete_candidates


def _serialize_ranked_paths(
    ranked_paths: List[Tuple[Dict[str, Any], float]],
) -> List[str]:
    if not ranked_paths:
        return []

    paths_dict = [path for path, _ in ranked_paths]
    if len(paths_dict) <= 1:
        return [json.dumps(_strip_route_metadata(path)) for path in paths_dict]

    route_scores = {
        f"Route_{index}": score
        for index, (_, score) in enumerate(ranked_paths, 1)
    }
    paths_obj = [
        ReactionPathway(path_dict, f"Route_{index}")
        for index, path_dict in enumerate(paths_dict, 1)
    ]
    clusterer = PathwayClusterer(paths_obj, route_scores=route_scores)
    clusterer.calculate_similarity(method="combined")
    clusterer.cluster(
        n_clusters=min(MAX_RETURNED_ROUTES, len(paths_obj)),
        method="hierarchical",
    )
    representative_paths = clusterer.get_representative_pathways()
    representative_paths.sort(
        key=lambda path: route_scores.get(path.id, float("-inf")),
        reverse=True,
    )
    return [
        json.dumps(_strip_route_metadata(path.pathway_dict))
        for path in representative_paths[:MAX_RETURNED_ROUTES]
    ]


def mcts_retrosynthesis_hybrid_search(
    target_smiles: str,
    stock: str = "full",
) -> Dict[str, Any]:
    """Return strict routes, or partial candidates when no route is solved."""
    with _FINDER_RUN_LOCK:
        finder = _get_finder()
        finder.stock.select(stock)
        finder.expansion_policy.select("uspto")
        finder.filter_policy.select("uspto")

        search_config = finder.config.search
        original_limits = (
            search_config.max_transforms,
            search_config.iteration_limit,
            search_config.time_limit,
            search_config.return_first,
        )
        try:
            search_config.max_transforms = BALANCED_MAX_TRANSFORMS
            search_config.iteration_limit = BALANCED_ITERATION_LIMIT
            search_config.time_limit = BALANCED_TIME_LIMIT
            search_config.return_first = False
            solved_routes, incomplete = _run_search(finder, target_smiles)
            ranked_paths = _filter_rank_routes(solved_routes)
            routes = _serialize_ranked_paths(ranked_paths)
            stats = dict(getattr(finder, "search_stats", {}) or {})
        finally:
            (
                search_config.max_transforms,
                search_config.iteration_limit,
                search_config.time_limit,
                search_config.return_first,
            ) = original_limits

    partial_candidates = _select_partial_candidates(incomplete)
    missing_leaves = list(
        dict.fromkeys(
            leaf
            for candidate in partial_candidates
            for leaf in candidate["missing_leaves"]
        )
    )
    return {
        "routes": routes,
        "incomplete_candidates": incomplete,
        "partial_candidates": partial_candidates,
        "missing_leaves": missing_leaves,
        "search_stats": stats,
        "profile": {
            "max_transforms": BALANCED_MAX_TRANSFORMS,
            "iteration_limit": BALANCED_ITERATION_LIMIT,
            "time_limit": BALANCED_TIME_LIMIT,
        },
    }


def mcts_retrosynthesis_route_generator(
    target_smiles: str,
    stock: str = "full",
) -> List[str]:
    """Backward-compatible strict route generator."""
    return mcts_retrosynthesis_hybrid_search(target_smiles, stock)["routes"]

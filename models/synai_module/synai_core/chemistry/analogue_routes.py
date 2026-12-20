from __future__ import annotations

import threading

from langgraph.config import get_stream_writer

from synai_core.config import ensure_legacy_import_path
from synai_core.session import result_url, session_id_from_config, session_output_dir

ensure_legacy_import_path()
from tools.cpd_path_retrieval.route_retrieval import (
    FingerprintManager,
    ParallelSimilarityCalculator,
    RouteDataLoader,
    RouteRetrievalEngine,
)
from tools.cpd_path_retrieval.visualize import visualize_results


DEFAULT_ANALOGUE_THRESHOLD = 0.60
_CACHE_LOCK = threading.Lock()
_CACHE_KEY = None
_CACHE_COMPONENTS = None


def _get_cached_components(settings):
    global _CACHE_KEY, _CACHE_COMPONENTS
    cache_key = (
        str(settings.analogue_db_path),
        str(settings.analogue_fp_cache),
    )
    if _CACHE_COMPONENTS is None or _CACHE_KEY != cache_key:
        with _CACHE_LOCK:
            if _CACHE_COMPONENTS is None or _CACHE_KEY != cache_key:
                loader = RouteDataLoader(settings.analogue_db_path)
                loader.load()
                fp_manager = FingerprintManager(
                    cache_path=settings.analogue_fp_cache
                )
                fp_manager.load_or_build(loader.get_all_target_smiles())
                sim_calc = ParallelSimilarityCalculator(
                    n_workers=settings.analogue_max_workers
                )
                _CACHE_KEY = cache_key
                _CACHE_COMPONENTS = (loader, fp_manager, sim_calc)
    return _CACHE_COMPONENTS


def search_analogue_routes(
    query_smiles: str,
    runtime,
    threshold: float = DEFAULT_ANALOGUE_THRESHOLD,
    top_k: int = 3,
    exclude_exact: bool = True,
):
    """Return quality-filtered analogue routes without producing UI output."""
    loader, fp_manager, sim_calc = _get_cached_components(runtime.settings)
    engine = RouteRetrievalEngine(
        loader,
        fp_manager,
        sim_calc,
        threshold=threshold,
        top_k=top_k,
        exclude_exact=exclude_exact,
    )
    return engine.search(query_smiles)


def retrieve_analogue_routes_impl(
    query_smiles: str,
    config,
    runtime,
    threshold: float = DEFAULT_ANALOGUE_THRESHOLD,
    top_k: int = 3,
) -> str:
    session_id = session_id_from_config(config)
    custom_wrt = get_stream_writer()
    output_dir = session_output_dir(runtime.settings, session_id)
    settings = runtime.settings

    if not settings.analogue_db_path.exists():
        custom_wrt(f"\nError: analogue route database not found: {settings.analogue_db_path}\n")
        return "Error: database not found"

    custom_wrt(f"\n`Step1:` Searching for structurally similar compound routes to `{query_smiles}` ...\n")
    custom_wrt("`Step2:` This may take 30-60 seconds, please wait ...\n")

    with settings.route_semaphore:
        try:
            results = search_analogue_routes(
                query_smiles,
                runtime,
                threshold=threshold,
                top_k=top_k,
                exclude_exact=True,
            )
            if not results:
                custom_wrt(f"\nNo analogue routes found with similarity greater than {threshold}.\n")
                return "No results"

            custom_wrt(f"`Step3:` Found {len(results)} analogues, generating visualizations ...\n")
            vis_paths = visualize_results(
                query_smiles=query_smiles,
                results=results,
                output_dir=output_dir,
                theme="light",
            )

            custom_wrt("\n**Query Molecule:**\n")
            custom_wrt(f"![Query_Mol]({result_url(settings, session_id, 'query_mol.png')})\n")

            for idx, (res, vis_path) in enumerate(zip(results, vis_paths), 1):
                custom_wrt(f"\n**Analogue {idx}:**\n")
                custom_wrt(f"- SMILES: `{res['smiles']}`\n")
                custom_wrt(f"- Similarity: {res['similarity']}\n")
                if res.get("scaffold_similarity") is not None:
                    custom_wrt(
                        f"- Scaffold Similarity: {res['scaffold_similarity']}\n"
                    )
                custom_wrt(f"- Match Type: {res['match_type']}\n")
                custom_wrt(f"![Analogue_{idx}_Route]({result_url(settings, session_id, vis_path.name)})\n")

        except Exception as exc:
            custom_wrt(f"\nError: analogue route retrieval failed - {exc}\n")
            return f"Error: {exc}"

    return "Done"

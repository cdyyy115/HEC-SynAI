import ast
from typing import Optional, Set, List, Union
from directmultistep.generate import generate_routes
import json
from synai_core.paths import DEFAULT_T5_MODEL_ROOT
try:
    from route_cluster import ReactionPathway, PathwayClusterer
except ImportError:
    from .route_cluster import ReactionPathway, PathwayClusterer


def t5_retrosynthesis_route_generator(
    target_smiles: str,
    n_steps: Optional[int] = None,
    starting_material: Optional[str] = None,
    model_name: str = "t5_small",
    beam_size: int = 25
) -> List[str]:

    ckpt_path = DEFAULT_T5_MODEL_ROOT
    config_path = ckpt_path / "vocab.yaml"
    
    try:
        paths = generate_routes(
            target_smiles,
            n_steps=n_steps,
            starting_material=starting_material,
            model=model_name,
            beam_size=beam_size,
            commercial_stock=None,
            config_path=config_path,
            ckpt_dir=ckpt_path
        )
    except KeyError as e:
        paths, rep_paths = [], []
    
    if paths:
        paths_dict = [ast.literal_eval(path_str) for path_str in paths]
        paths_obj = []
        for i, path_dict in enumerate(paths_dict, 1):
            path_obj = ReactionPathway(path_dict, f"Route_{i}")
            paths_obj.append(path_obj)
        clusterer = PathwayClusterer(paths_obj)
        clusterer.calculate_similarity(method='combined')
        clusterer.cluster(n_clusters=4, method='hierarchical')
        rep_paths_obj = clusterer.get_representative_pathways()
        rep_paths = [json.dumps(rep_path_obj.pathway_dict) for rep_path_obj in rep_paths_obj]
    else:
        rep_paths = []
    return rep_paths

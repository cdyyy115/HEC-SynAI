"""Search for analogue routes or similar literature reactions."""
import argparse
import ast
import json
from pathlib import Path

from synai_core.config import load_settings


def print_results(results: list):
    if not results:
        print("\n" + "="*60)
        print("No routes found for similar compounds.")
        print("="*60)
        return
    
    print("\n" + "="*60)
    print(f"Analogues found: {len(results)}")
    print("="*60)
    
    for i, res in enumerate(results, 1):
        print(f"\n[{i}] Analogue details")
        print(f"    SMILES: {res['smiles']}")
        print(f"    Similarity: {res['similarity']}")
        print(f"    Match type: {res['match_type']}")
        print(f"    Reaction route:")
        
        try:
            path_dict = ast.literal_eval(res['route']['path_string'])
            _print_route_tree(path_dict, indent=8)
        except Exception:
            path_str = res['route']['path_string']
            print(f"        {path_str[:200]}...")


def _print_route_tree(node: dict, indent: int = 0):
    prefix = " " * indent
    smiles = node.get('smiles', 'N/A')
    print(f"{prefix}- {smiles}")
    
    children = node.get('children', [])
    for child in children:
        _print_route_tree(child, indent + 4)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python run.py --task retrieval',
        description='Find analogue routes by SMILES or literature reactions by reaction SMILES.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  %(prog)s --smiles "COc1ccccc1C(=O)O"
  %(prog)s --smiles "COc1ccccc1C(=O)O" -t 0.6 -k 5
  %(prog)s --smiles "CC(C)Cc1ccc(C(C)C(=O)O)cc1" --threshold 0.4 --topk 10
        '''
    )
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument('--smiles', help='Target molecule for analogue route search')
    query.add_argument('--reaction', help='Quoted reaction SMILES for literature retrieval')
    parser.add_argument('--reaction-db', type=Path, help='Reaction database path for --reaction')
    parser.add_argument('-t', '--threshold', type=float, default=0.5,
                       help='Minimum similarity (default: 0.5)')
    parser.add_argument('-k', '--topk', type=int, default=3,
                       help='Maximum number of results (default: 3)')
    parser.add_argument('--data', type=Path,
                       help='Path to the route database (default: paroutes_20260324.pkl)')
    parser.add_argument('--fp-cache', type=Path,
                       help='Path to the fingerprint cache (default: fingerprints.npy)')
    parser.add_argument('--workers', type=int, default=-1,
                       help='Worker count (default: -1 for all CPU cores)')
    parser.add_argument('--vis', action='store_true',
                       help='Generate molecular and route diagrams')
    parser.add_argument('-o', '--output-dir', default='./vis_results',
                       help='Directory for diagrams (default: ./vis_results)')
    parser.add_argument('--theme', default='light', choices=['light', 'dark'],
                       help='SVG theme (default: light)')
    
    args = parser.parse_args(argv)
    settings = load_settings()
    if args.reaction is not None:
        if args.vis or args.data or args.fp_cache:
            parser.error('--vis, --data and --fp-cache apply to analogue routes only')
        from tools.rxn_retrieval import retrieve_reactions
        database = args.reaction_db or settings.rxn_db_path
        if not database.exists():
            raise FileNotFoundError(database)
        hits = retrieve_reactions([args.reaction], database)
        print(json.dumps(hits, indent=2, ensure_ascii=False, default=str))
        return 0

    if args.reaction_db:
        parser.error('--reaction-db requires --reaction')
    if args.topk < 1 or not 0 <= args.threshold <= 1:
        parser.error('Use a positive --topk and a --threshold in [0, 1]')
    from tools.cpd_path_retrieval.route_retrieval import (
        FingerprintManager, ParallelSimilarityCalculator, RouteDataLoader, RouteRetrievalEngine,
    )
    args.data = args.data or settings.analogue_db_path
    args.fp_cache = args.fp_cache or settings.analogue_fp_cache
    
    print("="*60)
    print("Analogue route search")
    print("="*60)
    print(f"\nQuery SMILES: {args.smiles}")
    print(f"Similarity threshold: {args.threshold}")
    print(f"Maximum results: {args.topk}")
    print()
    
    try:
        loader = RouteDataLoader(args.data)
        loader.load()
        
        fp_manager = FingerprintManager(cache_path=args.fp_cache)
        fp_manager.load_or_build(loader.get_all_target_smiles())
        
        sim_calc = ParallelSimilarityCalculator(n_workers=args.workers)
        engine = RouteRetrievalEngine(
            loader, fp_manager, sim_calc, 
            threshold=args.threshold, top_k=args.topk
        )
        
        results = engine.search(args.smiles)
        
        print_results(results)
        
        if args.vis and results:
            from tools.cpd_path_retrieval.visualize import visualize_results
            print("\nGenerating diagrams...")
            vis_paths = visualize_results(
                query_smiles=args.smiles,
                results=results,
                output_dir=args.output_dir,
                theme=args.theme,
            )
            print(f"\nDiagrams saved to {Path(args.output_dir).resolve()}")
            print(f"  - Query molecule: query_mol.png")
            for p in vis_paths:
                print(f"  - {p.name}")
        
    except FileNotFoundError as e:
        print(f"\nFile not found: {e}")
        return 1
    except Exception as e:
        print(f"\nError: {e}")
        return 1
    
    return 0

import ast
import os
import pickle
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from rdkit import Chem
from rdkit.Chem import DataStructs
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect
from rdkit.Chem.Scaffolds import MurckoScaffold


@dataclass
class SimilarityResult:
    smiles: str
    similarity: float
    route: Dict
    match_type: str


class RouteDataLoader:
    def __init__(self, pkl_path: str):
        self.pkl_path = pkl_path
        self.routes = []
        self.smiles_to_routes = {}
        
    def load(self):
        print(f"Loading routes from {self.pkl_path}")
        with open(self.pkl_path, 'rb') as f:
            self.routes = pickle.load(f)
        print(f"Routes loaded: {len(self.routes)}")
        self._build_index()
        print(f"Product and intermediate structures indexed: {len(self.smiles_to_routes)}")
        
    def _build_index(self):
        for idx, route in enumerate(self.routes):
            for smi in route.get('product', []):
                if smi not in self.smiles_to_routes:
                    self.smiles_to_routes[smi] = {'index': idx, 'type': 'product'}
            for smi in route.get('intermediate', []):
                if smi not in self.smiles_to_routes:
                    self.smiles_to_routes[smi] = {'index': idx, 'type': 'intermediate'}

    @staticmethod
    def _canonical(smiles: str) -> str:
        mol = Chem.MolFromSmiles(smiles or "")
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else ""

    @classmethod
    def _find_subroute(cls, route: Dict, query_smiles: str):
        if cls._canonical(route.get("smiles", "")) == cls._canonical(query_smiles):
            return route
        for child in route.get("children") or []:
            found = cls._find_subroute(child, query_smiles)
            if found:
                return found
        return None
    
    def get_all_target_smiles(self) -> List[str]:
        return list(self.smiles_to_routes.keys())
    
    def get_route_by_smiles(self, smiles: str) -> Dict:
        info = self.smiles_to_routes.get(smiles)
        if info:
            route = self.routes[info['index']]
            try:
                route_tree = ast.literal_eval(route.get("path_string", ""))
            except (ValueError, SyntaxError, TypeError):
                return None
            subroute = self._find_subroute(route_tree, smiles)
            if not subroute or not subroute.get("children"):
                return None
            return {
                **route,
                "path_string": repr(subroute),
                'match_type': info['type'],
            }
        return None


class FingerprintManager:
    def __init__(self, cache_path: str = 'fingerprints.npy', 
                 radius: int = 2, n_bits: int = 2048):
        self.cache_path = cache_path
        self.radius = radius
        self.n_bits = n_bits
        self.fp_cache = {}  # {smiles: fingerprint}
        
    def load_or_build(self, smiles_list: List[str]) -> Dict[str, np.ndarray]:
        if os.path.exists(self.cache_path):
            print(f"Loading cached fingerprints from {self.cache_path}")
            self._load_from_cache(smiles_list)
        else:
            print("Fingerprint cache not found. Computing fingerprints...")
            self._build_and_save(smiles_list)
        return self.fp_cache
    
    def _load_from_cache(self, smiles_list: List[str]):
        data = np.load(self.cache_path, allow_pickle=True).item()
        valid_count = 0
        for smi in smiles_list:
            if smi in data:
                self.fp_cache[smi] = data[smi]
                valid_count += 1
        print(f"Fingerprints loaded: {valid_count}")
    
    def _build_and_save(self, smiles_list: List[str]):
        valid_count = 0
        invalid_count = 0
        
        for i, smi in enumerate(smiles_list):
            fp = self._calc_fingerprint(smi)
            if fp is not None:
                self.fp_cache[smi] = fp
                valid_count += 1
            else:
                invalid_count += 1
            
            if (i + 1) % 1000 == 0:
                print(f"Processed {i + 1}/{len(smiles_list)} structures...")
        
        print(f"Fingerprint calculation complete. Valid: {valid_count}. Invalid: {invalid_count}.")
        
        np.save(self.cache_path, self.fp_cache)
        print(f"Fingerprints saved to {self.cache_path}")
    
    def _calc_fingerprint(self, smiles: str):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return GetMorganFingerprintAsBitVect(mol, self.radius, nBits=self.n_bits)
        except Exception:
            return None
    
    def calc_query_fingerprint(self, smiles: str):
        return self._calc_fingerprint(smiles)


class ParallelSimilarityCalculator:
    def __init__(self, n_workers: int = -1):
        self.n_workers = n_workers
    
    def calculate_similarities(self, query_fp, fp_cache: Dict[str, np.ndarray], 
                               threshold: float = 0.6) -> List[Tuple[str, float]]:
        smiles_list = list(fp_cache)
        fp_list = [fp_cache[smi] for smi in smiles_list]
        scores = DataStructs.BulkTanimotoSimilarity(query_fp, fp_list)
        results = [
            (smiles, float(score))
            for smiles, score in zip(smiles_list, scores)
            if score >= threshold
        ]
        print(f"Structures meeting the similarity threshold: {len(results)}")
        return results
    
    @staticmethod
    def _calc_batch_similarity(args) -> List[Tuple[str, float]]:
        query_fp, fp_batch, smiles_batch, threshold = args
        results = []
        for smi, fp in zip(smiles_batch, fp_batch):
            sim = DataStructs.TanimotoSimilarity(query_fp, fp)
            if sim >= threshold:
                results.append((smi, sim))
        return results


class RouteRetrievalEngine:
    def __init__(self, data_loader: RouteDataLoader, 
                 fp_manager: FingerprintManager,
                 sim_calculator: ParallelSimilarityCalculator,
                 threshold: float = 0.6, top_k: int = 3,
                 exclude_exact: bool = True):
        self.data_loader = data_loader
        self.fp_manager = fp_manager
        self.sim_calculator = sim_calculator
        self.threshold = threshold
        self.top_k = top_k
        self.exclude_exact = exclude_exact

    @staticmethod
    def _scaffold_similarity(query_smiles: str, matched_smiles: str):
        query_mol = Chem.MolFromSmiles(query_smiles)
        matched_mol = Chem.MolFromSmiles(matched_smiles)
        if query_mol is None or matched_mol is None:
            return None
        query_scaffold = MurckoScaffold.GetScaffoldForMol(query_mol)
        matched_scaffold = MurckoScaffold.GetScaffoldForMol(matched_mol)
        if query_scaffold.GetNumAtoms() == 0 or matched_scaffold.GetNumAtoms() == 0:
            return None
        query_fp = GetMorganFingerprintAsBitVect(query_scaffold, 2, nBits=2048)
        matched_fp = GetMorganFingerprintAsBitVect(matched_scaffold, 2, nBits=2048)
        return round(DataStructs.TanimotoSimilarity(query_fp, matched_fp), 4)
    
    def search(self, query_smiles: str) -> List[Dict]:
        query_fp = self.fp_manager.calc_query_fingerprint(query_smiles)
        if query_fp is None:
            print(f"Error: Could not parse query SMILES: {query_smiles}")
            return []
        
        similarities = self.sim_calculator.calculate_similarities(
            query_fp, self.fp_manager.fp_cache, self.threshold
        )
        
        if not similarities:
            return []
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        results = []
        for smi, sim in similarities:
            if self.exclude_exact and sim >= 0.999999:
                continue
            route_info = self.data_loader.get_route_by_smiles(smi)
            if route_info:
                results.append({
                    'smiles': smi,
                    'similarity': round(sim, 4),
                    'scaffold_similarity': self._scaffold_similarity(
                        query_smiles, smi
                    ),
                    'route': route_info,
                    'match_type': route_info.get('match_type', 'unknown')
                })
            if len(results) >= self.top_k:
                break
        
        return results

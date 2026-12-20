import json
import numpy as np
from typing import Dict, List, Any, Tuple, Set, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, pairwise_distances
from sklearn.decomposition import PCA
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from rdkit import RDLogger
from collections.abc import Iterator
from typing import cast
from tqdm import tqdm
from directmultistep.utils.pre_process import generate_permutations
from pathlib import Path

PathReacType = tuple[str, list[str]]
BeamProcessedType = list[PathReacType]
PathsProcessedType = list[BeamProcessedType]
RDLogger.DisableLog('rdApp.*')


@dataclass
class ReactionNode:
    smiles: str
    children: List['ReactionNode'] = field(default_factory=list)
    depth: int = 0
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any], depth: int = 0) -> 'ReactionNode':
        node = cls(smiles=data['smiles'], depth=depth)
        if 'children' in data and data['children']:
            for child_data in data['children']:
                child_node = cls.from_dict(child_data, depth + 1)
                node.children.append(child_node)
        return node
    
    def get_all_molecules(self) -> List[str]:
        molecules = [self.smiles]
        for child in self.children:
            molecules.extend(child.get_all_molecules())
        return molecules
    
    def get_reaction_steps(self) -> List[Tuple[str, List[str]]]:
        steps = []
        if self.children:
            reactants = [child.smiles for child in self.children]
            steps.append((self.smiles, reactants))
            for child in self.children:
                steps.extend(child.get_reaction_steps())
        return steps
    
    def get_tree_structure(self) -> Dict[str, Any]:
        structure = {
            'smiles': self.smiles,
            'depth': self.depth,
            'n_children': len(self.children)
        }
        if self.children:
            structure['children'] = [child.get_tree_structure() for child in self.children]
        return structure
class ReactionPathway:
    def __init__(self, pathway_dict: Dict[str, Any], pathway_id: str = None):
        self.id = pathway_id or f"pathway_{id(self)}"
        self.pathway_dict = pathway_dict
        self.root = ReactionNode.from_dict(pathway_dict)
        self.molecules = self.root.get_all_molecules()
        self.unique_molecules = list(set(self.molecules))
        self.reaction_steps = self.root.get_reaction_steps()
        self._fingerprint = None
        
    def get_molecular_fingerprint(self, radius: int = 2, nbits: int = 2048) -> np.ndarray:
        if self._fingerprint is not None:
            return self._fingerprint
            
        combined_fp = np.zeros(nbits)
        
        for smiles in self.unique_molecules:
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nbits)
                arr = np.zeros(nbits)
                DataStructs.ConvertToNumpyArray(fp, arr)
                combined_fp += arr
                
        if np.sum(combined_fp) > 0:
            combined_fp = combined_fp / np.sum(combined_fp)
            
        self._fingerprint = combined_fp
        return combined_fp
    
    def get_pathway_features(self) -> Dict[str, Any]:
        return {
            'n_molecules': len(self.molecules),
            'n_unique_molecules': len(self.unique_molecules),
            'n_reaction_steps': len(self.reaction_steps),
            'max_depth': self._get_max_depth(self.root),
            'n_branches': self._count_branches(self.root)
        }
    
    def _get_max_depth(self, node: ReactionNode) -> int:
        if not node.children:
            return node.depth
        return max(self._get_max_depth(child) for child in node.children)
    
    def _count_branches(self, node: ReactionNode) -> int:
        count = 1 if len(node.children) > 1 else 0
        for child in node.children:
            count += self._count_branches(child)
        return count
class PathwayClusterer:
    def __init__(self, pathways: List[ReactionPathway], route_scores: Optional[Dict[str, float]] = None):
        self.pathways = pathways
        self.n_pathways = len(pathways)
        self.route_scores = route_scores or {}
        self._similarity_matrix = None
        self._distance_matrix = None
        self.cluster_labels = None
        self.cluster_method = None
        
        self.cluster_centers = []
        self.cluster_center_indices = []
        self.cluster_medoids = {}
        
    def calculate_similarity(self, method: str = 'combined') -> np.ndarray:
        n = self.n_pathways
        similarity = np.zeros((n, n))
        
        if method == 'fingerprint':
            fps = [p.get_molecular_fingerprint() for p in self.pathways]
            for i in range(n):
                for j in range(i, n):
                    sim = np.dot(fps[i], fps[j]) / (np.linalg.norm(fps[i]) * np.linalg.norm(fps[j]) + 1e-10)
                    similarity[i, j] = similarity[j, i] = sim
                    
        elif method == 'jaccard':
            for i in range(n):
                for j in range(i, n):
                    set1 = set(self.pathways[i].unique_molecules)
                    set2 = set(self.pathways[j].unique_molecules)
                    if len(set1 | set2) > 0:
                        sim = len(set1 & set2) / len(set1 | set2)
                    else:
                        sim = 0
                    similarity[i, j] = similarity[j, i] = sim
                    
        elif method == 'structural':
            features = [p.get_pathway_features() for p in self.pathways]
            feature_matrix = np.array([
                [f['n_unique_molecules'], f['n_reaction_steps'], f['max_depth'], f['n_branches']]
                for f in features
            ])
            feature_matrix = (feature_matrix - feature_matrix.mean(axis=0)) / (feature_matrix.std(axis=0) + 1e-10)
            
            for i in range(n):
                for j in range(i, n):
                    dist = np.linalg.norm(feature_matrix[i] - feature_matrix[j])
                    sim = 1 / (1 + dist)
                    similarity[i, j] = similarity[j, i] = sim
                    
        elif method == 'combined':
            sim_fp = self.calculate_similarity('fingerprint')
            sim_jaccard = self.calculate_similarity('jaccard')
            sim_struct = self.calculate_similarity('structural')
            
            similarity = 0.5 * sim_fp + 0.3 * sim_jaccard + 0.2 * sim_struct
            
        else:
            raise ValueError(f"Unknown similarity method: {method}")
            
        np.fill_diagonal(similarity, 1.0)
        self._similarity_matrix = similarity
        return similarity
    
    def get_distance_matrix(self) -> np.ndarray:
        if self._distance_matrix is None:
            if self._similarity_matrix is None:
                self.calculate_similarity()
            self._distance_matrix = 1.0 - self._similarity_matrix
        return self._distance_matrix
    
    def cluster(self, n_clusters: int = None, method: str = 'hierarchical', **kwargs) -> np.ndarray:
        distance_matrix = self.get_distance_matrix()

        if n_clusters > self.n_pathways:
            n_clusters = self.n_pathways
        
        if n_clusters is None and method != 'dbscan':
            n_clusters = self._find_optimal_clusters(distance_matrix, max_k=min(10, self.n_pathways-1))
            print(f"Automatically selected cluster count: {n_clusters}")
        
        if method == 'hierarchical':
            clustering = AgglomerativeClustering(
                n_clusters=n_clusters,
                metric='precomputed',
                linkage=kwargs.get('linkage', 'average')
            )
            self.cluster_labels = clustering.fit_predict(distance_matrix)
            
        elif method == 'dbscan':
            eps = kwargs.get('eps', 0.3)
            min_samples = kwargs.get('min_samples', 2)
            clustering = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
            self.cluster_labels = clustering.fit_predict(distance_matrix)
            n_clusters = len(set(self.cluster_labels)) - (1 if -1 in self.cluster_labels else 0)
            print(f"DBSCAN clusters found: {n_clusters}")
            
        else:
            raise ValueError(f"Unknown clustering method: {method}")
        
        self.cluster_method = method
        
        self._calculate_cluster_centers()
        
        return self.cluster_labels
    
    def _calculate_cluster_centers(self):
        if self.cluster_labels is None:
            raise ValueError("Run cluster() first.")
        
        self.cluster_centers = []
        self.cluster_center_indices = []
        self.cluster_medoids = {}
        
        unique_labels = set(self.cluster_labels)
        if -1 in unique_labels:
            unique_labels.remove(-1)
        
        distance_matrix = self.get_distance_matrix()
        
        for cluster_id in sorted(unique_labels):
            cluster_indices = np.where(self.cluster_labels == cluster_id)[0]
            
            if len(cluster_indices) == 0:
                continue
            
            if len(cluster_indices) == 1:
                center_idx = cluster_indices[0]
            else:
                cluster_distances = distance_matrix[np.ix_(cluster_indices, cluster_indices)]
                sum_distances = np.sum(cluster_distances, axis=1)
                medoid_idx_in_cluster = np.argmin(sum_distances)
                center_idx = cluster_indices[medoid_idx_in_cluster]
            
            center_pathway = self.pathways[center_idx]
            self.cluster_centers.append(center_pathway.id)
            self.cluster_center_indices.append(center_idx)
            
            self.cluster_medoids[cluster_id] = {
                'pathway_id': center_pathway.id,
                'pathway_index': int(center_idx),
                'cluster_size': len(cluster_indices),
                'avg_distance_to_cluster': float(np.mean(distance_matrix[center_idx, cluster_indices])),
                'max_distance_to_cluster': float(np.max(distance_matrix[center_idx, cluster_indices])),
                'cluster_members': [self.pathways[i].id for i in cluster_indices]
            }
        
    
    def get_cluster_center_pathways(self) -> List[ReactionPathway]:
        if not self.cluster_center_indices:
            raise ValueError("Run cluster() first.")
        
        return [self.pathways[idx] for idx in self.cluster_center_indices]
    
    def get_cluster_center_details(self, cluster_id: Optional[int] = None) -> Dict[str, Any]:
        if not self.cluster_medoids:
            raise ValueError("Run cluster() first.")
        
        if cluster_id is not None:
            if cluster_id not in self.cluster_medoids:
                raise ValueError(f"Cluster {cluster_id} does not exist.")
            return self.cluster_medoids[cluster_id]
        
        return self.cluster_medoids
    
    def _find_optimal_clusters(self, distance_matrix: np.ndarray, max_k: int = 10) -> int:
        scores = []
        K = range(2, min(max_k + 1, len(self.pathways)))
        
        for k in K:
            clustering = AgglomerativeClustering(
                n_clusters=k,
                metric='precomputed',
                linkage='average'
            )
            labels = clustering.fit_predict(distance_matrix)
            score = silhouette_score(distance_matrix, labels, metric='precomputed')
            scores.append(score)
        
        if scores:
            best_k = list(K)[np.argmax(scores)]
            return best_k
        return 2
    
    def get_cluster_summary(self) -> Dict[int, Dict[str, Any]]:
        if self.cluster_labels is None:
            raise ValueError("Run cluster() first.")
        
        summary = defaultdict(lambda: {'pathways': [], 'features': {}})
        
        for pathway, label in zip(self.pathways, self.cluster_labels):
            if label != -1:
                summary[label]['pathways'].append(pathway.id)
                
        for cluster_id in summary:
            cluster_pathways = [p for p, l in zip(self.pathways, self.cluster_labels) if l == cluster_id]
            
            all_molecules = [mol for p in cluster_pathways for mol in p.unique_molecules]
            molecule_counts = defaultdict(int)
            for mol in all_molecules:
                molecule_counts[mol] += 1
            
            common_molecules = [mol for mol, count in molecule_counts.items() 
                               if count >= len(cluster_pathways) * 0.5]
            
            summary[cluster_id]['n_pathways'] = len(cluster_pathways)
            summary[cluster_id]['common_molecules'] = common_molecules
            summary[cluster_id]['avg_n_steps'] = np.mean([len(p.reaction_steps) for p in cluster_pathways])
            
            if cluster_id in self.cluster_medoids:
                summary[cluster_id]['center_pathway'] = self.cluster_medoids[cluster_id]['pathway_id']
                summary[cluster_id]['center_info'] = {
                    'avg_distance': self.cluster_medoids[cluster_id]['avg_distance_to_cluster'],
                    'max_distance': self.cluster_medoids[cluster_id]['max_distance_to_cluster']
                }
            
        return dict(summary)
    
    def visualize_clusters(self, save_path: str = None, highlight_centers: bool = True):
        if self.cluster_labels is None:
            raise ValueError("Run cluster() first.")
        
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        similarity_matrix = self._similarity_matrix
        sns.heatmap(similarity_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   xticklabels=[p.id for p in self.pathways],
                   yticklabels=[p.id for p in self.pathways],
                   ax=axes[0])
        axes[0].set_title('Route similarity matrix')
        
        if self.n_pathways > 2:
            fps = np.array([p.get_molecular_fingerprint() for p in self.pathways])
            pca = PCA(n_components=2)
            coords = pca.fit_transform(fps)
            
            scatter = axes[1].scatter(coords[:, 0], coords[:, 1], 
                                     c=self.cluster_labels, cmap='viridis', 
                                     s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
            
            if highlight_centers and self.cluster_center_indices:
                center_coords = coords[self.cluster_center_indices]
                axes[1].scatter(center_coords[:, 0], center_coords[:, 1], 
                              c='red', s=300, marker='*', 
                              edgecolors='black', linewidth=2,
                              label='Cluster medoids', zorder=5)
            
            for i, pathway in enumerate(self.pathways):
                axes[1].annotate(pathway.id, (coords[i, 0], coords[i, 1]), 
                               xytext=(5, 5), textcoords='offset points', fontsize=8)
            
            axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
            axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
            axes[1].set_title('Route clusters in PCA space')
            axes[1].legend()
            plt.colorbar(scatter, ax=axes[1])
        
        if self.cluster_medoids:
            cluster_ids = list(self.cluster_medoids.keys())
            avg_distances = [self.cluster_medoids[cid]['avg_distance_to_cluster'] for cid in cluster_ids]
            max_distances = [self.cluster_medoids[cid]['max_distance_to_cluster'] for cid in cluster_ids]
            cluster_sizes = [self.cluster_medoids[cid]['cluster_size'] for cid in cluster_ids]
            
            x = np.arange(len(cluster_ids))
            width = 0.35
            
            bars1 = axes[2].bar(x - width/2, avg_distances, width, label='Mean distance', alpha=0.8)
            bars2 = axes[2].bar(x + width/2, max_distances, width, label='Maximum distance', alpha=0.8)
            
            for i, (bar1, bar2, size) in enumerate(zip(bars1, bars2, cluster_sizes)):
                height = max(bar1.get_height(), bar2.get_height())
                axes[2].text(i, height + 0.01, f'n={size}', ha='center', va='bottom')
            
            axes[2].set_xlabel('Cluster ID')
            axes[2].set_ylabel('Distance')
            axes[2].set_title('Distances from cluster medoids to members')
            axes[2].set_xticks(x)
            axes[2].set_xticklabels([f'Cluster {cid}' for cid in cluster_ids])
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def export_results(self, output_file: str):
        if self.cluster_labels is None:
            raise ValueError("Run cluster() first.")
        
        results = {
            'method': self.cluster_method,
            'n_pathways': self.n_pathways,
            'n_clusters': len(set(self.cluster_labels)) - (1 if -1 in self.cluster_labels else 0),
            'cluster_assignments': {},
            'cluster_centers': self.cluster_centers,
            'cluster_medoids': self.cluster_medoids,
            'cluster_summary': self.get_cluster_summary(),
            'pathway_details': []
        }
        
        for pathway, label in zip(self.pathways, self.cluster_labels):
            results['cluster_assignments'][pathway.id] = int(label)
            
            is_center = pathway.id in self.cluster_centers
            
            pathway_detail = {
                'id': pathway.id,
                'cluster': int(label),
                'is_cluster_center': is_center,
                'target': pathway.root.smiles,
                'n_molecules': len(pathway.unique_molecules),
                'n_steps': len(pathway.reaction_steps),
                'features': pathway.get_pathway_features(),
                'reaction_tree': pathway.root.get_tree_structure()
            }
            results['pathway_details'].append(pathway_detail)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"Results saved to {output_file}")
    
    def get_representative_pathways(self, max_per_cluster: int = 1) -> List[ReactionPathway]:
        if not self.cluster_centers:
            raise ValueError("Run cluster() first.")
        
        representative_pathways = []
        distance_matrix = self.get_distance_matrix()
        
        for cluster_id in sorted(self.cluster_medoids.keys()):
            cluster_indices = np.where(self.cluster_labels == cluster_id)[0]
            
            if max_per_cluster == 1:
                if self.route_scores:
                    center_idx = max(
                        cluster_indices,
                        key=lambda idx: self.route_scores.get(self.pathways[idx].id, float("-inf"))
                    )
                else:
                    center_idx = self.cluster_medoids[cluster_id]['pathway_index']
                representative_pathways.append(self.pathways[center_idx])
            else:
                center_idx = self.cluster_medoids[cluster_id]['pathway_index']
                cluster_distances = distance_matrix[center_idx, cluster_indices]
                sorted_indices = cluster_indices[np.argsort(cluster_distances)]
                
                for i in range(min(max_per_cluster, len(sorted_indices))):
                    representative_pathways.append(self.pathways[sorted_indices[i]])
        
        return representative_pathways

def remove_repetitions(path_dicts:List[dict]):
    unique_paths = []
    seen = set()
    for path in path_dicts:
        for permuted_pathstring in generate_permutations(data=path, max_perm=None):
            if permuted_pathstring in seen:
                break
        else:
            seen.add(json.dumps(path))
            unique_paths.append(path)
    return unique_paths

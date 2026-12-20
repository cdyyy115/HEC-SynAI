import heapq
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
from typing import Any, Iterable, List, Dict, Optional, Tuple, Union
import re
from html import escape
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdChemReactions, rdDepictor, rdFingerprintGenerator, rdFMCS


DEFAULT_TOP_K = 5
MIN_SIMILARITY = 0.15
GLOBAL_FALLBACK_LIMIT = 50000
STRUCTURE_RERANK_LIMIT = 2000
RELEASE_RERANK_LIMIT = 200
RELEASE_BATCH_SIZE = 20000
FP_NBITS = 2048
FP_BYTES = FP_NBITS // 8
POPCOUNT = np.array([int(value).bit_count() for value in range(256)], dtype=np.uint8)
MORGAN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=FP_NBITS,
    includeChirality=True,
)
STRUCTURE_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_RI = None
_LEGACY_GET_FP = None
_LEGACY_GET_SIMILARITY = None


def _legacy_api():
    global _RI, _LEGACY_GET_FP, _LEGACY_GET_SIMILARITY
    if _RI is None:
        import rxn_insight as reaction_insight
        from rxn_insight.utils import get_fp as legacy_get_fp
        from rxn_insight.utils import get_similarity as legacy_get_similarity

        _RI = reaction_insight
        _LEGACY_GET_FP = legacy_get_fp
        _LEGACY_GET_SIMILARITY = legacy_get_similarity
    return _RI, _LEGACY_GET_FP, _LEGACY_GET_SIMILARITY


def _canonicalize_smiles(smiles: str) -> Tuple[str, Chem.Mol]:
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles[:160]}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True), mol


def _split_structural_reaction(reaction: str) -> Tuple[str, str, str]:
    reaction = str(reaction).strip()
    if ">>" in reaction:
        parts = reaction.split(">>")
        if len(parts) != 2:
            raise ValueError("reaction must contain exactly one >>")
        return parts[0], "", parts[1]
    parts = reaction.split(">")
    if len(parts) != 3:
        raise ValueError("reaction must be reactants>agents>products or reactants>>products")
    return parts[0], parts[1], parts[2]


def _canonicalize_side(side: str) -> Tuple[List[str], List[Chem.Mol]]:
    pairs = [
        _canonicalize_smiles(token.strip())
        for token in side.split(".")
        if token.strip()
    ]
    pairs.sort(key=lambda pair: pair[0])
    return [pair[0] for pair in pairs], [pair[1] for pair in pairs]


def _side_fingerprint(mols: Iterable[Chem.Mol]) -> np.ndarray:
    result = np.zeros(FP_NBITS, dtype=np.uint8)
    for mol in mols:
        values = np.zeros(FP_NBITS, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(MORGAN.GetFingerprint(mol), values)
        result |= values
    return result


def _release_query_vector(reaction: str) -> np.ndarray:
    reactant_text, _, product_text = _split_structural_reaction(reaction)
    reactants, reactant_mols = _canonicalize_side(reactant_text)
    products, product_mols = _canonicalize_side(product_text)
    if not reactants or not products:
        raise ValueError("reaction requires at least one valid reactant and product")
    difference = _side_fingerprint(reactant_mols) ^ _side_fingerprint(product_mols)
    return np.frombuffer(np.packbits(difference, bitorder="little").tobytes(), dtype=np.uint8)


def _json_list(value: Any) -> List[Dict[str, Any]]:
    if not isinstance(value, str) or not value:
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def _component_text(components: List[Dict[str, Any]], role: str) -> Optional[str]:
    values = []
    for component in components:
        if component.get("role") != role:
            continue
        value = component.get("original_value") or component.get("canonical_smiles")
        if value and value not in values:
            values.append(str(value))
    return ".".join(values) or None


def _first_text(*values: Any) -> Optional[str]:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value
    return None


class ReactionRelease:
    """Lazy reader for the canonical reaction release used by similarity search."""

    def __init__(self, release_dir: Union[str, Path]):
        self.release_dir = Path(release_dir)
        self.vector_path = self.release_dir / "reaction_vectors.parquet"
        self.entity_path = self.release_dir / "reaction_entities.parquet"
        self.occurrence_path = self.release_dir / "reaction_occurrences.parquet"

    def _vector_candidates(
        self,
        query_vectors: Dict[str, np.ndarray],
        limit: int,
    ) -> Dict[str, List[Tuple[float, str]]]:
        heaps: Dict[str, List[Tuple[float, str]]] = {query: [] for query in query_vectors}
        with pa.OSFile(str(self.vector_path), "rb") as source:
            with pq.ParquetFile(source) as parquet:
                for batch in parquet.iter_batches(
                    batch_size=RELEASE_BATCH_SIZE,
                    columns=["entity_id", "vector"],
                ):
                    entity_ids = batch.column(0).to_pylist()
                    vectors = batch.column(1).to_pylist()
                    if not vectors:
                        continue
                    matrix = np.frombuffer(b"".join(vectors), dtype=np.uint8).reshape(-1, FP_BYTES)
                    for query, query_vector in query_vectors.items():
                        intersection = POPCOUNT[np.bitwise_and(matrix, query_vector)].sum(axis=1)
                        union = POPCOUNT[np.bitwise_or(matrix, query_vector)].sum(axis=1)
                        scores = np.divide(
                            intersection,
                            union,
                            out=np.zeros_like(intersection, dtype=float),
                            where=union != 0,
                        )
                        take = min(limit, len(scores))
                        indices = np.argpartition(scores, -take)[-take:] if take < len(scores) else range(len(scores))
                        heap = heaps[query]
                        for index in indices:
                            item = (float(scores[index]), entity_ids[index])
                            if len(heap) < limit:
                                heapq.heappush(heap, item)
                            elif item > heap[0]:
                                heapq.heapreplace(heap, item)
        return {query: sorted(heap, reverse=True) for query, heap in heaps.items()}

    def _entities(self, entity_ids: List[str]) -> pd.DataFrame:
        if not entity_ids:
            return pd.DataFrame()
        columns = [
            "entity_id",
            "canonical_reaction_smiles",
            "representative_occurrence_id",
        ]
        with pa.OSFile(str(self.entity_path), "rb") as source:
            table = pq.read_table(
                source,
                columns=columns,
                filters=[("entity_id", "in", entity_ids)],
            )
        return table.to_pandas().set_index("entity_id")

    def _occurrences(self, occurrence_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        if not occurrence_ids:
            return {}
        columns = [
            "occurrence_id",
            "doi",
            "patent_number",
            "reference_id",
            "components_json",
        ]
        with pa.OSFile(str(self.occurrence_path), "rb") as source:
            table = pq.read_table(
                source,
                columns=columns,
                filters=[("occurrence_id", "in", occurrence_ids)],
            )
        frame = table.to_pandas()
        return {row["occurrence_id"]: row for row in frame.to_dict("records")}

    def retrieve(self, query_rxns: List[str]) -> Dict[str, List[Dict]]:
        results: Dict[str, Optional[List[Dict]]] = {reaction: None for reaction in query_rxns}
        query_vectors: Dict[str, np.ndarray] = {}
        for reaction in query_rxns:
            try:
                query_vectors[reaction] = _release_query_vector(reaction)
            except (TypeError, ValueError):
                continue
        if not query_vectors:
            return results

        ranked = self._vector_candidates(query_vectors, RELEASE_RERANK_LIMIT)
        all_ids = list({entity_id for hits in ranked.values() for _, entity_id in hits})
        entities = self._entities(all_ids)
        selected: Dict[str, List[Dict[str, Any]]] = {}

        for query, hits in ranked.items():
            query_fps = _reaction_mol_fps(query)
            candidates = []
            for fp_similarity, entity_id in hits:
                if entity_id not in entities.index:
                    continue
                entity = entities.loc[entity_id]
                target_reaction = entity["canonical_reaction_smiles"]
                product_similarity, reactant_similarity = _structure_similarity(query_fps, target_reaction)
                similarity = (
                    0.45 * fp_similarity
                    + 0.35 * product_similarity
                    + 0.20 * reactant_similarity
                )
                if similarity < MIN_SIMILARITY:
                    continue
                candidates.append({
                    "entity_id": entity_id,
                    "occurrence_id": entity["representative_occurrence_id"],
                    "reaction": target_reaction,
                    "sims": float(similarity),
                    "fp_sims": float(fp_similarity),
                    "product_sims": float(product_similarity),
                    "reactant_sims": float(reactant_similarity),
                })
            candidates.sort(key=lambda item: item["sims"], reverse=True)
            selected[query] = candidates[:DEFAULT_TOP_K]

        occurrence_ids = list({
            item["occurrence_id"]
            for candidates in selected.values()
            for item in candidates
            if pd.notna(item["occurrence_id"])
        })
        occurrences = self._occurrences(occurrence_ids)

        for query, candidates in selected.items():
            if not candidates:
                continue
            query_results = []
            for item in candidates:
                occurrence = occurrences.get(item.pop("occurrence_id"), {})
                components = _json_list(occurrence.get("components_json"))
                item.update({
                    "reference": _first_text(
                        occurrence.get("doi"),
                        occurrence.get("patent_number"),
                        occurrence.get("reference_id"),
                    ),
                    "match_scope": "ENTITY_VECTOR",
                    "solvent": _component_text(components, "solvent"),
                    "reagent": _component_text(components, "reagent"),
                    "catalyst": _component_text(components, "catalyst"),
                })
                item.pop("entity_id", None)
                query_results.append(item)
            results[query] = query_results
        return results


def load_reaction_database(path: Union[str, Path]):
    """Load either a canonical release directory or the legacy flat Parquet file."""
    path = Path(path)
    if path.is_dir():
        return ReactionRelease(path)
    if path.name in {"reaction_vectors.parquet", "reaction_entities.parquet"}:
        return ReactionRelease(path.parent)
    return pd.read_parquet(path, engine="pyarrow")


def _coerce_fp(fp: Any) -> Optional[np.ndarray]:
    if fp is None or (isinstance(fp, float) and np.isnan(fp)):
        return None
    try:
        if isinstance(fp, np.ndarray):
            return fp.astype(np.int64)
        if isinstance(fp, str):
            fp_clean = fp.strip()
            if not fp_clean:
                return None
            if fp_clean.startswith("[") and fp_clean.endswith("]"):
                fp_clean = fp_clean[1:-1]
            if "," in fp_clean or " " in fp_clean:
                parts = re.split(r"[\s,]+", fp_clean.strip())
                return np.asarray([int(x) for x in parts if x], dtype=np.int64)
            return np.fromiter(fp_clean, dtype=np.int64)
        return np.asarray(list(fp), dtype=np.int64)
    except Exception:
        return None


def _safe_get_fp(rxn_str: str) -> Optional[np.ndarray]:
    try:
        _, get_fp, _ = _legacy_api()
        return _coerce_fp(get_fp(rxn_str))
    except Exception:
        return None


def _safe_similarity(query_fp: Optional[np.ndarray], db_fp: Any) -> float:
    db_fp = _coerce_fp(db_fp)
    if query_fp is None or db_fp is None:
        return 0.0
    try:
        _, _, get_similarity = _legacy_api()
        return float(get_similarity(query_fp, db_fp))
    except Exception:
        return 0.0


def _split_reaction(rxn_str: str) -> Tuple[List[str], List[str]]:
    if not isinstance(rxn_str, str) or ">>" not in rxn_str:
        return [], []
    left, right = rxn_str.split(">>", 1)
    reactants = [s for s in left.split(".") if s]
    products = [s for s in right.split(".") if s]
    return reactants, products


def _mol_fp(smiles: str):
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return STRUCTURE_MORGAN.GetFingerprint(mol)
    except Exception:
        return None


def _max_tanimoto(query_fps, target_fps) -> float:
    query_fps = [fp for fp in query_fps if fp is not None]
    target_fps = [fp for fp in target_fps if fp is not None]
    if not query_fps or not target_fps:
        return 0.0
    sims = [
        DataStructs.TanimotoSimilarity(query_fp, target_fp)
        for query_fp in query_fps
        for target_fp in target_fps
    ]
    return float(max(sims)) if sims else 0.0


def _side_tanimoto(query_fps, target_fps) -> float:
    """Compare complete reaction sides so a shared small reagent cannot dominate."""
    query_fps = [fp for fp in query_fps if fp is not None]
    target_fps = [fp for fp in target_fps if fp is not None]
    if not query_fps or not target_fps:
        return 0.0

    def union_bits(fingerprints) -> np.ndarray:
        values = np.zeros(FP_NBITS, dtype=np.uint8)
        for fingerprint in fingerprints:
            bits = np.zeros(FP_NBITS, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(fingerprint, bits)
            values |= bits
        return values

    query_bits = union_bits(query_fps)
    target_bits = union_bits(target_fps)
    union = np.bitwise_or(query_bits, target_bits).sum()
    if not union:
        return 0.0
    return float(np.bitwise_and(query_bits, target_bits).sum() / union)


def _reaction_mol_fps(rxn_str: str):
    reactants, products = _split_reaction(rxn_str)
    return [_mol_fp(s) for s in reactants], [_mol_fp(s) for s in products]


def _structure_similarity(query_fps, target_rxn: str) -> Tuple[float, float]:
    query_reactant_fps, query_product_fps = query_fps
    target_reactant_fps, target_product_fps = _reaction_mol_fps(target_rxn)
    return (
        _side_tanimoto(query_product_fps, target_product_fps),
        _side_tanimoto(query_reactant_fps, target_reactant_fps),
    )


def _safe_reaction_info(rxn_str: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        ri, _, _ = _legacy_api()
        rxn = ri.Reaction(rxn_str)
        info = rxn.get_reaction_info()
        tag = info.get("TAG") if isinstance(info, dict) else None
        broad_tag = rxn.give_broad_tag()
        return tag, broad_tag
    except Exception:
        return None, None


def _candidate_pool(rxn_str: str, rxn_db: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], str]:
    tag, broad_tag = _safe_reaction_info(rxn_str)
    if tag and "TAG" in rxn_db.columns:
        df_tag = rxn_db[rxn_db["TAG"] == tag].copy()
        if len(df_tag.index) > 0:
            return df_tag, "TAG"
    if broad_tag and "TAG2" in rxn_db.columns:
        df_broad_tag = rxn_db[rxn_db["TAG2"] == broad_tag].copy()
        if len(df_broad_tag.index) > 0:
            return df_broad_tag, "TAG2"
    if len(rxn_db.index) == 0:
        return None, "EMPTY"
    if len(rxn_db.index) > GLOBAL_FALLBACK_LIMIT:
        return rxn_db.sample(n=GLOBAL_FALLBACK_LIMIT, random_state=0).copy(), "GLOBAL_FALLBACK"
    return rxn_db.copy(), "GLOBAL_FALLBACK"


def cal_sim(rxn_str: str, rxn_fp, df_tag: pd.DataFrame) -> pd.DataFrame:
    df_tag = df_tag.copy()
    fp_sims = [
        _safe_similarity(rxn_fp, fp)
        for fp in df_tag["rxn_str_patt_fp"].tolist()
    ]
    df_tag["FP_SIMILARITY"] = fp_sims

    df_tag = df_tag.sort_values(by="FP_SIMILARITY", ascending=False)
    df_tag["PRODUCT_SIMILARITY"] = 0.0
    df_tag["REACTANT_SIMILARITY"] = 0.0

    query_fps = _reaction_mol_fps(rxn_str)
    rerank_indices = df_tag.head(STRUCTURE_RERANK_LIMIT).index
    for row_idx in rerank_indices:
        product_sim, reactant_sim = _structure_similarity(query_fps, df_tag.at[row_idx, "SANITIZED_REACTION"])
        df_tag.at[row_idx, "PRODUCT_SIMILARITY"] = product_sim
        df_tag.at[row_idx, "REACTANT_SIMILARITY"] = reactant_sim

    df_tag["SIMILARITY"] = (
        0.65 * df_tag["FP_SIMILARITY"]
        + 0.25 * df_tag["PRODUCT_SIMILARITY"]
        + 0.10 * df_tag["REACTANT_SIMILARITY"]
    )
    df_tag = df_tag.sort_values(by="SIMILARITY", ascending=False)
    return df_tag


def _retrieve_legacy_reactions(query_rxns: List[str], rxn_db: pd.DataFrame) -> Dict[str, List[Dict]]:
    sim_search_dct = {}
    for rxn_str in query_rxns:
        rxnfp = _safe_get_fp(rxn_str)
        candidate_df, match_scope = _candidate_pool(rxn_str, rxn_db)
        if candidate_df is None or len(candidate_df.index) == 0:
            sim_search_dct[rxn_str] = None
            continue

        df_tag_final = cal_sim(rxn_str, rxnfp, candidate_df)
        df_tag_final = df_tag_final.drop_duplicates(subset=["SANITIZED_REACTION"], keep="first")
        df_tag_final = df_tag_final[df_tag_final["SIMILARITY"] >= MIN_SIMILARITY]
        if len(df_tag_final.index) == 0:
            sim_search_dct[rxn_str] = None
            continue

        sim_search_dct[rxn_str] = []
        for _, row in df_tag_final.head(DEFAULT_TOP_K).iterrows():
            found_reaction_dct = {
                "reaction": row["SANITIZED_REACTION"],
                "reference": row["REF"],
                "sims": float(row["SIMILARITY"]),
                "fp_sims": float(row["FP_SIMILARITY"]),
                "product_sims": float(row["PRODUCT_SIMILARITY"]),
                "reactant_sims": float(row["REACTANT_SIMILARITY"]),
                "match_scope": match_scope,
                "solvent": row["SOLVENT"] if pd.notna(row["SOLVENT"]) else None,
                "reagent": row["REAGENT"] if pd.notna(row["REAGENT"]) else None,
                "catalyst": row["CATALYST"] if pd.notna(row["CATALYST"]) and row["CATALYST"]!="not-reported" else None}
            sim_search_dct[rxn_str].append(found_reaction_dct)
    return sim_search_dct


def retrieve_reactions(
    query_rxns: List[str],
    rxn_db: Union[pd.DataFrame, ReactionRelease, str, Path],
) -> Dict[str, List[Dict]]:
    """Retrieve from the canonical release while retaining legacy DB compatibility."""
    if isinstance(rxn_db, (str, Path)):
        rxn_db = load_reaction_database(rxn_db)
    if isinstance(rxn_db, ReactionRelease):
        return rxn_db.retrieve(query_rxns)
    return _retrieve_legacy_reactions(query_rxns, rxn_db)

def parse_tree_string(tree_string: str) -> Dict[str, Dict]:
    nodes = {}
    
    lines = tree_string.strip().split('\n')
    
    for line in lines:
        if not line.strip():
            continue
            
        id_match = re.search(r'Compound ID:\s*(\d+)', line)
        if not id_match:
            continue
        node_id = id_match.group(1)
        
        children_match = re.search(r'Reactants:\s*\[(.*?)\]', line)
        children = []
        if children_match:
            children_str = children_match.group(1)
            children = re.findall(r"(\d+)", children_str)
        
        reaction_id_match = re.search(r'Reaction ID:\s*(\d+)', line)
        reaction_id = int(reaction_id_match.group(1)) if reaction_id_match else None

        smiles_match = re.search(r'SMILES:\s*(.+)$', line)
        smiles = smiles_match.group(1).strip() if smiles_match else ""
        
        nodes[node_id] = {
            'children': children,
            'reaction_id': reaction_id,
            'smiles': smiles
        }
    
    return nodes

def extract_reactions_from_tree(tree_string: str) -> List[str]:
    if tree_string.endswith('.'):
        tree_string = tree_string[:-1]
    nodes = parse_tree_string(tree_string)
    
    reactions = []
    
    for _, node_info in nodes.items():
        children = node_info['children']
        
        if children:
            product_smiles = node_info['smiles']
            
            reactant_smiles_list = []
            for child_id in children:
                if child_id in nodes:
                    reactant_smiles_list.append(nodes[child_id]['smiles'])
            
            if reactant_smiles_list:
                reactants = '.'.join(reactant_smiles_list)
                reaction = f"{reactants}>>{product_smiles}"
                reactions.append(reaction)
    
    return reactions


def extract_reactions_with_ids_from_tree(tree_string: str) -> Dict[int, str]:
    if tree_string.endswith('.'):
        tree_string = tree_string[:-1]
    nodes = parse_tree_string(tree_string)
    reactions = {}

    fallback_id = 0
    for _, node_info in nodes.items():
        children = node_info['children']
        if not children:
            continue

        product_smiles = node_info['smiles']
        reactant_smiles_list = [
            nodes[child_id]['smiles']
            for child_id in children
            if child_id in nodes and nodes[child_id]['smiles']
        ]
        if not product_smiles or not reactant_smiles_list:
            continue

        reaction_id = node_info.get("reaction_id")
        if reaction_id is None:
            reaction_id = fallback_id
        fallback_id += 1
        reactions[int(reaction_id)] = f"{'.'.join(reactant_smiles_list)}>>{product_smiles}"

    return reactions

def _compute_2d_coords_for_reaction(rxn, bond_length: float = 25.0):
    for mol in rxn.GetReactants():
        if mol is not None:
            _compute_2d_coords(mol, bond_length)
    
    for mol in rxn.GetProducts():
        if mol is not None:
            _compute_2d_coords(mol, bond_length)
    
    for mol in rxn.GetAgents():
        if mol is not None:
            _compute_2d_coords(mol, bond_length)
    
    return rxn

def _compute_2d_coords(mol, bond_length: float = 25.0):
    try:
        try:
            from rdkit.Chem import rdCoordGen
            rdCoordGen.AddCoords(mol)
        except ImportError:
            rdDepictor.Compute2DCoords(mol)
        
        rdDepictor.NormalizeDepiction(mol)
        
        if bond_length != 25.0:
            conf = mol.GetConformer()
            scale = bond_length / 25.0
            for i in range(mol.GetNumAtoms()):
                pos = conf.GetAtomPosition(i)
                conf.SetAtomPosition(i, (pos.x * scale, pos.y * scale, pos.z))
    except Exception as e:
        rdDepictor.Compute2DCoords(mol)


def _fallback_rxn_svg(rxn_smiles: str, ref_rxn_id: int, sim_rxn_id=None) -> str:
    width = 1200
    height = 180
    title = f"Query Reaction ID: {ref_rxn_id}"
    if sim_rxn_id is not None:
        title += f" | Retrieved Reaction ID: {sim_rxn_id}"
    safe_title = escape(title)
    safe_rxn = escape(str(rxn_smiles))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}px" height="{height}px" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/>
<text x="50%" y="50" font-family="sans-serif" font-size="20" text-anchor="middle" fill="black">{safe_title}</text>
<text x="50%" y="95" font-family="sans-serif" font-size="16" text-anchor="middle" fill="#a33">Reaction drawing failed; raw reaction is shown below.</text>
<text x="50%" y="135" font-family="monospace" font-size="14" text-anchor="middle" fill="black">{safe_rxn}</text>
</svg>"""


def _main_side_mol(
    rxn_smiles: str,
    side: str,
) -> Optional[Tuple[int, Chem.Mol]]:
    """Return the largest valid component and its original position on one reaction side."""
    reactants, products = _split_reaction(rxn_smiles)
    components = products if side == "product" else reactants
    molecules = []
    for index, smiles in enumerate(components):
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is not None:
            for atom in molecule.GetAtoms():
                atom.SetAtomMapNum(0)
            molecules.append((index, molecule))
    return max(molecules, key=lambda item: item[1].GetNumHeavyAtoms(), default=None)


def _mcs_bonds(molecule: Chem.Mol, pattern: Chem.Mol, match: Tuple[int, ...]) -> List[int]:
    bonds = []
    for pattern_bond in pattern.GetBonds():
        begin = match[pattern_bond.GetBeginAtomIdx()]
        end = match[pattern_bond.GetEndAtomIdx()]
        bond = molecule.GetBondBetweenAtoms(begin, end)
        if bond is not None:
            bonds.append(bond.GetIdx())
    return bonds


def _mcs_target_side_match(
    query_rxn: str,
    target_rxn: str,
    side: str,
) -> Optional[Tuple[int, Tuple[int, ...], List[int]]]:
    """Return an informative MCS match for the largest substrate/product on one side."""
    query_component = _main_side_mol(query_rxn, side)
    target_component = _main_side_mol(target_rxn, side)
    if query_component is None or target_component is None:
        return None
    _, query_molecule = query_component
    target_index, target_molecule = target_component

    result = rdFMCS.FindMCS(
        [query_molecule, target_molecule],
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        timeout=2,
    )
    if result.canceled or result.numAtoms < 6:
        return None
    pattern = Chem.MolFromSmarts(result.smartsString)
    if pattern is None:
        return None
    query_match = query_molecule.GetSubstructMatch(pattern)
    target_match = target_molecule.GetSubstructMatch(pattern)
    if not query_match or not target_match:
        return None
    return target_index, target_match, _mcs_bonds(target_molecule, pattern, target_match)


def _highlight_side_in_svg(
    svg: str,
    reaction,
    side: str,
    component_index: int,
    atom_indices: Tuple[int, ...],
    bond_indices: List[int],
) -> str:
    """Lay a translucent marker stroke behind the original RDKit drawing.

    The original bond and atom colours stay untouched; the marker layer is
    inserted immediately after the background rectangle so it sits underneath
    the structure, like a fluorescent highlighter on paper.
    """
    reactants = list(reaction.GetReactants())
    products = list(reaction.GetProducts())
    components = products if side == "product" else reactants
    atom_offset = sum(molecule.GetNumAtoms() for molecule in reactants) if side == "product" else 0
    bond_offset = sum(molecule.GetNumBonds() for molecule in reactants) if side == "product" else 0
    for molecule in components[:component_index]:
        atom_offset += molecule.GetNumAtoms()
        bond_offset += molecule.GetNumBonds()
    del atom_indices  # Bond strokes with rounded ends also cover the MCS atoms.
    target_bonds = {bond_offset + bond for bond in bond_indices}
    if not target_bonds:
        return svg

    overlays = []
    path_pattern = re.compile(
        r"<path class='([^']*)' d='([^']*)' style='[^']*'\s*/>"
    )
    for classes, path_data in path_pattern.findall(svg):
        if any(re.search(rf"(?<!\w)bond-{bond}(?!\w)", classes) for bond in target_bonds):
            overlays.append(
                "<path d='{}' style='fill:none;stroke:#FFF176;"
                "stroke-width:13px;stroke-linecap:round;stroke-linejoin:round;"
                "stroke-opacity:0.72' />".format(path_data)
            )
    if not overlays:
        return svg
    marker_layer = "\n".join(overlays)
    return re.sub(r"(</rect>)", rf"\1\n{marker_layer}", svg, count=1)


def draw_rxn(
    rxn_smiles: str,
    ref_rxn_id: int,
    sim_rxn_id=None,
    mcs_query_rxn: Optional[str] = None,
):
    txt_lines = []
    txt_lines.append(f"Query Reaction ID: {ref_rxn_id}")
    if sim_rxn_id is not None:
        txt_lines.append(f"Retrieved Reaction ID: {sim_rxn_id}")
    
    style_config = {
            "font_scale": 1.3,
            "line_width": 2.5,
            "bg_color": (0.98, 0.98, 1.0, 1),
            "bond_length": 30,
            "use_color": True
        }
    try:
        rxn = rdChemReactions.ReactionFromSmarts(rxn_smiles, useSmiles=True)
        if rxn is None:
            return _fallback_rxn_svg(rxn_smiles, ref_rxn_id, sim_rxn_id)
    except Exception:
        return _fallback_rxn_svg(rxn_smiles, ref_rxn_id, sim_rxn_id)

    for mol in list(rxn.GetReactants()) + list(rxn.GetProducts()) + list(rxn.GetAgents()):
        if mol:
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
    width = 1200
    height = 450    
    d2d = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = d2d.drawOptions()
    font_size = 14     
    opts.minFontSize = font_size
    opts.maxFontSize = 48
    opts.annotationFontScale = style_config["font_scale"]
    opts.bondLineWidth = style_config["line_width"]
    opts.setBackgroundColour(style_config["bg_color"])
    opts.addStereoAnnotation = True
    opts.fixedBondLength = 45
        
    try:
        d2d.DrawReaction(rxn, highlightByReactant=True)
        d2d.FinishDrawing()
        reaction_svg = d2d.GetDrawingText()
    except Exception:
        return _fallback_rxn_svg(rxn_smiles, ref_rxn_id, sim_rxn_id)
    if re.search(r"(?i)(?<![a-z])(?:nan|inf)(?![a-z])", reaction_svg):
        return _fallback_rxn_svg(rxn_smiles, ref_rxn_id, sim_rxn_id)
    if mcs_query_rxn:
        for side in ("reactant", "product"):
            mcs_match = _mcs_target_side_match(mcs_query_rxn, rxn_smiles, side)
            if mcs_match:
                reaction_svg = _highlight_side_in_svg(reaction_svg, rxn, side, *mcs_match)

    line_height = 20      
    header_gap = 10       
    footer_gap = 10       
    total_text_height = (len(txt_lines) * line_height) + header_gap + footer_gap
    new_height = height + total_text_height
    reaction_svg = reaction_svg.replace(f"height='{height}px'", f"height='{new_height}px'")
    reaction_svg = reaction_svg.replace(f"viewBox='0 0 {width} {height}'", f"viewBox='0 0 {width} {new_height}'")
    svg_text_elements = []
    current_y = height + header_gap + font_size
    for line in txt_lines:
        safe_line = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        
        text_tag = f"""
        <text x="50%" y="{current_y}" font-family="sans-serif" font-size="{font_size}" text-anchor="middle" fill="black">
            {safe_line}
        </text>
        """
        svg_text_elements.append(text_tag)
        current_y += line_height
    all_text_block = "\n".join(svg_text_elements)
    reaction_svg = reaction_svg.replace('</svg>', f'{all_text_block}</svg>')
    return reaction_svg

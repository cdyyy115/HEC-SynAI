import os
import sys
_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)
try:
    import pandas.io.formats.format as _pd_format
except Exception:
    _pd_format = None
if _pd_format is not None and not hasattr(_pd_format, "get_adjustment"):
    def get_adjustment(*args, **kwargs):
        return None
    _pd_format.get_adjustment = get_adjustment

import warnings
import threading 
from contextlib import contextmanager, redirect_stdout, redirect_stderr

_ORIG_STDOUT = sys.__stdout__ if hasattr(sys, "__stdout__") and sys.__stdout__ else sys.stdout
_ORIG_STDERR = sys.__stderr__ if hasattr(sys, "__stderr__") and sys.__stderr__ else sys.stderr

_SUPPRESS_IO_LOCK = threading.RLock()
@contextmanager
def suppress_all_output(enabled: bool = True):
    if not enabled:
        yield
        return

    with _SUPPRESS_IO_LOCK:
        with open(os.devnull, "w") as _devnull:
            with redirect_stdout(_devnull), redirect_stderr(_devnull):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        yield
                    finally:
                        if getattr(sys.stdout, "closed", False):
                            sys.stdout = _ORIG_STDOUT
                        if getattr(sys.stderr, "closed", False):
                            sys.stderr = _ORIG_STDERR
# =========================
# Quiet switch (default ON)
# =========================
_QUIET = os.getenv("SYNAI_QUIET_CONDITION_PRED", "1").lower() not in {"0", "false", "no", "off"}

os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")


_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

with suppress_all_output(_QUIET):
    from chemprop.args import PredictArgs
    from chemprop.train.make_predictions import make_predictions
    from rxn_insight.reaction import Reaction


# from chemprop.args import PredictArgs
# from chemprop.train.make_predictions import make_predictions
from directmultistep.utils.web_visualize import create_tree_from_path_string
import re
import pickle as pkl
import json
import csv
import json
import gzip
import pandas as pd
import torch
import ast
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
from rxnmapper import RXNMapper,BatchedMapper
from dataclasses import dataclass
from joblib import Parallel, delayed
from rdkit import Chem
from rdkit.Chem import inchi, rdChemReactions
from rdkit.Chem.rdChemReactions import RemoveMappingNumbersFromReactions
from func_timeout import func_timeout, FunctionTimedOut
from synai_core.paths import (
    DEFAULT_CONDITION_DB_PATH,
    DEFAULT_CONDITION_MODEL_ROOT,
    DEFAULT_NAME_CACHE_PATH,
)
# from rxn_insight.reaction import Reaction
try:
    from rxn_retrieval import extract_reactions_from_tree
    import template_extractor
except ImportError:
    from tools.rxn_retrieval import extract_reactions_from_tree
    from . import template_extractor


DEFAULT_PARALLEL_JOBS = max(1, int(os.getenv("SYNAI_CONDITION_MAX_JOBS", "1")))


def _parallel_jobs() -> int:
    return DEFAULT_PARALLEL_JOBS


def _parallel_map(func, items, verbose: int = 0):
    jobs = _parallel_jobs()
    if jobs == 1:
        return [func(item) for item in items]
    return Parallel(n_jobs=jobs, prefer="threads", verbose=verbose)(delayed(func)(item) for item in items)


def _extract_with_radius(radius: int):
    def _runner(reaction):
        return extract(reaction, radius)

    return _runner


@lru_cache(maxsize=1)
def _load_condition_assets() -> Tuple[Tuple[str, str, str], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    model_root = os.getenv("SYNAI_CONDITION_MODEL_ROOT", str(DEFAULT_CONDITION_MODEL_ROOT))
    label_path = os.path.join(model_root, "labels")
    library_path = os.path.join(model_root, "library")

    condition_key = get_condition_labels(label_path)
    with gzip.open(os.path.join(library_path, 'condition_library_r0_1.json.gz'), 'r') as f:
        conditions_library_r_1 = json.load(f)
    with gzip.open(os.path.join(library_path, 'condition_library_r0.json.gz'), 'r') as f:
        conditions_library_r0 = json.load(f)
    with gzip.open(os.path.join(library_path, 'condition_library_r1.json.gz'), 'r') as f:
        conditions_library_r1 = json.load(f)

    return condition_key, conditions_library_r_1, conditions_library_r0, conditions_library_r1


def route2reactions(path_dict: Dict) -> List[str]:
    route_str = json.dumps(path_dict)
    rxn_obj = create_tree_from_path_string(route_str)
    rxn_str_tree = rxn_obj.__str__()
    rxn_id = 0
    rxn_str_tree_new = ""
    for node in rxn_str_tree.splitlines():
        children = re.search(r"Children: \[(.*?)\]", node).group(1)
        if children:
            node_parts = node.split("SMILES")
            node_parts.insert(1, f"Reaction ID: {rxn_id}, SMILES")
            rxn_id += 1
            node = "".join(node_parts)
        rxn_str_tree_new += node + "\n"        
    rxn_str_tree_re = re.sub(r"'([^']+)'", r"\1", rxn_str_tree_new)
    rxn_str_tree_re = rxn_str_tree_re.replace("Node", "Compound").replace("Children", "Reactants")
    if rxn_str_tree_re.endswith('\n'):
        rxn_str_tree_re = rxn_str_tree_re[:-1] + '.'
    single_rxn_list = extract_reactions_from_tree(rxn_str_tree_re)
    
    return single_rxn_list

@dataclass
class MappingConfig:
    input_csv: str
    output_csv: str
    reaction_col: str = "reaction"
    mapped_col: str = "reaction_mapped"
    confidence_col: str = "map_confidence"
    batch_size: int = 256
    min_confidence: Optional[float] = None

class ReactionMappingJob:
    def __init__(self, config: MappingConfig, mapper: Optional[RXNMapper] = None) -> None:
        self.cfg = config
        self.mapper = mapper or RXNMapper()

    def run(self) -> pd.DataFrame:
        df = self._load()
        rxns = self._extract_reactions(df)

        mapped_rxns: List[Optional[str]] = [None] * len(rxns)
        confidences: List[Optional[float]] = [None] * len(rxns)

        for start in range(0, len(rxns), self.cfg.batch_size):
            end = min(start + self.cfg.batch_size, len(rxns))
            batch = rxns[start:end]
            results = self.mapper.get_attention_guided_atom_maps(batch)

            for i, r in enumerate(results):
                idx = start + i
                mapped_rxns[idx] = r.get("mapped_rxn")
                confidences[idx] = r.get("confidence")

        df[self.cfg.mapped_col] = mapped_rxns
        df[self.cfg.confidence_col] = confidences
        df.drop(columns=[self.cfg.reaction_col], inplace=True)
        df.rename(columns={self.cfg.mapped_col: self.cfg.reaction_col}, inplace=True)
        df['id'] = list(range(1, len(df) + 1))
        if self.cfg.min_confidence is not None:
            self._apply_confidence_filter(df)

        self._save(df)
        return df

    def _load(self) -> pd.DataFrame:
        df = pd.read_csv(self.cfg.input_csv)
        if self.cfg.reaction_col not in df.columns:
            raise KeyError(f"Missing column: {self.cfg.reaction_col}. Available: {list(df.columns)}")
        return df

    def _extract_reactions(self, df: pd.DataFrame) -> List[str]:
        rxns = df[self.cfg.reaction_col].astype(str).tolist()
        rxns = [("" if r.lower() == "nan" else r) for r in rxns]
        return rxns

    def _apply_confidence_filter(self, df: pd.DataFrame) -> None:
        thr = float(self.cfg.min_confidence)
        mask = df[self.cfg.confidence_col].isna() | (df[self.cfg.confidence_col] < thr)
        df.loc[mask, self.cfg.mapped_col] = pd.NA

    def _save(self, df: pd.DataFrame) -> None:
        df.to_csv(self.cfg.output_csv, index=False)
        
def remove_chirality(reaction):
    reagent, product = reaction.split('>>')
    def process_parts(parts_str):
        parts = parts_str.split('.')
        mols = [Chem.MolFromSmiles(i) for i in parts]
        
        if any(m is None for m in mols):
            mol = Chem.MolFromSmiles(parts_str)
            if mol:
                return Chem.MolToSmiles(mol, isomericSmiles=False)
            else:
                return parts_str
        
        smiles_list = [Chem.MolToSmiles(i, isomericSmiles=False) for i in mols]
        return '.'.join(smiles_list)

    reagent = process_parts(reagent)
    product = process_parts(product)
    # reagent = reagent.split('.')
    # product = product.split('.')
    # reagent = [Chem.MolFromSmiles(i) for i in reagent]
    # product = [Chem.MolFromSmiles(i) for i in product]
    # reagent = [Chem.MolToSmiles(i, isomericSmiles=False) for i in reagent]
    # product = [Chem.MolToSmiles(i, isomericSmiles=False) for i in product]
    # reagent = '.'.join(reagent)
    # product = '.'.join(product)
    smiles = reagent + '>>' + product
    return smiles

def remove_mapping(reaction):
    try:
        reaction = rdChemReactions.ReactionFromSmarts(reaction)
        RemoveMappingNumbersFromReactions(reaction)    
        reaction = rdChemReactions.ReactionToSmiles(reaction)
        return reaction
    except:
        return ''

def _extract(reaction,radius=1):
    try:
        return template_extractor.extract_from_reaction(reaction,radius)
    except KeyboardInterrupt:
        print('Interrupted')
        raise KeyboardInterrupt
    except Exception:
        return {'reaction_id': reaction['_id']}

def extract(reaction,radius):
    try:
        return func_timeout(20, _extract, args=(reaction,radius))
    except FunctionTimedOut:
        print('Timeout')
        return {'reaction_id': reaction['_id']}

def can_parse(reaction):
    try:
        reagenr, product = reaction.split('>>')
        if Chem.MolFromSmiles(reagenr) and Chem.MolFromSmiles(product):
            return True
        else:
            return False
    except:
        return False

def process_mapped_data(mapped_data:pd.DataFrame, output_tpl_path:str) -> pd.DataFrame:
    can_parse_list = _parallel_map(can_parse, list(mapped_data['reaction']))
    mapped_data = mapped_data[can_parse_list]
    
    mapped_data['reaction'] = [remove_chirality(reaction) for reaction in mapped_data['reaction']]
    rxn_mapper = BatchedMapper(batch_size=32)
    
    mapped_data['Mapped_Reaction'] = list(rxn_mapper.map_reactions(list(mapped_data['reaction'])))
    
    mapping_column = 'Mapped_Reaction'
    split_smiles = mapped_data[mapping_column].str.split('>>', expand=True)
    mapped_data['reactants'] = split_smiles[0]
    mapped_data['products'] = split_smiles[1]
    mapped_data['_id'] = mapped_data['id']
    
    reactions = mapped_data[['_id', 'reactants', 'products']].to_dict('records')
    templates_r0 = _parallel_map(_extract_with_radius(0), reactions, verbose=4)
    templates_r1 = _parallel_map(_extract_with_radius(1), reactions, verbose=4)
    
    templates_list0 = []
    for template in templates_r0:
        try:
            templates_list0.append(template['reaction_smarts'])
        except:
            templates_list0.append('')
    
    templates_list1 = []
    for template in templates_r1:
        try:
            templates_list1.append(template['reaction_smarts'])
        except:
            templates_list1.append('')
    
    mapped_data['tpl_SMARTS_r0'] = templates_list0
    mapped_data['tpl_SMARTS_r1'] = templates_list1
    
    templates_r_1 = [remove_mapping(tpl) for tpl in mapped_data['tpl_SMARTS_r0']]
    mapped_data['tpl_SMARTS_r0*'] = templates_r_1
    
    mapped_data = mapped_data[mapped_data['tpl_SMARTS_r0'] != '']
    mapped_data = mapped_data[mapped_data['tpl_SMARTS_r1'] != '']
    mapped_data = mapped_data[mapped_data['tpl_SMARTS_r0*'] != '']
    
    mapped_data['template_r0'] = mapped_data['tpl_SMARTS_r0'].astype('category')
    mapped_data['template_r0'] = mapped_data['template_r0'].cat.codes
    mapped_data['template_r1'] = mapped_data['tpl_SMARTS_r1'].astype('category')
    mapped_data['template_r1'] = mapped_data['template_r1'].cat.codes
    mapped_data['template_r0*'] = mapped_data['tpl_SMARTS_r0*'].astype('category')
    mapped_data['template_r0*'] = mapped_data['template_r0*'].cat.codes
    
    mapped_data.to_csv(output_tpl_path, index=False)
    
    return mapped_data    

def encode_condition(condition_list:list,cat_list:list,solv_list:list,reag_list:list):
    '''
    encode condition list to index
    args:
        condition_list: condition list
        cat_list: catalyst list
        solv_list: solvent list
        reag_list: reagent list
    '''
    out = []
    for condition in condition_list:
        condition = ast.literal_eval(condition)
        cat = cat_list.index(condition[0])
        solv1 = solv_list.index(condition[1])
        solv2 = solv_list.index(condition[2])
        reag1 = reag_list.index(condition[3])
        reag2 = reag_list.index(condition[4])
        reag3 = reag_list.index(condition[5])
        out.append([cat,solv1,solv2,reag1,reag2,reag3])
    return out

def decode_condition(condition_list:list,cat_list:list,solv_list:list,reag_list:list):
    '''
    decode condition list to index
    args:
        condition_list: condition list
        cat_list: catalyst list
        solv_list: solvent list
        reag_list: reagent list
    '''
    out = []
    for condition in condition_list:
        cat = cat_list[condition[0]]
        solv1 = solv_list[condition[1]]
        solv2 = solv_list[condition[2]]
        reag1 = reag_list[condition[3]]
        reag2 = reag_list[condition[4]]
        reag3 = reag_list[condition[5]]
        out.append([cat,solv1,solv2,reag1,reag2,reag3])
    return out


def get_condition_labels(path:str):
    '''
    get condition labels
    This function is used to get condition labels from csv files
    '''
    with open(f'{path}/cat_labels.csv', 'r') as f:
        reader = csv.DictReader(f)
        cat_list_N = [row['cat'] for row in reader]

    with open(f'{path}/solv_labels.csv', 'r') as f:
        reader = csv.DictReader(f)
        solv_list_N = [row['solv'] for row in reader]

    with open(f'{path}/reag_labels.csv', 'r') as f:
        reader = csv.DictReader(f)
        reag_list_N = [row['reag'] for row in reader]   
    
    return cat_list_N,solv_list_N,reag_list_N


def get_condition_score(conditions,MPNN_out,condition_key):
    '''
    This function is used to obtain the scores of all candidates
    '''
    cat_list,solv_list,reag_list = condition_key
    condition_score = dict()
    for condition in conditions:
        text_condition = decode_condition([condition],cat_list,solv_list,reag_list)
        condition_score[str(text_condition[0])] = cal_condition_score(condition,MPNN_out)
    condition_score = sorted(condition_score.items(), key=lambda x:x[1],reverse=True)
    return condition_score

def cal_condition_score(condition,MPNN_out):
    '''
    The score of the complete reaction condition is the product of the probabilities of each of the reaction components
    '''
    score = 1
    for i in range(len(condition)-1):
        try:
            score *= MPNN_out[i][condition[i]]
        except:
            score *= 1e-10
    return score

def MPNN_prediction(test_path,model_dir,output_path,smiles):
    MPNN_args = ['--test_path', f'{test_path}', '--checkpoint_dir', f'{model_dir}', '--preds_path', f'{output_path}', '--num_workers', '0']
    MPNN_args = PredictArgs().parse_args(MPNN_args)
    preds = make_predictions(MPNN_args,smiles)
    print(model_dir, 'preds shape:', len(preds), 'x', len(preds[0][0]))
    return preds

def Nu_condition_selector(MPNN_out,n_list,condition_key):
    '''
    We use this naive candidate generation when the template for the predicted reaction is not in our template-condition library.
    The model captures the complete conditions directly by combining Top-3 predictions for each component
    '''
    cat_list,solv_list,reag_list = condition_key
    top3_indices = []
    for i in range(len(MPNN_out)):
        lists = torch.tensor(MPNN_out[i])
        top3_indices.append(torch.topk(lists, 3).indices)
    #combine the top-3 indices
    output = {}
    for i in range(n_list[0]):
        for j in range(n_list[1]):
            for k in range(n_list[2]):
                for l in range(n_list[3]):
                    for m in range(n_list[4]):
                        for n in range(1):
                            indices = [top3_indices[0][i], top3_indices[1][j], top3_indices[2][k], top3_indices[3][l], top3_indices[4][m], top3_indices[5][n]]
                            indices = [int(index) for index in indices]
                            if (indices[0] >= len(cat_list) or
                                indices[1] >= len(solv_list) or
                                indices[2] >= len(solv_list) or
                                indices[3] >= len(reag_list) or
                                indices[4] >= len(reag_list) or
                                indices[5] >= len(reag_list)):
                                print('Out of range indices:', indices)
                                print('len(cat_list)=', len(cat_list),
                                    'len(solv_list)=', len(solv_list),
                                    'len(reag_list)=', len(reag_list))
                                continue
                            score = 1
                            text_condition = decode_condition([indices],cat_list,solv_list,reag_list)
                            for con in range(len(indices)):
                                if score > 0:
                                    score *= MPNN_out[con][indices[con]]
                                else:
                                    score *= 1e-10
                            output[str(text_condition[0])] = score
    output = sorted(output.items(), key=lambda x:x[1],reverse=True)
    return output

def condition_selector(template,MPNN_out, condition_library, condition_key):
    try:
        cat_list,solv_list,reag_list = condition_key
        conditions = list(condition_library[template]['conditions'].keys())
        conditions = encode_condition(conditions,cat_list,solv_list,reag_list)
        condition_score = get_condition_score(conditions,MPNN_out,condition_key)
        return condition_score
    except:
        return []

def generate_condition_predictions(test_path:str, processed_data_path:str, output_csv_path:str, output_dct_path:str):
    model_path = os.getenv("SYNAI_CONDITION_MODEL_ROOT", str(DEFAULT_CONDITION_MODEL_ROOT))
    processed_data = pd.read_csv(processed_data_path)
    smiles = [[processed_data['reaction'][i]] for i in range(len(processed_data))]
    template_r0 = processed_data['tpl_SMARTS_r0']
    template_r1 = processed_data['tpl_SMARTS_r1']
    template_r_1 = processed_data['tpl_SMARTS_r0*']
    ids = list(range(1, len(processed_data)+1))
    
    MPNN_pred = {}
    for target in ['cat','solv0','solv1','reag0','reag1','reag2']:
        model_dir = f"{model_path}/MPNN_{target}"
        MPNN_pred[target] = MPNN_prediction(test_path, model_dir, output_csv_path, smiles)
    
    condition_key, conditions_library_r_1, conditions_library_r0, conditions_library_r1 = _load_condition_assets()
    cat_list, solv_list, reag_list = condition_key
    
    dct_condition_pred = {}
    for i in range(processed_data.shape[0]):
        if template_r1[i] in conditions_library_r1:
            dct_condition_pred[str(ids[i])] = condition_selector(
                template_r1[i],
                [list(MPNN_pred['cat'][i][0]), list(MPNN_pred['solv0'][i][0]), 
                 list(MPNN_pred['solv1'][i][0]), list(MPNN_pred['reag0'][i][0]), 
                 list(MPNN_pred['reag1'][i][0]), list(MPNN_pred['reag2'][i][0])],
                conditions_library_r1, 
                condition_key
            )
        elif template_r0[i] in conditions_library_r0:
            dct_condition_pred[str(ids[i])] = condition_selector(
                template_r0[i],
                [list(MPNN_pred['cat'][i][0]), list(MPNN_pred['solv0'][i][0]), 
                 list(MPNN_pred['solv1'][i][0]), list(MPNN_pred['reag0'][i][0]), 
                 list(MPNN_pred['reag1'][i][0]), list(MPNN_pred['reag2'][i][0])],
                conditions_library_r0, 
                condition_key
            )      
        elif template_r_1[i] in conditions_library_r_1:
            dct_condition_pred[str(ids[i])] = condition_selector(
                template_r_1[i],
                [list(MPNN_pred['cat'][i][0]), list(MPNN_pred['solv0'][i][0]), 
                 list(MPNN_pred['solv1'][i][0]), list(MPNN_pred['reag0'][i][0]), 
                 list(MPNN_pred['reag1'][i][0]), list(MPNN_pred['reag2'][i][0])],
                conditions_library_r_1, 
                condition_key
            )
        else:
            dct_condition_pred[str(ids[i])] = Nu_condition_selector(
                [list(MPNN_pred['cat'][i][0]), list(MPNN_pred['solv0'][i][0]), 
                 list(MPNN_pred['solv1'][i][0]), list(MPNN_pred['reag0'][i][0]), 
                 list(MPNN_pred['reag1'][i][0]), list(MPNN_pred['reag2'][i][0])],
                [3,3,3,3,3], 
                condition_key
            )

    with open(output_dct_path, 'w') as f:
        json.dump(dct_condition_pred, f)
    
    return dct_condition_pred    

def is_missing(x: Any) -> bool:
    if x is None:
        return True
    if isinstance(x, str) and x.strip() in {"", "None", "N/A", "NA", "null", None}:
        return True
    return False


def smiles_to_inchikey(smiles: str) -> Optional[str]:
    if Chem is None or inchi is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return inchi.MolToInchiKey(mol)
    except Exception:
        return None


def load_name_cache(name2smiles_path: str) -> Dict[str, str]:
    with open(name2smiles_path, "r", encoding="utf-8") as f:
        name2smiles = json.load(f)

    ikey2name: Dict[str, str] = {}
    raw_smiles2name: Dict[str, str] = {}

    for name, smi in name2smiles.items():
        if smi is None:
            continue
        if not isinstance(smi, str) or not smi.strip():
            continue

        raw_smiles2name.setdefault(smi, name)

        ikey = smiles_to_inchikey(smi)
        if ikey and ikey not in ikey2name:
            ikey2name[ikey] = name

    return {"__type__": "ikey2name", **ikey2name, "__raw__": raw_smiles2name}


def lookup_name(smiles: str, cache: Dict[str, Any]) -> Optional[str]:
    if is_missing(smiles):
        return None
    smi = smiles.strip()

    raw = cache.get("__raw__", {})
    if isinstance(raw, dict) and smi in raw:
        return raw[smi]

    ikey = smiles_to_inchikey(smi)
    if ikey and ikey in cache:
        return cache[ikey]

    return None


def parse_prediction_item(pred_str: str) -> List[Optional[str]]:
    try:
        arr = ast.literal_eval(pred_str)
        if not isinstance(arr, list):
            return []
        out: List[Optional[str]] = []
        for x in arr:
            if is_missing(x):
                out.append(None)
            else:
                out.append(str(x))
        return out
    except Exception:
        return []


def join_parts(parts: List[Optional[str]]) -> str:
    xs = [p.strip() for p in parts if p is not None and str(p).strip() and str(p).strip() != "None"]
    return "/".join(xs) if xs else "N/A"

def convert_one(s: Optional[str], name_cache: Dict) -> Optional[str]:
    if s is None or is_missing(s):
        return None
    name = lookup_name(s, name_cache)
    return name if name else s
    
def decode_conditions(
    slots: List[Optional[str]],
    name_cache: Dict[str, Any],
    slot_map: Dict[str, List[int]],
) -> Dict[str, str]:

    if len(slots) < 6:
        slots = slots + [None] * (6 - len(slots))
    
    result: Dict[str, str] = {}
    for field in ["catalyst", "solvent", "reagent"]:
        idxs = slot_map.get(field, [])
        parts = [convert_one(slots[i], name_cache) for i in idxs if 0 <= i < len(slots)]
        result[field] = join_parts(parts)
    return result


def split_reaction_smiles(rxn: str) -> Tuple[Optional[str], List[str]]:
    rxn = (rxn or "").strip()
    if ">>" in rxn:
        left, right = rxn.split(">>", 1)
        product = right.strip() or None
        reactants = [x for x in left.split(".") if x.strip()]
        return product, reactants
    reactants = [x for x in rxn.split(".") if x.strip()]
    return None, reactants

def process_condition_predictions(test_path: str, condition_path: str, name_cache: Dict) -> List[Dict[str, Any]]:
    df = pd.read_csv(test_path)
    with open(condition_path, 'r') as f:
        dct_condition_pred = json.load(f)
    slot_map = {
        "catalyst": [0],
        "solvent": [1, 2],
        "reagent": [3, 4, 5],
    }

    out_objs = []
    for i, row in df.iterrows():
        rxn_id = str(i + 1)  
        rxn = str(row.get("reaction", "") or "")

        product, reactants = split_reaction_smiles(rxn)

        pred_list = dct_condition_pred.get(rxn_id, [])
        if not pred_list:
            slots = [None] * 6
            score = None
        else:
            top_pred_str, score = pred_list[0]
            slots = parse_prediction_item(top_pred_str)

        cond = decode_conditions(slots, name_cache, slot_map)

        out_obj: Dict[str, Any] = {
            "smiles": product,
            "catalyst": cond["catalyst"],
            "solvent": cond["solvent"],
            "reagent": cond["reagent"],
            "children": [{"smiles": smi} for smi in reactants],
        }

        out_obj["_condition_score"] = score
        out_objs.append(out_obj)
    
    return out_objs

def build_reaction_tree(
    target_smiles: str, 
    product_to_condition: Dict[str, Dict]
) -> Dict[str, Any]:
    if target_smiles not in product_to_condition:
        return {'smiles': target_smiles}
    
    condition = product_to_condition[target_smiles]
    
    result = {
        'smiles': condition['smiles'],
        'catalyst': condition['catalyst'],
        'solvent': condition['solvent'],
        'reagent': condition['reagent'],
        'children': []
    }
    
    for child in condition['children']:
        child_smiles = child['smiles']
        child_tree = build_reaction_tree(child_smiles, product_to_condition)
        result['children'].append(child_tree)
    
    return result
def find_final_product(reaction_conditions: List[Dict]) -> str:
    all_products = set()
    all_reactants = set()
    
    for cond in reaction_conditions:
        all_products.add(cond['smiles'])
        for child in cond['children']:
            all_reactants.add(child['smiles'])
    
    final_products = all_products - all_reactants
    
    if len(final_products) != 1:
        raise ValueError(f"Expected exactly one final product, but found {len(final_products)}: {final_products}")
    
    return final_products.pop()

def combine_reactions_to_tree(reaction_conditions: List[Dict], output_path:str) -> Dict[str, Any]:
    product_to_condition = {}
    for cond in reaction_conditions:
        product_to_condition[cond['smiles']] = cond
    
    final_product = find_final_product(reaction_conditions)
    
    tree = build_reaction_tree(final_product, product_to_condition)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(tree, f, indent=4, ensure_ascii=False)
            
    return tree    

def get_sim_condition(df_condition: pd.DataFrame):
    condition_name = ''
    for _, row in df_condition.iterrows():
        condition_name = row['NAME']
        if condition_name != '':
            break
    return condition_name 

def retrieve_sim_condition(df_rxn: pd.DataFrame, df_database: pd.DataFrame, name_cache: Dict) -> List[Dict[str, Any]]:
    out_objs = []
    for _, row in df_rxn.iterrows():
        rxn = row['reaction']
        product, reactants = split_reaction_smiles(rxn)
        rxn_obj = Reaction(rxn)
        try:
            rxn_obj.suggest_conditions(df_database)
            suggested_solvents = get_sim_condition(rxn_obj.suggested_solvent)
            suggested_catalysts = get_sim_condition(rxn_obj.suggested_catalyst)
            suggested_reagents = get_sim_condition(rxn_obj.suggested_reagent)
        except:
            suggested_solvents = None
            suggested_catalysts = None
            suggested_reagents = None
        out_obj: Dict[str, Any] = {
            "smiles": product,
            "catalyst": convert_one(suggested_catalysts, name_cache),
            "solvent": convert_one(suggested_solvents, name_cache),
            "reagent": convert_one(suggested_reagents, name_cache),
            "children": [{"smiles": smi} for smi in reactants],
        }    
        out_objs.append(out_obj)
    return out_objs

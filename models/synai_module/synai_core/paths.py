from __future__ import annotations

from pathlib import Path
import os


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SYN_AI_ROOT = Path(os.getenv("SYN_AI_PROJECT_PATH", str(PACKAGE_ROOT)))
DEFAULT_LEGACY_ROOT = SYN_AI_ROOT

LOCAL_CHEMISTRY_ROOT = PACKAGE_ROOT / "synai_core" / "chemistry"
LOCAL_TOOLS_ROOT = LOCAL_CHEMISTRY_ROOT / "tools"

DEFAULT_RESULTS_ROOT = SYN_AI_ROOT / "results"

DEFAULT_MODELS_ROOT = Path(os.getenv("HEC_SYNAI_MODEL_ROOT", str(SYN_AI_ROOT / "models")))
# DEFAULT_RXN_DB_PATH = DEFAULT_MODELS_ROOT/ "rxn_retrieval" / "rxn_db_20260521.gzip"
DEFAULT_RXN_DB_PATH = DEFAULT_MODELS_ROOT/ "rxn_retrieval" / "20260720"
DEFAULT_NAME_CACHE_PATH = DEFAULT_MODELS_ROOT/ "condition" / "name2smiles_cache_20260113.json"
DEFAULT_CONDITION_DB_PATH = DEFAULT_MODELS_ROOT/ "rxn_retrieval" / "uspto_rxn_insight.gzip"

DEFAULT_ANALOGUE_ROOT = DEFAULT_MODELS_ROOT / "cpd_path_retrieval"
DEFAULT_ANALOGUE_DB_PATH = DEFAULT_ANALOGUE_ROOT / "paroutes_20260324.pkl"
DEFAULT_ANALOGUE_FP_CACHE = DEFAULT_ANALOGUE_ROOT / "fingerprints.npy"



DEFAULT_MCTS_CONFIG_PATH = DEFAULT_MODELS_ROOT / "mcts" / "autogen.yml"
DEFAULT_MOLSCRIBE_CKPT_PATH = DEFAULT_MODELS_ROOT / "molscrible" / "swin_base_char_aux_1m680k.pth"
DEFAULT_T5_MODEL_ROOT = DEFAULT_MODELS_ROOT / "t5"
DEFAULT_CONDITION_MODEL_ROOT = DEFAULT_MODELS_ROOT / "condition"

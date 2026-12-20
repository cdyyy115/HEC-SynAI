from __future__ import annotations

import os
import random
import sys
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path

from .paths import (
    DEFAULT_ANALOGUE_DB_PATH,
    DEFAULT_ANALOGUE_FP_CACHE,
    DEFAULT_CONDITION_DB_PATH,
    DEFAULT_LEGACY_ROOT,
    DEFAULT_NAME_CACHE_PATH,
    DEFAULT_RESULTS_ROOT,
    DEFAULT_RXN_DB_PATH,
    LOCAL_CHEMISTRY_ROOT,
)

warnings.filterwarnings("ignore")

os.environ.setdefault("SYNAI_ANALOGUE_MAX_WORKERS", "4")
os.environ.setdefault("NUMEXPR_MAX_THREADS", "10")

@dataclass(frozen=True)
class SynAISettings:
    results_root: Path
    legacy_root: Path
    rxn_db_path: Path
    name_cache_path: Path
    condition_db_path: Path
    analogue_db_path: Path
    analogue_fp_cache: Path
    analogue_max_workers: int
    route_semaphore: threading.Semaphore


def ensure_legacy_import_path(legacy_root: Path | None = None) -> Path:
    local_root = LOCAL_CHEMISTRY_ROOT.resolve()
    if str(local_root) not in sys.path:
        sys.path.insert(0, str(local_root))

    root = legacy_root or Path(os.getenv("SYNAI_LEGACY_ROOT", str(DEFAULT_LEGACY_ROOT)))
    root = root.resolve()
    if str(root) not in sys.path:
        sys.path.append(str(root))
    return root


def load_settings() -> SynAISettings:
    legacy_root = ensure_legacy_import_path()
    results_root = Path(
        os.getenv("SYN_AI_RESULTS_ROOT", str(DEFAULT_RESULTS_ROOT))
    ).resolve()

    return SynAISettings(
        results_root=results_root,
        legacy_root=legacy_root,
        rxn_db_path=Path(
            os.getenv("SYNAI_RXN_DB_PATH", str(DEFAULT_RXN_DB_PATH))
        ),
        name_cache_path=Path(
            os.getenv("SYNAI_NAME_CACHE_PATH", str(DEFAULT_NAME_CACHE_PATH))
        ),
        condition_db_path=Path(
            os.getenv("SYNAI_CONDITION_DB_PATH", str(DEFAULT_CONDITION_DB_PATH))
        ),
        analogue_db_path=Path(
            os.getenv("SYNAI_ANALOGUE_DB_PATH", str(DEFAULT_ANALOGUE_DB_PATH))
        ),
        analogue_fp_cache=Path(
            os.getenv("SYNAI_ANALOGUE_FP_CACHE", str(DEFAULT_ANALOGUE_FP_CACHE))
        ),
        analogue_max_workers=int(os.getenv("SYNAI_ANALOGUE_MAX_WORKERS", "-1")),
        route_semaphore=threading.Semaphore(max(1, int(os.getenv("SYNAI_MAX_ROUTE_TASKS", "1")))),
    )


def seed_everything(seed: int = 42) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False

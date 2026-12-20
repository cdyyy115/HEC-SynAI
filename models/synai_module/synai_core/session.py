from __future__ import annotations

import uuid
from pathlib import Path

from .config import SynAISettings


def session_id_from_config(config) -> str:
    md = (config or {}).get("metadata") or {}
    sid = md.get("request_id")
    if sid:
        return str(sid)

    cfg = (config or {}).get("configurable") or {}
    tid = cfg.get("thread_id")
    if tid:
        return str(tid)

    return uuid.uuid4().hex


def session_output_dir(settings: SynAISettings, session_id: str) -> Path:
    output_dir = settings.results_root / session_id
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def result_url(settings: SynAISettings, session_id: str, filename: str) -> str:
    return (settings.results_root / session_id / filename).resolve().as_uri()

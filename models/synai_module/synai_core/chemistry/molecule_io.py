from __future__ import annotations

import re
import uuid

from rdkit import Chem
from rdkit.Chem import rdCoordGen
from rdkit.Chem.Draw import MolDraw2DCairo

from synai_core.config import ensure_legacy_import_path
from synai_core.session import result_url, session_output_dir

ensure_legacy_import_path()


def predict_smiles_from_image(img_b64: str) -> tuple[str, float]:
    from tools.mol_multimodal import predict_mol_from_img_b64
    return predict_mol_from_img_b64(img_b64)


def canonicalize_smiles(smiles: str | None) -> str | None:
    """Return canonical SMILES only when RDKit can parse the structure."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def extract_smiles(rewritten_query: str) -> str | None:
    match = re.search(r"SMILES:(\S+)", rewritten_query)
    if not match:
        return None
    smiles = match.group(1)
    return None if smiles == "None" else smiles


def response_session_id(response) -> str:
    return uuid.uuid4().hex


def save_smiles_image(smiles: str, settings, session_id: str, filename: str = "input.png") -> str | None:
    canonical_smiles = canonicalize_smiles(smiles)
    if canonical_smiles is None:
        return None
    mol = Chem.MolFromSmiles(canonical_smiles)

    output_dir = session_output_dir(settings, session_id)
    save_path = output_dir / filename
    d2d = MolDraw2DCairo(720, 480)
    mol.RemoveAllConformers()
    d2d.drawOptions().minFontSize = 16
    rdCoordGen.AddCoords(mol)
    d2d.DrawMolecule(mol)
    d2d.FinishDrawing()
    d2d.WriteDrawingText(str(save_path))
    return result_url(settings, session_id, filename)


def save_uploaded_image(img_b64: str, settings, session_id: str, filename: str = "input.png") -> str:
    import cv2
    from tools.mol_multimodal import base64_to_cv2_image
    output_dir = session_output_dir(settings, session_id)
    save_path = output_dir / filename
    img_rgb = base64_to_cv2_image(img_b64)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(save_path), img_bgr)
    return result_url(settings, session_id, filename)

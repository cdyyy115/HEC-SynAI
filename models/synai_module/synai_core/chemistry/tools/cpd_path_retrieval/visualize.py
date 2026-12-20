"""Render static analogue route diagrams."""

import base64
import re
from pathlib import Path
from typing import List

import svgwrite
from rdkit import Chem
from rdkit.Chem.Draw import MolDraw2DCairo

from tools.route_vis import draw_tree_from_path_string


def draw_query_molecule(query_smiles: str, save_path: Path) -> Path:
    mol = Chem.MolFromSmiles(query_smiles)
    if mol is None:
        raise ValueError(f"Could not parse query SMILES: {query_smiles}")

    drawer = MolDraw2DCairo(720, 480)
    opts = drawer.drawOptions()
    opts.minFontSize = 16
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()

    save_path = save_path.with_suffix(".png")
    drawer.WriteDrawingText(str(save_path))
    return save_path


def _get_svg_size(svg_content: str) -> tuple[int, int]:
    match = re.search(r'<svg[^>]*width="([^"]*)"[^>]*height="([^"]*)"', svg_content)
    if not match:
        match = re.search(r'<svg[^>]*height="([^"]*)"[^>]*width="([^"]*)"', svg_content)
        if match:
            h_str, w_str = match.group(1), match.group(2)
        else:
            return 1000, 800
    else:
        w_str, h_str = match.group(1), match.group(2)

    w = int(float(w_str.replace("px", "")))
    h = int(float(h_str.replace("px", "")))
    return w, h


def compose_final_svg(
    base_svg: str,
    title_text: str,
    subtitle_text: str,
    save_path: Path,
) -> Path:
    clean_svg = base_svg
    svg_b64 = base64.b64encode(clean_svg.encode("utf-8")).decode("utf-8")
    svg_data_uri = f"data:image/svg+xml;base64,{svg_b64}"

    base_w, base_h = _get_svg_size(clean_svg)
    title_h = 100
    padding = 20

    canvas_w = base_w + 2 * padding
    canvas_h = base_h + title_h + 2 * padding

    dwg = svgwrite.Drawing(str(save_path), size=(canvas_w, canvas_h), profile="tiny")
    dwg.add(dwg.rect(insert=(0, 0), size=(canvas_w, canvas_h), fill="white"))

    dwg.add(
        dwg.text(
            title_text,
            insert=(canvas_w // 2, 40),
            text_anchor="middle",
            font_size=24,
            font_family="Arial",
            font_weight="bold",
            fill="#333333",
        )
    )

    dwg.add(
        dwg.text(
            subtitle_text,
            insert=(canvas_w // 2, 75),
            text_anchor="middle",
            font_size=18,
            font_family="Arial",
            fill="#555555",
        )
    )

    dwg.add(
        dwg.image(
            href=svg_data_uri,
            insert=(padding, title_h + padding),
            size=(base_w, base_h),
        )
    )

    dwg.save()
    return save_path


def visualize_results(
    query_smiles: str,
    results: List[dict],
    output_dir: Path,
    theme: str = "light",
) -> List[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    draw_query_molecule(query_smiles, output_dir / "query_mol")

    generated_paths: List[Path] = []

    for idx, res in enumerate(results, 1):
        path_string = res["route"]["path_string"]
        tmp_stem = output_dir / f"_tmp_analogue_{idx}"

        base_svg = draw_tree_from_path_string(
            path_string=path_string,
            save_path=tmp_stem,
            width=640,
            height=480,
            x_margin=100,
            y_margin=60,
            theme=theme,
        )

        title = f"Query: {query_smiles}"
        subtitle = (
            f"Analogue {idx} | SMILES: {res['smiles']} | "
            f"Similarity: {res['similarity']} | Match: {res['match_type']}"
        )

        final_path = output_dir / f"analogue_{idx}_route.svg"
        compose_final_svg(base_svg, title, subtitle, final_path)
        generated_paths.append(final_path)

        tmp_svg = tmp_stem.with_suffix(".svg")
        if tmp_svg.exists():
            tmp_svg.unlink()

    return generated_paths

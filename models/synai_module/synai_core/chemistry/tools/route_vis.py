import base64
import json
import ast
from pathlib import Path
from typing import Literal, NamedTuple, cast

import svgwrite
from rdkit import Chem
from rdkit.Chem import rdCoordGen
from rdkit.Chem.Draw import rdMolDraw2D

ThemeType = Literal["light", "dark"]


class ColorPalette(NamedTuple):
    atom_colors: dict[int, tuple[float, float, float]]
    annotation: tuple[float, float, float, float]
    border: tuple[float, float, float]
    text: tuple[float, float, float]
    background: tuple[float, float, float, float]

DARK_PALETTE = ColorPalette(
    atom_colors={0: (0.9, 0.9, 0.9), 1: (0.9, 0.9, 0.9), 6: (0.9, 0.9, 0.9), 7: (0.33, 0.41, 0.92), 8: (1.0, 0.2, 0.2), 9: (0.2, 0.8, 0.8), 15: (1.0, 0.5, 0.0), 16: (0.8, 0.8, 0.0), 17: (0.0, 0.802, 0.0), 35: (0.71, 0.4, 0.07), 53: (0.89, 0.004, 1), 201: (0.68, 0.85, 0.90)},
    annotation=(1, 1, 1, 1), border=(0.89, 0.91, 0.94), text=(0.81, 0.81, 0.81), background=(0, 0, 0, 1),
)

LIGHT_PALETTE = ColorPalette(
    atom_colors={0: (0.9, 0.9, 0.9), 1: (0.9, 0.9, 0.9), 7: (0.33, 0.41, 0.92), 8: (1.0, 0.2, 0.2), 9: (0.2, 0.8, 0.8), 15: (1.0, 0.5, 0.0), 16: (0.8, 0.8, 0.0), 17: (0.0, 0.802, 0.0), 35: (0.71, 0.4, 0.07), 53: (0.89, 0.004, 1), 201: (0.68, 0.85, 0.90)},
    annotation=(0, 0, 0, 1), border=(0.12, 0.16, 0.23), text=(0.2, 0.2, 0.2), background=(1, 1, 1, 1),
)

class RetroSynthesisTree:
    """Basic tree structure for retrosynthesis visualization."""
    def __init__(self, idx: int = 0) -> None:
        self.node_id = idx
        self.smiles = ""
        self.children: list["RetroSynthesisTree"] = []
        self.catalyst = "N/A"
        self.solvent = "N/A"
        self.reagent = "N/A"

    def build_tree(self, path_dict: dict) -> int:
        self.smiles = path_dict["smiles"]
        self.catalyst = path_dict.get("catalyst", "N/A")
        self.solvent = path_dict.get("solvent", "N/A")
        self.reagent = path_dict.get("reagent", "N/A")
        
        cur_id = self.node_id + 1
        if "children" in path_dict:
            for child in path_dict["children"]:
                node = RetroSynthesisTree(idx=cur_id)
                cur_id = node.build_tree(path_dict=child)
                self.children.append(node)
        return cur_id


def draw_molecule(smiles: str, size: tuple[int, int], theme: ThemeType) -> str:
    """Render a SMILES string as base64-encoded PNG."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    draw_width, draw_height = size
    drawer = rdMolDraw2D.MolDraw2DCairo(draw_width, draw_height)
    opts = drawer.drawOptions()

    palette = DARK_PALETTE if theme == "dark" else LIGHT_PALETTE
    bg_color = palette.background
    
    opts.minFontSize = 16
    mol.RemoveAllConformers()
    rdCoordGen.AddCoords(mol)
    opts.setBackgroundColour(bg_color)
    opts.setAtomPalette(palette.atom_colors)
    opts.setAnnotationColour(palette.annotation)

    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return base64.b64encode(drawer.GetDrawingText()).decode("utf-8")


def draw_tree_svg(
    tree: RetroSynthesisTree,
    width: int,
    height: int,
    x_margin: int,
    y_margin: int,
    theme: ThemeType,
    route_idx: int | None = None,  
    force_canvas_width: int | None = None,
    force_canvas_height: int | None = None,
    scale: float = 1.0,
) -> str:
    def _s(v: int) -> int:
        return max(1, int(v * scale))
    
    def compute_effective_size(node: RetroSynthesisTree) -> tuple[int, int]:
        if not node.children:
            return width, height
        children_heights = [compute_effective_size(child)[1] for child in node.children]
        total_children_height = sum(children_heights) + y_margin * (len(node.children) - 1)
        children_widths = [compute_effective_size(child)[0] for child in node.children]
        max_child_width = max(children_widths) if children_widths else 0
        eff_height = max(height, total_children_height)
        eff_width = width + x_margin + max_child_width
        return eff_width, eff_height
    
    def add_positions(node: RetroSynthesisTree, x: int, y: int, positions: dict) -> None:
        positions[node.node_id] = (x, y)
        if not node.children:
            return
        children_heights = [compute_effective_size(child)[1] for child in node.children]
        total_children_height = sum(children_heights) + y_margin * (len(node.children) - 1)
        parent_mid_y = y + height // 2
        start_y = parent_mid_y - total_children_height // 2
        for i, child in enumerate(node.children):
            child_x = x + width + x_margin
            child_eff_height = children_heights[i]
            child_y_adjust = (child_eff_height - height) // 2
            child_y = start_y + child_y_adjust
            add_positions(child, child_x, child_y, positions)
            start_y += child_eff_height + y_margin

    eff_width, eff_height = compute_effective_size(tree)
    title_height = _s(80) if route_idx is not None else 0
    canvas_width = force_canvas_width if force_canvas_width else eff_width + 2 * x_margin
    canvas_height = force_canvas_height if force_canvas_height else eff_height + 2 * y_margin + title_height
    
    drawing = svgwrite.Drawing(size=(canvas_width, canvas_height), debug=False)

    positions = {}
    root_x = x_margin
    root_y = (canvas_height - height - title_height) // 2 + title_height
    add_positions(tree, root_x, root_y, positions)

    palette = DARK_PALETTE if theme == "dark" else LIGHT_PALETTE
    border_color = svgwrite.rgb(*[int(c * 255) for c in palette.border])
    text_color = svgwrite.rgb(*[int(c * 255) for c in palette.text])

    if route_idx is not None:
        drawing.add(drawing.text(
            f"Route {route_idx}", 
            insert=(canvas_width // 2, _s(45)), 
            text_anchor="middle", 
            fill=text_color, 
            font_size=_s(32), 
            font_family="Arial", 
            font_weight="bold"
        ))

    def draw_node_and_connections(node: RetroSynthesisTree) -> None:
        nx, ny = positions[node.node_id]
        node_group = drawing.g()
        b64_img = draw_molecule(node.smiles, (width, height), theme)
        node_group.add(drawing.image(
            href=f"data:image/png;base64,{b64_img}", 
            insert=(nx, ny), 
            size=(width, height)
        ))
        
        node_group.add(drawing.rect(
            insert=(nx, ny), 
            size=(width, height), 
            rx=_s(15), ry=_s(15), 
            fill="none", 
            stroke=border_color, 
            stroke_width=_s(3),
            class_="node-border"
        ))
        
        node_group.add(drawing.text(
            f"Compound ID: {node.node_id}", 
            insert=(nx + width // 2, ny + height + _s(22)), 
            text_anchor="middle", 
            fill=text_color, 
            font_size=_s(16), 
            font_family="Arial", 
            font_weight="bold"
        ))
        
        drawing.add(node_group)

        if node.children:
            parent_right_mid_x = nx + width
            parent_mid_y = ny + height // 2
            children_left_x = min(positions[child.node_id][0] for child in node.children)
            mid_x = parent_right_mid_x + (children_left_x - parent_right_mid_x) // 2
            
            drawing.add(drawing.line(
                start=(parent_right_mid_x, parent_mid_y), 
                end=(mid_x, parent_mid_y), 
                stroke=border_color, 
                stroke_width=_s(2)
            ))
            
            for child in node.children:
                child_x, child_y = positions[child.node_id]
                child_mid_y = child_y + height // 2
                path_data = f"M {mid_x},{parent_mid_y} L {mid_x},{child_mid_y} L {child_x},{child_mid_y}"
                drawing.add(drawing.path(d=path_data, fill="none", stroke=border_color, stroke_width=2))
                draw_node_and_connections(child)
            
            drawing.add(drawing.circle(center=(mid_x, parent_mid_y), r=_s(6), fill=border_color))

    draw_node_and_connections(tree)

    return cast(str, drawing.tostring())

def create_tree_from_path_string(path_string: str) -> RetroSynthesisTree:
    """Parse a dictionary-like string into a RetroSynthesisTree."""
    try:
        path_dict = json.loads(path_string.replace("'", '"'))
    except json.JSONDecodeError:
        path_dict = ast.literal_eval(path_string)

    retro_tree = RetroSynthesisTree()
    retro_tree.build_tree(path_dict=path_dict)
    return retro_tree


def draw_tree_from_path_string(
    path_string: str, 
    save_path: Path, 
    width: int = 360, 
    height: int = 260, 
    x_margin: int = 70, 
    y_margin: int = 40, 
    theme: str = "light", 
    scale: float = 1.0,
) -> str:
    """Generate SVG visualization from a path string."""
    assert theme in ["light", "dark"], f"Theme must be 'light' or 'dark', got '{theme}'"
    theme_typed = cast(ThemeType, theme)
    def _s(v: int) -> int:
        return max(1, int(v * scale))
    
    retro_tree = create_tree_from_path_string(path_string)
    svg_content = draw_tree_svg(
        retro_tree, 
        _s(width), 
        _s(height), 
        _s(x_margin), 
        _s(y_margin), 
        theme_typed, 
        scale=scale
    )
    step_x = _s(220)
    step_y = _s(140)
    font_size = _s(18)
    opacity = 0.18
    rotate = -35
    pattern_def = f"""
    <pattern id="ai-wm" patternUnits="userSpaceOnUse" width="{step_x}" height="{step_y}">
    <text x="{_s(15)}" y="{_s(45)}"
            font-family="Arial"
            font-size="{font_size}"
            fill="#808080"
            fill-opacity="{opacity}"
            transform="rotate({rotate} {step_x/2} {step_y/2})">
        AI-generated content
    </text>
    </pattern>
    """

    watermark_rect = '<rect x="0" y="0" width="100%" height="100%" fill="url(#ai-wm)" pointer-events="none"/>'

    if "</defs>" not in svg_content:
        start = svg_content.index(">") + 1
        svg_content = svg_content[:start] + "<defs></defs>" + svg_content[start:]
    defs_close = "</defs>"
    defs_end = svg_content.find(defs_close)
    if defs_end != -1:
        svg_content = svg_content[:defs_end] + pattern_def + svg_content[defs_end:]
        insert_pos = svg_content.find(defs_close) + len(defs_close)
        svg_content = svg_content[:insert_pos] + watermark_rect + svg_content[insert_pos:]
    

    svg_path = save_path.with_suffix(".svg")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg_content)
    
    # print(f"SVG saved to: {svg_path}")

    return svg_content

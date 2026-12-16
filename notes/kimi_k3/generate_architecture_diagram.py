#!/usr/bin/env python3
"""Generate publication-grade Kimi-K3 inference architecture diagram (SVG + high-res PNG/JPG).

Style modeled after the DeepSeek-V4.1-Flash / Inkling-2-Mini architecture diagrams in Poiesis:
- Clean white background, vibrant semantic color-coded modules, trapezoid projections,
  red KV/recurrent cache blocks with slot bars, dashed zoom-out connectors, and exact
  tensor names, shapes, dtypes, formulas, and byte accounting verified against:
  - moonshotai/Kimi-K3 config.json, configuration_kimi_k3.py, modeling_kimi_k3.py,
    modeling_kimi_linear.py, model.safetensors.index.json (497,220 tensors / 1,560.86 GB)
  - Kimi K3 Technical Report (arXiv:2607.24653)
"""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

W, H = 3600, 2980

FONT_SANS = '"PingFang SC", "SF Pro Display", "Helvetica Neue", Arial, sans-serif'
FONT_MONO = '"SF Mono", Menlo, Consolas, "PingFang SC", monospace'

# Semantic color palette (matching Poiesis architecture diagram series)
C_INK = "#1E293B"
C_MUTED = "#475569"
C_SUBTLE = "#64748B"

C_BLUE = "#5B7CFA"
C_BLUE_DARK = "#3B5BDB"
C_BLUE_LIGHT = "#EEF2FF"

C_ORANGE = "#F5931E"
C_ORANGE_DARK = "#D97706"
C_ORANGE_LIGHT = "#FFF8EB"

C_PERI = "#7492FA"
C_PERI_DARK = "#4C6EF5"
C_PERI_LIGHT = "#F0F4FF"

C_GREEN = "#7CB342"
C_GREEN_DARK = "#558B2F"
C_GREEN_LIGHT = "#F4FBE9"

C_TEAL = "#26B5AC"
C_TEAL_DARK = "#0F8B83"
C_TEAL_LIGHT = "#ECFEFC"

C_RED = "#E51C23"
C_RED_DARK = "#B91C1C"
C_PINK_BAR = "#FBB6B6"

C_INDIGO = "#5C6BC0"
C_INDIGO_DARK = "#3F51B5"
C_INDIGO_LIGHT = "#EEF0FF"

C_ROSE = "#D83B78"
C_ROSE_DARK = "#AD1F57"
C_ROSE_LIGHT = "#FFF1F6"

C_SKY = "#0EA5E9"
C_SKY_DARK = "#0369A1"
C_SKY_LIGHT = "#F0F9FF"

C_VIOLET = "#8B5CF6"
C_VIOLET_DARK = "#6D28D9"
C_VIOLET_LIGHT = "#F5F3FF"

C_AMBER = "#F59E0B"
C_EMERALD = "#10B981"
C_SLATE = "#334155"

MARKER_COLORS = {
    "blk": "#1E293B",
    "gray": "#64748B",
    "red": C_RED,
    "green": C_GREEN_DARK,
    "orange": C_ORANGE_DARK,
    "blue": C_BLUE_DARK,
    "peri": C_PERI_DARK,
    "teal": C_TEAL_DARK,
    "indigo": C_INDIGO_DARK,
    "rose": C_ROSE_DARK,
    "sky": C_SKY_DARK,
    "violet": C_VIOLET_DARK,
    "emerald": "#059669",
    "amber": "#B45309",
}


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


class SVGBuilder:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.defs: List[str] = []
        self.layers: dict[str, List[str]] = {
            "bg": [],
            "connectors": [],
            "panels": [],
            "shapes": [],
            "arrows": [],
            "labels": [],
        }
        self._init_defs()

    def _init_defs(self) -> None:
        for name, color in MARKER_COLORS.items():
            self.defs.append(
                f'<marker id="arr-{name}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                f'<path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="{color}"/></marker>'
            )

    def add(self, elem: str, layer: str = "shapes") -> None:
        self.layers[layer].append(elem)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = "#FFFFFF",
        stroke: str = "none",
        stroke_width: float = 1.5,
        rx: float = 8,
        dash: Optional[str] = None,
        opacity: float = 1.0,
        layer: str = "shapes",
    ) -> None:
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        op_attr = f' opacity="{opacity}"' if opacity < 1.0 else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" ry="{rx:.1f}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_width:.1f}"{d_attr}{op_attr}/>',
            layer=layer,
        )

    def text(
        self,
        x: float,
        y: float,
        content: str,
        *,
        size: float = 14,
        weight: str = "500",
        fill: str = C_INK,
        anchor: str = "middle",
        mono: bool = False,
        layer: str = "labels",
        baseline: str = "central",
    ) -> None:
        font = FONT_MONO if mono else FONT_SANS
        lines = str(content).split("\n")
        if len(lines) == 1:
            self.add(
                f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
                f'dominant-baseline="{baseline}" font-family="{esc(font)}" '
                f'font-size="{size:.1f}" font-weight="{weight}" fill="{fill}">'
                f"{esc(lines[0])}</text>",
                layer=layer,
            )
            return
        line_h = size * 1.28
        start_y = y if baseline == "hanging" else y - (len(lines) - 1) * line_h / 2
        for i, ln in enumerate(lines):
            self.add(
                f'<text x="{x:.1f}" y="{start_y + i * line_h:.1f}" text-anchor="{anchor}" '
                f'dominant-baseline="{baseline}" font-family="{esc(font)}" '
                f'font-size="{size:.1f}" font-weight="{weight}" fill="{fill}">'
                f"{esc(ln)}</text>",
                layer=layer,
            )

    def text_lines(
        self,
        x: float,
        y: float,
        lines: Sequence[str],
        *,
        size: float = 13.5,
        line_h: float = 19.5,
        weight: str = "500",
        fill: str = C_INK,
        anchor: str = "start",
        mono: bool = False,
        layer: str = "labels",
    ) -> None:
        for i, line in enumerate(lines):
            self.text(
                x,
                y + i * line_h,
                line,
                size=size,
                weight=weight,
                fill=fill,
                anchor=anchor,
                mono=mono,
                layer=layer,
                baseline="hanging",
            )

    def panel(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        *,
        color: str,
        fill: str = "#FFFFFF",
        subtitle: Optional[str] = None,
        dash: str = "10,6",
        title_size: float = 20.0,
    ) -> None:
        self.rect(
            x,
            y,
            w,
            h,
            fill=fill,
            stroke=color,
            stroke_width=2.2,
            rx=14,
            dash=dash,
            layer="panels",
        )
        self.text(
            x + 18,
            y + 24,
            title,
            size=title_size,
            weight="700",
            fill=color,
            anchor="start",
            layer="labels",
        )
        if subtitle:
            self.text(
                x + w - 18,
                y + 24,
                subtitle,
                size=12.6,
                weight="600",
                fill=C_MUTED,
                anchor="end",
                layer="labels",
            )

    def box(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        label: str,
        *,
        fill: str,
        text_color: str = "#FFFFFF",
        stroke: str = "none",
        stroke_width: float = 1.6,
        rx: float = 9,
        size: float = 14.0,
        weight: str = "700",
        sublabel: Optional[str] = None,
        sub_size: float = 11.0,
        sub_color: Optional[str] = None,
        dash: Optional[str] = None,
        layer: str = "shapes",
    ) -> Tuple[float, float, float, float]:
        x, y = cx - w / 2, cy - h / 2
        self.rect(
            x,
            y,
            w,
            h,
            fill=fill,
            stroke=stroke,
            stroke_width=stroke_width,
            rx=rx,
            dash=dash,
            layer=layer,
        )
        label_lines = label.split("\n")
        sub_lines = sublabel.split("\n") if sublabel else []
        if sub_lines:
            l_gap = size * 1.24
            s_gap = sub_size * 1.30
            block_gap = max(3.5, (size + sub_size) * 0.20)
            total_h = len(label_lines) * l_gap + len(sub_lines) * s_gap + block_gap
            cur_y = cy - total_h / 2 + l_gap / 2
            for ln in label_lines:
                self.text(cx, cur_y, ln, size=size, weight=weight, fill=text_color, layer="labels")
                cur_y += l_gap
            cur_y += block_gap - l_gap / 2 + s_gap / 2
            for sn in sub_lines:
                self.text(
                    cx,
                    cur_y,
                    sn,
                    size=sub_size,
                    weight="500",
                    fill=sub_color or text_color,
                    layer="labels",
                )
                cur_y += s_gap
        elif len(label_lines) > 1:
            l_gap = size * 1.30
            start_y = cy - (len(label_lines) - 1) * l_gap / 2
            for idx_l, ln in enumerate(label_lines):
                self.text(
                    cx,
                    start_y + idx_l * l_gap,
                    ln,
                    size=size,
                    weight=weight,
                    fill=text_color,
                    layer="labels",
                )
        else:
            self.text(cx, cy, label, size=size, weight=weight, fill=text_color, layer="labels")
        return (x, y, x + w, y + h)

    def trap(
        self,
        cx: float,
        cy: float,
        w_bot: float,
        w_top: float,
        h: float,
        label: str,
        *,
        fill: str,
        text_color: str = "#FFFFFF",
        stroke: str = "none",
        stroke_width: float = 1.5,
        size: float = 13.5,
        weight: str = "700",
        sublabel: Optional[str] = None,
        sub_size: float = 10.6,
    ) -> Tuple[float, float, float, float]:
        y_top = cy - h / 2
        y_bot = cy + h / 2
        pts = [
            (cx - w_top / 2, y_top),
            (cx + w_top / 2, y_top),
            (cx + w_bot / 2, y_bot),
            (cx - w_bot / 2, y_bot),
        ]
        p_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        self.add(
            f'<polygon points="{p_str}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_width:.1f}" stroke-linejoin="round"/>',
            layer="shapes",
        )
        if sublabel:
            self.text(cx, cy - h * 0.17, label, size=size, weight=weight, fill=text_color, layer="labels")
            self.text(cx, cy + h * 0.21, sublabel, size=sub_size, weight="500", fill=text_color, layer="labels")
        else:
            self.text(cx, cy, label, size=size, weight=weight, fill=text_color, layer="labels")
        return (cx - max(w_bot, w_top) / 2, y_top, cx + max(w_bot, w_top) / 2, y_bot)

    def circle_op(
        self,
        cx: float,
        cy: float,
        r: float,
        op: str,
        *,
        fill: str,
        stroke: str = "#1E293B",
        sym_color: str = "#FFFFFF",
        stroke_width: float = 1.8,
    ) -> None:
        self.add(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.1f}"/>',
            layer="shapes",
        )
        d = r * 0.54
        if op == "plus":
            self.add(
                f'<line x1="{cx-d:.1f}" y1="{cy:.1f}" x2="{cx+d:.1f}" y2="{cy:.1f}" '
                f'stroke="{sym_color}" stroke-width="2.4" stroke-linecap="round"/>'
                f'<line x1="{cx:.1f}" y1="{cy-d:.1f}" x2="{cx:.1f}" y2="{cy+d:.1f}" '
                f'stroke="{sym_color}" stroke-width="2.4" stroke-linecap="round"/>',
                layer="labels",
            )
        elif op == "mul":
            dm = r * 0.44
            self.add(
                f'<line x1="{cx-dm:.1f}" y1="{cy-dm:.1f}" x2="{cx+dm:.1f}" y2="{cy+dm:.1f}" '
                f'stroke="{sym_color}" stroke-width="2.4" stroke-linecap="round"/>'
                f'<line x1="{cx-dm:.1f}" y1="{cy+dm:.1f}" x2="{cx+dm:.1f}" y2="{cy-dm:.1f}" '
                f'stroke="{sym_color}" stroke-width="2.4" stroke-linecap="round"/>',
                layer="labels",
            )

    def arrow(
        self,
        pts: Sequence[Tuple[float, float]],
        *,
        color_key: str = "blk",
        width: float = 1.9,
        dash: Optional[str] = None,
        head_end: bool = True,
        head_start: bool = False,
        layer: str = "arrows",
    ) -> None:
        color = MARKER_COLORS[color_key]
        p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        me = f' marker-end="url(#arr-{color_key})"' if head_end else ""
        ms = f' marker-start="url(#arr-{color_key})"' if head_start else ""
        self.add(
            f'<polyline points="{p_str}" fill="none" stroke="{color}" '
            f'stroke-width="{width:.1f}" stroke-linejoin="round"{d_attr}{me}{ms}/>',
            layer=layer,
        )

    def zoom_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: str,
        dash: str = "8,6",
        width: float = 1.6,
        opacity: float = 0.70,
    ) -> None:
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width:.1f}" stroke-dasharray="{dash}" '
            f'opacity="{opacity:.2f}"/>',
            layer="connectors",
        )

    def kv_slots(
        self,
        cx: float,
        cy: float,
        *,
        bar_w: float = 12,
        bar_h: float = 28,
        left_n: int = 2,
        right_n: int = 2,
        fill: str = C_PINK_BAR,
        stroke: str = "#7F1D1D",
        gap: float = 0,
        dots_w: float = 28,
    ) -> Tuple[float, float, float, float]:
        total_w = (
            (left_n + right_n) * bar_w
            + max(0, left_n - 1) * gap
            + max(0, right_n - 1) * gap
            + (dots_w if right_n > 0 else 0)
        )
        x0 = cx - total_w / 2
        y0 = cy - bar_h / 2
        cur = x0
        for _ in range(left_n):
            self.rect(cur, y0, bar_w, bar_h, fill=fill, stroke=stroke, stroke_width=1.2, rx=1.5)
            cur += bar_w + gap
        if right_n > 0:
            self.text(cur + dots_w / 2, cy, "• • •", size=10.5, weight="700", fill=C_INK)
            cur += dots_w
            for _ in range(right_n):
                self.rect(cur, y0, bar_w, bar_h, fill=fill, stroke=stroke, stroke_width=1.2, rx=1.5)
                cur += bar_w + gap
        return (x0, y0, x0 + total_w, y0 + bar_h)

    def badge(
        self,
        cx: float,
        cy: float,
        text: str,
        *,
        fill: str,
        text_color: str = "#FFFFFF",
        stroke: str = "none",
        w: Optional[float] = None,
        h: float = 22,
        size: float = 11.0,
        rx: float = 11,
    ) -> None:
        bw = w if w is not None else max(44, len(text) * (size * 0.62) + 16)
        self.box(
            cx,
            cy,
            bw,
            h,
            text,
            fill=fill,
            text_color=text_color,
            stroke=stroke,
            stroke_width=1.2 if stroke != "none" else 0,
            rx=rx,
            size=size,
            weight="700",
        )

    def render(self) -> str:
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}">',
            "<defs>",
            *self.defs,
            "</defs>",
            f'<rect width="{self.width}" height="{self.height}" fill="#FFFFFF"/>',
        ]
        for layer in ("bg", "connectors", "panels", "shapes", "arrows", "labels"):
            parts.append(f'<g id="layer-{layer}">')
            parts.extend(self.layers[layer])
            parts.append("</g>")
        parts.append("</svg>")
        return "\n".join(parts)


# =============================================================================
# Section 0: Header & Full 93-Layer Hybrid + Block AttnRes Topology Strip
# =============================================================================


def draw_header_and_layer_map(svg: SVGBuilder) -> None:
    svg.text(
        W / 2,
        44,
        "Kimi-K3 推理架构全景图 (2.78T Total · 93L Hybrid KDA/MLA + Stable LatentMoE + 0.45B MoonViT-V2)",
        size=32.5,
        weight="800",
        fill="#0F172A",
    )

    pills = [
        ("Active: 103.0B Non-Embed / 104.2B (+LM-Head)", "#DBEAFE", "#1D4ED8"),
        ("93L = 1 Dense (L0) + 92 LatentMoE (896E Top-16 + 2 Shared)", "#FEF3C7", "#B45309"),
        ("Hybrid Attn: 69 KDA (3:1) + 24 Gated MLA (NoPE) · 1M Ctx", "#E0E7FF", "#3730A3"),
        ("Cache: 27 KiB/tok BF16 (13.5 KiB FP8) MLA + 414 MiB KDA", "#FEE2E2", "#B91C1C"),
        ("Quant: QAT MXFP4 Routed W (UE8M0/32) + BF16 Attn/Shared · 1.56 TB", "#DCFCE7", "#166534"),
    ]
    pill_ws = [374, 480, 466, 466, 518]
    gap = 14
    total_w = sum(pill_ws) + gap * (len(pills) - 1)
    x = (W - total_w) / 2
    for (txt, bg, fg), pw in zip(pills, pill_ws):
        svg.box(
            x + pw / 2,
            88,
            pw,
            30,
            txt,
            fill=bg,
            text_color=fg,
            stroke=fg,
            stroke_width=1.0,
            rx=15,
            size=12.6,
            weight="700",
        )
        x += pw + gap

    # Full 93-layer topology strip (y=118..286, h=168)
    sx, sy, sw, sh = 50, 118, 3500, 168
    svg.rect(sx, sy, sw, sh, fill="#F8FAFC", stroke="#CBD5E1", stroke_width=1.6, rx=12, layer="panels")
    svg.text(
        sx + 18,
        sy + 19,
        "全模型 93 层主干层级映射图 (L0–L92 · 0-based): 3:1 混合注意力 (69 KDA + 24 Gated MLA NoPE) × 8 个 Block AttnRes 块 (block_size = 12)",
        size=13.8,
        weight="700",
        fill=C_INK,
        anchor="start",
    )

    cw, cg = 31, 3
    blk_gap = 14
    total_strip_w = 93 * cw + 92 * cg + 7 * blk_gap  # 2883 + 276 + 98 = 3257
    x_start = (W - total_strip_w) / 2
    cy_cell = sy + 82
    ch_cell = 44

    def cell_x(i: int) -> float:
        return x_start + i * (cw + cg) + (i // 12) * blk_gap

    def draw_bracket(bx1: float, bx2: float, label: str, color: str, y_b: float) -> None:
        svg.add(
            f'<path d="M {bx1:.1f} {y_b+7:.1f} L {bx1:.1f} {y_b:.1f} L {bx2:.1f} {y_b:.1f} L {bx2:.1f} {y_b+7:.1f}" '
            f'fill="none" stroke="{color}" stroke-width="1.5"/>',
            layer="arrows",
        )
        svg.text((bx1 + bx2) / 2, y_b - 9, label, size=10.6, weight="700", fill=color)

    # 7 full 12-layer AttnRes blocks + 1 tail 9-layer block (L84..L92)
    for b in range(7):
        l_start = b * 12
        l_end = l_start + 11
        bx1 = cell_x(l_start)
        bx2 = cell_x(l_end) + cw
        draw_bracket(
            bx1,
            bx2,
            f"Block {b + 1} · L{l_start}–{l_end} (9 KDA + 3 MLA → B{b + 1})",
            C_INDIGO_DARK if b % 2 == 0 else C_BLUE_DARK,
            sy + 48,
        )
    draw_bracket(
        cell_x(84),
        cell_x(92) + cw,
        "Tail · L84–92 (6 KDA + 3 MLA → OutRes)",
        C_RED_DARK,
        sy + 48,
    )

    # B0 commit marker before L0
    b0_x = cell_x(0) - 9
    svg.add(
        f'<line x1="{b0_x:.1f}" y1="{sy+54:.1f}" x2="{b0_x:.1f}" y2="{sy+114:.1f}" '
        f'stroke="{C_INDIGO_DARK}" stroke-width="1.8" stroke-dasharray="4,3"/>',
        layer="arrows",
    )
    svg.badge(b0_x, sy + 123, "B0", fill=C_INDIGO_DARK, w=26, h=17, size=9.6, rx=7)

    # B1..B7 commit markers in the 14px block gaps before L12, 24, ..., 84
    for b in range(1, 8):
        cut_x = (cell_x(b * 12 - 1) + cw + cell_x(b * 12)) / 2
        svg.add(
            f'<line x1="{cut_x:.1f}" y1="{sy+54:.1f}" x2="{cut_x:.1f}" y2="{sy+114:.1f}" '
            f'stroke="{C_INDIGO_DARK}" stroke-width="1.8" stroke-dasharray="4,3"/>',
            layer="arrows",
        )
        svg.badge(cut_x, sy + 123, f"B{b}", fill=C_INDIGO_DARK, w=26, h=17, size=9.6, rx=7)

    # OutRes marker after L92
    out_x = cell_x(92) + cw + 9
    svg.add(
        f'<line x1="{out_x:.1f}" y1="{sy+54:.1f}" x2="{out_x:.1f}" y2="{sy+114:.1f}" '
        f'stroke="{C_RED_DARK}" stroke-width="1.8" stroke-dasharray="4,3"/>',
        layer="arrows",
    )
    svg.badge(out_x, sy + 123, "Out(9)", fill=C_RED_DARK, w=46, h=17, size=9.2, rx=7)

    # 1-based full_attn_layers = [4, 8, ..., 92, 93] -> 0-based {3, 7, ..., 91, 92}
    mla_layers = {i for i in range(3, 92, 4)} | {92}

    for i in range(93):
        cx = cell_x(i) + cw / 2
        if i == 0:
            fill, tc, stroke, mode = C_SLATE, "#FFFFFF", "#0F172A", "K·Dns"
        elif i == 92:
            fill, tc, stroke, mode = "#DC2626", "#FFFFFF", "#991B1B", "MLA*"
        elif i in mla_layers:
            fill, tc, stroke, mode = C_ORANGE, "#FFFFFF", C_ORANGE_DARK, "MLA"
        else:
            fill, tc, stroke, mode = C_TEAL, "#FFFFFF", C_TEAL_DARK, "KDA"

        svg.box(
            cx,
            cy_cell,
            cw,
            ch_cell,
            f"L{i}",
            fill=fill,
            text_color=tc,
            stroke=stroke,
            stroke_width=1.2,
            rx=4.5,
            size=9.5,
            sublabel=mode,
            sub_size=8.0,
            sub_color=tc,
        )
        if i == 0:
            svg.badge(cx, cy_cell - ch_cell / 2 - 2, "D", fill=C_ROSE, w=16, h=14, size=8.8, rx=6)

    # Legend strip at y = sy + 150
    legend_items = [
        (C_SLATE, "#0F172A", "L0: KDA + Dense SiTU MLP (33,792 · BF16 · [D])"),
        (C_TEAL, C_TEAL_DARK, "KDA + LatentMoE (68L: L1–2, L4–6, …, L88–90 · O(1) 线性状态)"),
        (C_ORANGE, C_ORANGE_DARK, "Periodic Gated MLA NoPE + LatentMoE (23L: 每第 4 层 L3,7,…,91)"),
        ("#DC2626", "#991B1B", "L92: 末尾连续全局 Gated MLA* (与 L91 背靠背)"),
        (C_INDIGO_DARK, "#312E81", "B0–B7: Block AttnRes 提交边界 (L0 存 Embed, 每 12L 存块和, 终态 9 路融合)"),
    ]
    lx = sx + 32
    ly = sy + 150
    for fill, stroke, lbl in legend_items:
        svg.rect(lx, ly - 7, 15, 14, fill=fill, stroke=stroke, stroke_width=1.2, rx=3)
        svg.text(lx + 21, ly, lbl, size=11.6, weight="600", fill=C_INK, anchor="start")
        est_w = sum(11.8 if ord(ch) > 127 else 6.6 for ch in lbl)
        lx += 21 + est_w + 22


# =============================================================================
# Section 1: Left Column (Router, SiTU-GLU, LatentMoE, Block AttnRes, Infra, MoonViT-V2)
# =============================================================================


def draw_left_column(svg: SVGBuilder) -> None:
    # =========================================================================
    # L1a: Router (KimiMoEGate)  (x=50..600, y=306..846)
    # =========================================================================
    svg.panel(50, 306, 550, 540, "Router (KimiMoEGate)", color=C_TEAL_DARK, subtitle="sigmoid · noaux_tc · 896E Top-16")

    rx = 420
    lx = 228

    svg.arrow([(rx, 830), (rx, 798)], color_key="blk")
    svg.text(rx + 80, 818, "mlp_in [T,7168] BF16", size=10.4, mono=True, fill=C_INK)

    svg.trap(
        rx,
        774,
        228,
        180,
        46,
        "Linear (gate.weight · BF16)",
        sublabel="[896, 7168] → FP32 Matmul",
        fill=C_TEAL,
        stroke=C_TEAL_DARK,
        size=12.4,
        sub_size=10.2,
    )
    svg.arrow([(rx, 751), (rx, 716)], color_key="blk")
    svg.text(rx + 92, 734, "logits [T,896] FP32", size=10.4, mono=True, fill=C_INK)

    svg.box(rx, 696, 172, 38, "Sigmoid", fill=C_TEAL, stroke=C_TEAL_DARK, size=14.0)
    svg.arrow([(rx, 677), (rx, 526)], color_key="blk")
    svg.text(rx + 74, 604, "unbiased scores\n[T, 896] FP32", size=10.4, mono=True, fill=C_MUTED)

    # Branch left from Sigmoid output at y=664 (well above bottom-left info box y=706)
    svg.arrow([(rx, 664), (lx, 664), (lx, 602)], color_key="blk")

    svg.box(
        116,
        626,
        122,
        56,
        "e_score_bias",
        sublabel="[896] F32\n分位数负载均衡",
        fill="#CCFBF1",
        text_color=C_TEAL_DARK,
        stroke=C_TEAL_DARK,
        stroke_width=1.4,
        size=11.6,
        sub_size=9.6,
        rx=8,
    )
    svg.arrow([(116, 598), (116, 586), (lx - 16, 586)], color_key="teal")

    svg.circle_op(lx, 586, 14, "plus", fill=C_TEAL, stroke=C_TEAL_DARK)
    svg.arrow([(lx, 572), (lx, 526)], color_key="blk")
    svg.text(lx + 62, 548, "choice [T,896]", size=10.0, mono=True, fill=C_MUTED)

    svg.box(
        lx,
        504,
        156,
        42,
        "TopK (k = 16)",
        sublabel="flat n_group = 1",
        fill=C_TEAL,
        stroke=C_TEAL_DARK,
        size=13.4,
        sub_size=10.2,
    )
    svg.arrow([(lx, 483), (lx, 366)], color_key="blk")
    svg.text(lx - 52, 412, "topk_idx", size=12.0, mono=True, weight="700", fill=C_INK)
    svg.text(lx + 58, 412, "[T,16] INT64", size=10.8, mono=True, fill=C_INK)
    svg.arrow([(lx + 78, 504), (rx - 74, 504)], color_key="blk")

    svg.box(rx, 504, 144, 40, "Gather", fill=C_TEAL, stroke=C_TEAL_DARK, size=14.0)
    svg.arrow([(rx, 484), (rx, 460)], color_key="blk")
    svg.text(rx + 66, 472, "[T,16] FP32", size=10.2, mono=True, fill=C_MUTED)

    svg.box(rx, 442, 164, 34, "/= (sum + 1e-20)", fill=C_TEAL, stroke=C_TEAL_DARK, size=12.4)
    svg.arrow([(rx, 425), (rx, 406)], color_key="blk")

    svg.box(rx, 388, 164, 32, "× 1.0 (scale)", fill=C_TEAL_DARK, stroke="#115E59", size=12.8)
    svg.arrow([(rx, 372), (rx, 346)], color_key="blk")
    svg.text(rx + 88, 356, "topk_w [T,16] FP32", size=10.8, mono=True, weight="600", fill=C_INK)

    # Bottom-left info box (y=704..832, clears bias box y=654!)
    svg.rect(66, 704, 224, 128, fill=C_TEAL_LIGHT, stroke=C_TEAL, stroke_width=1.2, rx=8)
    svg.text_lines(
        76,
        714,
        [
            "• 路由输入为全宽 7168 (下投影前)",
            "• 896 专家单组扁平 Top-16 (1.79%)",
            "• noaux_tc 无辅助 Loss 均衡偏置",
            "• 分位数负载均衡防大规模路由塌缩",
            "• Gather 取无偏 Sigmoid 分数再归一",
        ],
        size=10.8,
        line_h=21.6,
        fill=C_INK,
    )

    # =========================================================================
    # L1b: Bounded SiTU-GLU Expert / MLP (SituAndMul)  (x=630..1310, y=306..846)
    # =========================================================================
    svg.panel(
        630,
        306,
        680,
        540,
        "Bounded SiTU-GLU Expert (SituAndMul)",
        color=C_GREEN_DARK,
        subtitle="β₁ = 4.0 · β₂ = 25.0 · MXFP4 W",
    )

    ux = 804
    gx = 1126

    svg.arrow([(965, 830), (965, 788)], color_key="blk", head_end=False)
    svg.text(1078, 816, "x_lat [M_e, 3584] BF16/MXFP8", size=10.8, mono=True, fill=C_INK)
    svg.arrow([(965, 788), (ux, 788), (ux, 760)], color_key="blk")
    svg.arrow([(965, 788), (gx, 788), (gx, 760)], color_key="blk")

    svg.trap(
        ux,
        734,
        228,
        186,
        48,
        "Linear (w3 · up · MXFP4)",
        sublabel="3584 → 3072 (U8 [3072,1792])",
        fill=C_GREEN,
        stroke=C_GREEN_DARK,
        size=12.8,
        sub_size=10.0,
    )
    svg.trap(
        gx,
        734,
        228,
        186,
        48,
        "Linear (w1 · gate · MXFP4)",
        sublabel="3584 → 3072 (U8 [3072,1792])",
        fill=C_GREEN,
        stroke=C_GREEN_DARK,
        size=12.8,
        sub_size=10.0,
    )

    svg.arrow([(ux, 710), (ux, 676)], color_key="blk")
    svg.arrow([(gx, 710), (gx, 676)], color_key="blk")
    svg.text(ux - 98, 692, "up [M_e,3072]", size=10.4, mono=True, fill=C_INK)
    svg.text(gx + 96, 692, "g [M_e,3072]", size=10.4, mono=True, fill=C_INK)

    svg.box(
        ux,
        650,
        224,
        48,
        "25 · tanh(up / 25)",
        sublabel="FP32 · linear_beta = 25.0",
        fill="#A3D95B",
        text_color="#1A2E05",
        stroke=C_GREEN_DARK,
        size=12.8,
        sub_size=10.2,
    )
    svg.box(
        gx,
        650,
        252,
        48,
        "4 · tanh(g / 4) · σ(g)",
        sublabel="FP32 · beta = 4.0 (SiTU Gate)",
        fill="#A3D95B",
        text_color="#1A2E05",
        stroke=C_GREEN_DARK,
        size=12.8,
        sub_size=10.2,
    )

    svg.arrow([(ux, 626), (ux, 578)], color_key="blk")
    svg.arrow([(gx, 626), (gx, 560), (ux + 18, 560)], color_key="blk")
    svg.text(978, 576, "situ_a ∈ (-4, 4) ⊙ up ∈ (-25, 25) → (-100, 100)", size=10.2, mono=True, fill=C_GREEN_DARK)

    svg.circle_op(ux, 560, 16, "mul", fill=C_GREEN, stroke=C_GREEN_DARK)
    svg.arrow([(ux, 544), (ux, 496)], color_key="blk")
    svg.text(ux + 80, 520, "[M_e, 3072]\nBF16/MXFP8", size=10.4, mono=True, fill=C_INK)

    svg.trap(
        ux,
        468,
        186,
        232,
        48,
        "Linear (w2 · down · MXFP4)",
        sublabel="3072 → 3584 (U8 [3584,1536])",
        fill=C_GREEN,
        stroke=C_GREEN_DARK,
        size=12.8,
        sub_size=10.0,
    )
    svg.arrow([(ux, 444), (ux, 356)], color_key="blk")
    svg.text(ux + 76, 384, "y_e [M_e, 3584] BF16", size=11.0, mono=True, weight="600", fill=C_INK)

    # Right spec card (y=350..540 — cleanly above y=560 horizontal arrow!)
    svg.rect(960, 350, 332, 188, fill=C_GREEN_LIGHT, stroke=C_GREEN, stroke_width=1.4, rx=10)
    svg.text_lines(
        974,
        360,
        [
            "• 路由专家 (L1–92 · 896E/层):",
            "  3584→3072→3584 · 33.03M / 17.55 MB",
            "  MXFP4 E2M1 + group=32 UE8M0 scale",
            "• 共享专家 (L1–92 · 2 融合 · BF16):",
            "  7168→6144→7168 · 132.12M / 层",
            "• L0 稠密 MLP (KimiMLP · BF16):",
            "  7168→33,792→7168 · 0.727B",
            "• 双软截断防 93 层 FP4/FP8 激活溢出",
        ],
        size=11.2,
        line_h=21.6,
        fill=C_INK,
    )

    # =========================================================================
    # L2: Stable LatentMoE Layer (L1–L92)  (x=50..1310, y=876..1326)
    # =========================================================================
    svg.panel(
        50,
        876,
        1260,
        450,
        "Stable LatentMoE Layer (L1–L92 · KimiSparseMoeBlock)",
        color=C_BLUE_DARK,
        subtitle="7168 → 3584 Latent · 896E Top-16 + 2 Shared",
    )

    # Bottom input bus at y=1298
    svg.arrow([(556, 1318), (556, 1296)], color_key="blk", head_end=False)
    svg.text(650, 1310, "mlp_in [T, 7168] BF16", size=11.4, mono=True, fill=C_INK)
    svg.arrow([(556, 1296), (196, 1296), (196, 1266)], color_key="blk")
    svg.arrow([(556, 1296), (556, 1266)], color_key="blk")
    svg.arrow([(556, 1296), (890, 1296), (890, 1172)], color_key="blk")

    # Left: Router Gate (full width 7168)
    svg.box(
        196,
        1236,
        220,
        54,
        "Router (KimiMoEGate)",
        sublabel="7168 → 896 · Top-16 active",
        fill=C_TEAL,
        stroke=C_TEAL_DARK,
        size=13.0,
        sub_size=10.6,
    )
    svg.arrow([(196, 1209), (196, 1114), (334, 1114)], color_key="teal", dash="5,4", width=1.8)
    svg.text(258, 1098, "topk_idx, w [T,16]", size=10.2, mono=True, weight="700", fill=C_TEAL_DARK)

    # Center: Latent Down -> MoonEP Dispatch -> 896 Routed Experts -> Latent Norm -> Up
    svg.trap(
        556,
        1240,
        244,
        196,
        46,
        "routed_expert_down_proj",
        sublabel="7168 → 3584 (BF16 · 减半通信)",
        fill=C_PERI,
        stroke=C_PERI_DARK,
        size=12.4,
        sub_size=10.2,
    )
    svg.arrow([(556, 1217), (556, 1196)], color_key="peri")
    svg.badge(556, 1184, "MoonEP Dispatch [T, 3584] · 2× 省 All-to-All", fill="#DBEAFE", text_color="#1E40AF", stroke=C_BLUE_DARK, w=290, h=22, size=10.2)
    svg.arrow([(556, 1173), (556, 1158)], color_key="blk")

    # 896 Routed Experts sub-box (x=336..776, y=1066..1156)
    svg.rect(336, 1066, 440, 90, fill="#F8FAFC", stroke=C_BLUE, stroke_width=1.6, rx=10, dash="7,4")
    svg.text(350, 1082, "896 Routed Experts (MXFP4 · Latent 3584 · Top-16)", size=11.4, weight="700", fill=C_BLUE_DARK, anchor="start")
    svg.box(406, 1122, 106, 38, "E0 (SiTU)", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.0)
    svg.box(526, 1122, 106, 38, "E1 (SiTU)", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.0)
    svg.text(612, 1122, "• • •", size=15.0, weight="800", fill=C_INK)
    svg.box(704, 1122, 116, 38, "E895 (SiTU)", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.0)

    svg.arrow([(556, 1066), (556, 1044)], color_key="blk")
    svg.text(650, 1054, "∑ w_i·y_i [T, 3584]", size=10.2, mono=True, fill=C_MUTED)

    svg.box(
        556,
        1026,
        304,
        34,
        "routed_expert_norm (RMSNorm 3584)",
        fill=C_PERI_DARK,
        stroke="#3730A3",
        size=11.8,
    )
    svg.arrow([(556, 1009), (556, 988)], color_key="peri")

    svg.trap(
        556,
        964,
        196,
        244,
        44,
        "routed_expert_up_proj",
        sublabel="3584 → 7168 (BF16)",
        fill=C_PERI,
        stroke=C_PERI_DARK,
        size=12.4,
        sub_size=10.2,
    )

    # Right branch: 2 Shared Experts (full width 7168, BF16)
    svg.rect(800, 1042, 180, 128, fill=C_GREEN_LIGHT, stroke=C_BLUE, stroke_width=1.6, rx=10, dash="7,4")
    svg.text(890, 1060, "2 Shared (BF16)", size=12.0, weight="700", fill=C_BLUE_DARK)
    svg.box(
        890,
        1114,
        156,
        66,
        "Shared KimiMLP",
        sublabel="7168 → 6144 → 7168\nSiTU-GLU (全宽并行)",
        fill=C_GREEN,
        stroke=C_GREEN_DARK,
        size=12.2,
        sub_size=9.8,
    )

    # Combine + at (720, 916)
    svg.circle_op(720, 916, 15, "plus", fill=C_BLUE, stroke=C_BLUE_DARK)
    svg.arrow([(556, 942), (556, 916), (703, 916)], color_key="blk")
    svg.arrow([(890, 1042), (890, 916), (737, 916)], color_key="blk")
    svg.arrow([(720, 901), (720, 882)], color_key="blk")
    svg.text(812, 892, "moe_out [T,7168] BF16", size=10.8, mono=True, fill=C_INK)

    # Right summary card
    svg.rect(1002, 922, 288, 384, fill=C_BLUE_LIGHT, stroke=C_BLUE, stroke_width=1.4, rx=10)
    svg.text(1018, 942, "Stable LatentMoE 关键核算", size=13.5, weight="700", fill=C_BLUE_DARK, anchor="start")
    svg.text_lines(
        1018,
        964,
        [
            "• 适用层: L1–L92 (共 92 层)",
            "• 每层总参数: 29.785B",
            "  - 896 路由专家: 29.595B (MXFP4)",
            "  - 2 共享专家:   132.12M (BF16)",
            "  - Down/Up/Norm:  51.38M (BF16)",
            "  - Router Gate:    6.42M (BF16/F32)",
            "• 92 层 MoE 合计: 2.740T",
            "  (占全模型参数 98.57%)",
            "• 每 Token 激活: 718.4M / 层",
            "  (16×33.03M 路由 + 189.9M 共享/潜)",
            "• Latent 3584 收益:",
            "  - 专家权重 & EP 通信均减半 (2×)",
            "  - Post-Expert RMSNorm 稳态输出",
            "  - 配合 SiTU 实现 ~2.5× 扩展效率",
        ],
        size=11.3,
        line_h=23.2,
        fill=C_INK,
    )

    # Zoom connectors from L2 up to L1a & L1b
    svg.zoom_line(196, 1209, 50, 846, color=C_TEAL_DARK, dash="7,5")
    svg.zoom_line(306, 1209, 600, 846, color=C_TEAL_DARK, dash="7,5")
    svg.zoom_line(406, 1066, 630, 846, color=C_GREEN_DARK, dash="7,5")
    svg.zoom_line(704, 1066, 1310, 846, color=C_GREEN_DARK, dash="7,5")

    # =========================================================================
    # L3: Block Attention Residuals (Block AttnRes)  (x=50..1310, y=1356..1846)
    # =========================================================================
    svg.panel(
        50,
        1356,
        1260,
        490,
        "Block Attention Residuals (Block AttnRes · _apply_attn_res)",
        color=C_INDIGO_DARK,
        subtitle="attn_res_block_size = 12 · 8 Committed Blocks + Partial Sum · FP32 Softmax",
    )

    # Left half: _apply_attn_res formula & dataflow (x=72..674, y=1404..1826)
    svg.rect(72, 1404, 602, 422, fill="#FAF9FF", stroke=C_INDIGO, stroke_width=1.5, rx=10, dash="6,4")
    svg.text(88, 1424, "深度注意力残差融合 (_apply_attn_res · 替代固定残差相加)", size=13.2, weight="700", fill=C_INDIGO_DARK, anchor="start")

    # Block bank visualization
    bx_start = 94
    blocks_lbl = ["B0\nEmbed", "B1\nL0–11", "B2\nL12–23", "•••", "B7\nL72–83", "Partial\nprefix_sum"]
    for idx_b, bl in enumerate(blocks_lbl):
        bx_c = bx_start + idx_b * 93 + 42
        if bl == "•••":
            svg.text(bx_c, 1474, "• • •", size=14.0, weight="800", fill=C_INDIGO_DARK)
        else:
            b_fill = C_ORANGE if "Partial" in bl else C_INDIGO
            b_stk = C_ORANGE_DARK if "Partial" in bl else C_INDIGO_DARK
            l1, l2 = bl.split("\n")
            svg.box(bx_c, 1474, 84, 48, l1, sublabel=l2, fill=b_fill, stroke=b_stk, size=11.4, sub_size=9.2, rx=7)

    svg.text(373, 1514, "v = cat([B0..B_{k-1}, prefix_sum], dim=1) → [N, k+1, 7168] → v_float (FP32)", size=10.2, mono=True, weight="700", fill=C_INK)

    # Two parallel boxes below: RMSNorm Keys & Fused Pseudo-Query
    svg.arrow([(264, 1524), (264, 1546)], color_key="indigo")
    svg.arrow([(536, 1524), (536, 1656)], color_key="indigo", dash="5,4")
    svg.text(602, 1590, "未归一化 v_float\n[N, k+1, 7168]", size=9.8, mono=True, weight="700", fill=C_INDIGO_DARK)

    svg.box(
        264,
        1576,
        304,
        56,
        "RMS-Normalized Keys (FP32)",
        sublabel="k = v_float · rsqrt(mean(v_float², -1) + 1e-5)",
        fill="#E0E7FF",
        text_color="#1E1B4B",
        stroke=C_INDIGO_DARK,
        size=11.6,
        sub_size=9.6,
    )
    svg.arrow([(264, 1604), (264, 1630)], color_key="indigo")

    svg.box(
        264,
        1664,
        344,
        62,
        "深度打分 & Softmax (FP32)",
        sublabel="w_q = norm.weight(F32) ⊙ proj.weight[0](F32) [7168]\nprobs = Softmax(∑_d (k ⊙ w_q), dim=-1) [N,1,k+1]",
        fill=C_INDIGO,
        stroke=C_INDIGO_DARK,
        size=11.8,
        sub_size=9.5,
    )
    svg.arrow([(436, 1664), (484, 1664)], color_key="indigo")

    svg.box(
        572,
        1688,
        172,
        62,
        "加权聚合 (FP32→BF16)",
        sublabel="h = (probs @ v_float)\n→ [N, 7168] BF16",
        fill=C_INDIGO_DARK,
        stroke="#312E81",
        size=11.4,
        sub_size=9.8,
    )

    svg.rect(90, 1738, 566, 74, fill="#EEF2FF", stroke="#C7D2FE", stroke_width=1.2, rx=8)
    svg.text_lines(
        102,
        1748,
        [
            "• 关键源码细节: 仅对 Key 做 RMSNorm 打分，Value 直接使用未归一化的 v_float 加权求和",
            "• 内存 O(N·d): 全 93 层仅维护 8 个已提交块 (B0..B7) + 1 个当前块内累加和 prefix_sum",
            "• 消除 93 层深 PreNorm 隐状态幅值爆炸与浅层信号稀释，显著提升 2.8T 训练稳定性",
        ],
        size=10.8,
        line_h=20.0,
        fill=C_INK,
    )

    # Right half: Intra-Layer Dual AttnRes & 12-Layer Commit Schedule (x=694..1288, y=1404..1826)
    svg.rect(694, 1404, 594, 422, fill="#FFFFFF", stroke=C_INDIGO, stroke_width=1.5, rx=10)
    svg.text(712, 1424, "KimiDecoderLayer 层内执行流 (_forward_attn_residual)", size=13.2, weight="700", fill=C_INDIGO_DARK, anchor="start")

    steps_ar = [
        ("① self_attention_res (k > 0 执行 · L0 跳过)", "L0 进入时 block_residual 为空(0块)，直接透传 inputs_embeds；L1–92 融合 [B₀..B_{k-1}, prefix_sum]", "#EEF2FF", C_INDIGO_DARK, C_INDIGO_DARK),
        ("② 12 层块边界提交 (if layer_idx % 12 == 0)", "L0 提交 B0=Embed；L12/24/36/48/60/72/84 提交 B1..B7 (=12层块和)，并重置 prefix_sum = None", "#FEF3C7", "#92400E", C_ORANGE_DARK),
        ("③ input_layernorm → SelfAttn (KDA / Gated MLA)", "子层输出写入块内累加和: prefix_sum = attn_out (边界层) 或 prefix_sum + attn_out", C_TEAL_LIGHT, C_TEAL_DARK, C_TEAL_DARK),
        ("④ mlp_res → post_attention_layernorm → MoE / L0 MLP", "再次执行 _apply_attn_res 混合 [B₀..B_{k}, prefix_sum]；FFN 输出累加至 prefix_sum", C_GREEN_LIGHT, C_GREEN_DARK, C_GREEN_DARK),
        ("⑤ L92 后 output_attn_res → model.norm → lm_head", "终态融合 8 个已提交块 [B0..B7] + 尾部 9 层和 sum(L84–92) = 9 路深度表征 (FP32)", "#FFE4E6", C_RED_DARK, C_RED),
    ]
    sy_ar = 1446
    for idx_s, (st_title, st_sub, st_bg, st_fg, st_stk) in enumerate(steps_ar):
        svg.box(
            991,
            sy_ar + 30,
            558,
            58,
            st_title,
            sublabel=st_sub,
            fill=st_bg,
            text_color=st_fg,
            stroke=st_stk,
            stroke_width=1.4,
            rx=8,
            size=11.8,
            sub_size=9.7,
        )
        if idx_s < len(steps_ar) - 1:
            svg.arrow([(991, sy_ar + 59), (991, sy_ar + 74)], color_key="indigo", width=1.6)
        sy_ar += 74

    # =========================================================================
    # L4: Infra & Systems Co-Design  (x=50..1310, y=1876..2312)
    # =========================================================================
    svg.panel(
        50,
        1876,
        1260,
        436,
        "Infra & Systems Co-Design (FlashKDA · MoonEP · QAT MXFP4×MXFP8)",
        color=C_ROSE_DARK,
        subtitle="软硬件协同支撑 2.78T / 1M 上下文训练与高吞吐推理",
    )

    infra_cards = [
        (
            72,
            "FlashKDA · CUTLASS 高性能线性算子",
            C_TEAL_LIGHT,
            C_TEAL_DARK,
            [
                "• 双模式自动切换 (modeling_kimi_linear):",
                "  - Prefill / Train: chunk_kda (分块 WY 并行)",
                "  - Decode (q_len=1): fused_recurrent_kda",
                "• 核内全融合优化:",
                "  - Q/K per-head L2Norm (use_qk_l2norm)",
                "  - 有界门控 -5·σ(exp(A_log)⊙(g+dt_bias))",
                "  - β = σ(b_proj) + transpose_state_layout",
                "• 支持变长打包 cu_seqlens (零 Padding)",
                "• 实测 H20 Prefill 较 Triton 基线提速 1.7–2.2×",
                "• 配套 KCP (KDA Context Parallelism) 切分 1M",
            ],
        ),
        (
            482,
            "MoonEP · 万亿级稀疏 MoE 通信库",
            C_BLUE_LIGHT,
            C_BLUE_DARK,
            [
                "• 专为 16/896 极致稀疏 LatentMoE 设计:",
                "  - Dispatch/Combine 仅传输 3584 潜向量",
                "  - 较全宽 7168 减少 50% NVLink/RDMA 流量",
                "• 零拷贝静态 Shape 通信:",
                "  - 消除动态路由导致的 Host-Device 同步阻塞",
                "  - 计算与 All-to-All 通信流水线深度重叠",
                "• 动态冗余专家 & 远程预取:",
                "  - 运行时按负载复制热点专家缓解长尾延迟",
                "• 典型生产拓扑 (vLLM / SGLang):",
                "  - 2×8×B200/H200 或 4×8×H20 (TP8 / EP32–64)",
            ],
        ),
        (
            892,
            "原生 QAT MXFP4 × MXFP8 精度策略",
            C_ROSE_LIGHT,
            C_ROSE_DARK,
            [
                "• SFT 阶段起全程量化感知训练 (QAT):",
                "  - format: compressed-tensors mxfp4-pack",
                "  - 权重 MXFP4 E2M1 + group_size=32 UE8M0",
                "  - 激活 MXFP8 E4M3 (宽硬件兼容 SM90/100)",
                "• 精准分层量化边界 (config.json ignore):",
                "  - MXFP4: 仅 92×896 路由专家 w1/w2/w3",
                "  - BF16 保留: self_attn (KDA+MLA), L0 mlp,",
                "    shared_experts, down/up_proj, lm_head,",
                "    vision_tower, mm_projector",
                "• FP32 关键标量: conv1d, dt_bias, A_log, o_norm",
            ],
        ),
    ]
    for cx0, c_title, c_bg, c_col, c_lines in infra_cards:
        svg.rect(cx0, 1924, 394, 366, fill=c_bg, stroke=c_col, stroke_width=1.6, rx=10)
        svg.box(cx0 + 197, 1948, 370, 32, c_title, fill=c_col, text_color="#FFFFFF", rx=7, size=12.4)
        svg.text_lines(cx0 + 16, 1976, c_lines, size=11.4, line_h=30.0, fill=C_INK)

    # =========================================================================
    # L5: MoonViT-V2 + PatchMergerMLPV2 (0.45B)  (x=50..1310, y=2342..2922)
    # =========================================================================
    svg.panel(
        50,
        2342,
        1260,
        580,
        "MoonViT-V2 + PatchMergerMLPV2 (0.45B · 原生多模态视觉编码器)",
        color=C_SKY_DARK,
        subtitle="27L ViT (401.2M) + sd2_tpool + PatchMergerV2 (46.1M) → 7168",
    )

    # Left column inside L5 (vx1 = 212)
    vx1 = 212
    svg.box(
        vx1,
        2850,
        244,
        50,
        "Image / Video Input",
        sublabel="≤65,536 patches/img · 8fps · [-1,1]",
        fill=C_SKY_LIGHT,
        text_color=C_SKY_DARK,
        stroke=C_SKY,
        size=12.8,
        sub_size=10.2,
    )
    svg.arrow([(vx1, 2825), (vx1, 2792)], color_key="sky")
    svg.box(
        vx1,
        2764,
        244,
        50,
        "navit_patchify (14×14×3)",
        sublabel="pixel_values [L_p, 3, 14, 14] BF16",
        fill=C_SKY,
        stroke=C_SKY_DARK,
        size=12.4,
        sub_size=10.2,
    )
    svg.arrow([(vx1, 2739), (vx1, 2706)], color_key="sky")
    svg.box(
        vx1,
        2672,
        252,
        64,
        "MoonVision3dPatchEmbed",
        sublabel="Conv2d(3→1024, k=14, no bias)\n+ 2D Interp[64,64] + 1D SinCos(t≤4)",
        fill=C_SKY_DARK,
        stroke="#0C4A6E",
        size=12.0,
        sub_size=9.4,
    )

    # Clean route outside ViT box into bottom of norm0
    svg.arrow([(vx1, 2641), (vx1, 2582), (376, 2582), (376, 2864), (618, 2864), (618, 2848)], color_key="sky")
    svg.text(294, 2566, "[L_p, 1024] BF16", size=11.4, mono=True, fill=C_INK)

    # Vision spec card (top-left of L5)
    svg.rect(76, 2398, 284, 144, fill=C_SKY_LIGHT, stroke=C_SKY, stroke_width=1.2, rx=8)
    svg.text_lines(
        88,
        2408,
        [
            "• 27L MoonViT-V2 (无对比预训练 NTP 直训)",
            "• hidden = 1024 · qkv_hidden = 1536 (扩展)",
            "• 12 注意力头 × 128 head_dim · 0 Bias",
            "• 2D-RoPE (max 512×512, θ = 10,000)",
            "• MLP2: 1024 → 4096 (GELUTanh) → 1024",
            "• 单图上限: 65,536 patches → ≤16,384 tok",
        ],
        size=10.8,
        line_h=21.2,
        fill=C_INK,
    )

    # Middle: 27x MoonViTEncoderLayer (x=402..834, y=2398..2894)
    svg.rect(402, 2398, 432, 496, fill="#F8FDFF", stroke=C_SKY_DARK, stroke_width=1.8, rx=12, dash="8,5")
    svg.text(420, 2418, "27× MoonViTEncoderLayer (全双向 Varlen FA2)", size=13.8, weight="700", fill=C_SKY_DARK, anchor="start")

    vcx = 618
    svg.box(vcx, 2828, 294, 36, "norm0 (RMSNorm · 1024)", fill=C_SKY, stroke=C_SKY_DARK, size=12.6)
    svg.arrow([(vcx, 2810), (vcx, 2784)], color_key="sky")
    svg.box(
        vcx,
        2750,
        356,
        60,
        "wqkv (1024→4608) + 2D-RoPE + FA2",
        sublabel="12 heads × 128 (QKV=1536) · cu_seqlens · wo(1536→1024)",
        fill=C_SKY_DARK,
        stroke="#0C4A6E",
        size=12.4,
        sub_size=9.8,
    )
    svg.arrow([(vcx, 2720), (vcx, 2694)], color_key="sky")
    svg.circle_op(vcx, 2678, 14, "plus", fill=C_SKY, stroke=C_SKY_DARK)
    svg.arrow([(430, 2864), (430, 2678), (vcx - 16, 2678)], color_key="sky", dash="5,4")
    svg.arrow([(vcx, 2664), (vcx, 2634)], color_key="sky")

    svg.box(vcx, 2614, 294, 36, "norm1 (RMSNorm · 1024)", fill=C_SKY, stroke=C_SKY_DARK, size=12.6)
    svg.arrow([(vcx, 2596), (vcx, 2566)], color_key="sky")
    svg.box(
        vcx,
        2536,
        356,
        54,
        "MLP2 (fc0, fc1 · no bias)",
        sublabel="1024 → 4096 (GELUTanh) → 1024 BF16",
        fill=C_GREEN,
        stroke=C_GREEN_DARK,
        size=13.0,
        sub_size=10.6,
    )
    svg.arrow([(vcx, 2509), (vcx, 2482)], color_key="sky")
    svg.circle_op(vcx, 2466, 14, "plus", fill=C_SKY, stroke=C_SKY_DARK)
    svg.arrow([(430, 2650), (430, 2466), (vcx - 16, 2466)], color_key="sky", dash="5,4")

    # Exit from ViT top -> Right PatchMergerMLPV2
    svg.arrow([(vcx, 2452), (vcx, 2436), (860, 2436), (860, 2848), (918, 2848)], color_key="sky")

    # Right inside L5 (ax = 1094)
    ax = 1094
    svg.box(ax, 2848, 346, 40, "final_layernorm (RMSNorm 1024)", fill=C_SKY, stroke=C_SKY_DARK, size=12.6)
    svg.arrow([(ax, 2828), (ax, 2800)], color_key="sky")

    svg.box(
        ax,
        2768,
        346,
        58,
        "tpool_patch_merger (sd2_tpool)",
        sublabel="时间轴 mean(t≤4) + 2×2 空间拼接 → [N_vis, 4096]",
        fill="#E0F2FE",
        text_color=C_SKY_DARK,
        stroke=C_SKY_DARK,
        size=12.4,
        sub_size=10.0,
    )
    svg.arrow([(ax, 2739), (ax, 2710)], color_key="sky")

    svg.box(ax, 2684, 316, 44, "mm_projector.proj.0 (4096 → 4096)", sublabel="Linear · no bias · BF16", fill=C_SKY_DARK, stroke="#0C4A6E", size=12.2, sub_size=10.0)
    svg.arrow([(ax, 2662), (ax, 2640)], color_key="sky")
    svg.box(ax, 2622, 160, 32, "GELU", fill=C_SKY, stroke=C_SKY_DARK, size=13.0)
    svg.arrow([(ax, 2606), (ax, 2582)], color_key="sky")

    svg.trap(ax, 2556, 260, 336, 46, "mm_projector.proj.2 (4096 → 7168)", sublabel="Linear · no bias · BF16 (46.1M total)", fill=C_SKY_DARK, stroke="#0C4A6E", size=12.0, sub_size=10.0)
    svg.arrow([(ax, 2533), (ax, 2508)], color_key="sky")
    svg.box(ax, 2488, 300, 34, "post_norm (RMSNorm 7168 · eps=1e-5)", fill=C_SKY, stroke=C_SKY_DARK, size=11.8)
    svg.arrow([(ax, 2471), (ax, 2448)], color_key="sky")

    svg.box(
        ax,
        2420,
        366,
        52,
        "Multimodal Span Replace ([N_vis, 7168])",
        sublabel="<|media_begin|>image WxH<|media_content|><|media_pad|><|media_end|>",
        fill="#BAE6FD",
        text_color="#0C4A6E",
        stroke=C_SKY_DARK,
        size=12.0,
        sub_size=9.3,
    )


# =============================================================================
# Section 2: Center Backbone Spine (Full 93-Layer Forward Pass)
# =============================================================================


def draw_center_backbone(svg: SVGBuilder) -> None:
    cx = 1740

    # Top Readout (y=316..644)
    svg.box(
        cx,
        348,
        436,
        56,
        "External Speculative Draft (EAGLE-3 MLA · 可选)",
        sublabel="base checkpoint num_nextn_predict_layers = 0 · vLLM/SGLang 挂载",
        fill=C_VIOLET_LIGHT,
        text_color=C_VIOLET_DARK,
        stroke=C_VIOLET_DARK,
        stroke_width=1.8,
        dash="7,4",
        size=12.8,
        sub_size=10.0,
        rx=11,
    )
    svg.arrow([(cx, 406), (cx, 378)], color_key="violet", dash="5,4")

    svg.box(cx, 426, 304, 38, "Next-Token Logits [B, T, 163,840]", fill="#F1F5F9", text_color=C_INK, stroke="#64748B", size=13.0, rx=9)
    svg.arrow([(cx, 468), (cx, 447)], color_key="blk")

    svg.box(cx, 492, 336, 44, "Untied LM-Head (lm_head.weight · BF16)", sublabel="7168 → 163,840 (1.174B · untied)", fill=C_BLUE, stroke=C_BLUE_DARK, size=13.2, sub_size=10.6)
    svg.arrow([(cx, 536), (cx, 516)], color_key="blk")

    svg.box(cx, 554, 276, 34, "Final RMSNorm (model.norm · 1e-5)", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.6)
    svg.arrow([(cx, 592), (cx, 573)], color_key="indigo")

    svg.box(
        cx,
        618,
        452,
        48,
        "Final Output AttnRes (output_attn_res_{proj,norm})",
        sublabel="FP32 Softmax 融合 [B0..B7] + tail sum(L84–92) = 9 路 → [B, T, 7168]",
        fill=C_INDIGO_DARK,
        stroke="#312E81",
        size=12.6,
        sub_size=10.0,
    )
    svg.arrow([(cx, 668), (cx, 644)], color_key="indigo")

    # =========================================================================
    # Stage 3: Layer 92 — Final Global Gated MLA Layer (1x · L92, y=668..932)
    # =========================================================================
    svg.rect(1445, 668, 590, 264, fill="#FFF5F5", stroke="#DC2626", stroke_width=2.0, rx=14, dash="10,6", layer="panels")
    svg.text(1465, 690, "Final Global Layer · 1× (L92)", size=15.5, weight="800", fill="#B91C1C", anchor="start")
    svg.text(2015, 690, "与 L91 背靠背双 MLA", size=12.2, weight="700", fill="#B91C1C", anchor="end")

    svg.box(cx, 730, 346, 44, "Stable LatentMoE (896E Top-16 + 2 Shared)", sublabel="MXFP4 Routed (3584) + BF16 Shared → prefix_sum += y", fill="#FFFFFF", text_color=C_BLUE_DARK, stroke=C_BLUE_DARK, stroke_width=1.8, dash="6,4", size=12.6, sub_size=9.8)
    svg.arrow([(cx, 770), (cx, 754)], color_key="blk")
    svg.box(cx, 786, 316, 30, "mlp_res (AttnRes) → post_attention_layernorm", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=11.4)
    svg.arrow([(cx, 818), (cx, 803)], color_key="blk")
    svg.box(cx, 842, 346, 44, "Gated MLA (NoPE · L92 全局检索)", sublabel="96h · kv_lora=512 · k_shared=64 · σ(g_proj) → prefix_sum += y", fill=C_ORANGE_LIGHT, text_color=C_ORANGE_DARK, stroke="#DC2626", stroke_width=1.8, dash="6,4", size=12.6, sub_size=9.8)
    svg.arrow([(cx, 882), (cx, 866)], color_key="blk")
    svg.box(cx, 898, 316, 30, "self_attention_res → input_layernorm", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=11.4)

    svg.arrow([(cx, 956), (cx, 915)], color_key="indigo", width=2.0)

    # =========================================================================
    # Stage 2: Repeating 3:1 Hybrid Backbone (L1..L91, y=956..2134)
    # =========================================================================
    svg.rect(1445, 956, 590, 1178, fill="#FAFCFF", stroke=C_BLUE_DARK, stroke_width=2.2, rx=14, dash="10,6", layer="panels")
    svg.text(1465, 980, "3:1 Hybrid Backbone · L1–L91", size=16.5, weight="800", fill=C_BLUE_DARK, anchor="start")
    svg.text(2015, 980, "68 KDA + 23 MLA (23 组 × 4 层)", size=12.6, weight="700", fill=C_BLUE_DARK, anchor="end")

    # Upper sub-block: 1x Gated MLA + LatentMoE (23 periodic layers: L3, 7, ..., 91)
    svg.rect(1472, 1004, 536, 488, fill="#FFFFFF", stroke=C_ORANGE_DARK, stroke_width=1.8, rx=11, dash="7,4")
    svg.text(1488, 1024, "1× Periodic Gated MLA + LatentMoE (每第 4 层: L3, 7, …, 91 · 23L)", size=12.6, weight="700", fill=C_ORANGE_DARK, anchor="start")

    svg.box(cx, 1064, 240, 30, "prefix_sum += moe_out", fill="#EEF2FF", text_color=C_INDIGO_DARK, stroke=C_INDIGO, size=11.6)
    svg.arrow([(cx, 1094), (cx, 1081)], color_key="indigo")
    svg.box(cx, 1126, 356, 60, "Stable LatentMoE (896E Top-16 + 2 Shared)", sublabel="7168→3584 Latent · MXFP4 SiTU-GLU · 29.78B/L", fill="#FFFFFF", text_color=C_BLUE_DARK, stroke=C_BLUE_DARK, stroke_width=2.0, dash="7,4", size=13.4, sub_size=10.4)
    svg.arrow([(cx, 1176), (cx, 1158)], color_key="blk")
    svg.box(cx, 1196, 316, 36, "mlp_res (AttnRes) → post_attention_layernorm", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=11.8)
    svg.arrow([(cx, 1236), (cx, 1216)], color_key="indigo")

    svg.box(cx, 1252, 240, 30, "prefix_sum += attn_out", fill="#EEF2FF", text_color=C_INDIGO_DARK, stroke=C_INDIGO, size=11.6)
    svg.arrow([(cx, 1284), (cx, 1269)], color_key="indigo")
    svg.box(cx, 1326, 396, 78, "KimiMLAAttention (Gated MLA · NoPE)", sublabel="96 Heads · q_lora=1536 · kv_lora=512 + k_shared=64 (NoPE)\nOutput Gate σ(g_proj) · 27 KiB/tok BF16 (13.5 KiB FP8) 全 24 层", fill=C_ORANGE_LIGHT, text_color=C_ORANGE_DARK, stroke=C_ORANGE_DARK, stroke_width=2.0, dash="7,4", size=13.8, sub_size=10.2)
    svg.arrow([(cx, 1388), (cx, 1367)], color_key="blk")
    svg.box(cx, 1412, 316, 36, "self_attention_res → input_layernorm", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=11.8)

    # Residual bypass rail on right of MLA sub-block
    svg.arrow([(cx + 158, 1412), (1978, 1412), (1978, 1252), (cx + 122, 1252)], color_key="indigo", width=1.6, dash="5,4")
    svg.arrow([(cx + 158, 1196), (1978, 1196), (1978, 1064), (cx + 122, 1064)], color_key="indigo", width=1.6, dash="5,4")

    # Connector between KDA 3x and MLA 1x
    svg.arrow([(cx, 1528), (cx, 1432)], color_key="indigo", width=2.0)

    # Block AttnRes 12-layer boundary banner cleanly placed at y=1514? No, place commit badge inside KDA sub-block bottom!
    # Lower sub-block: 3x KDA + LatentMoE (68 layers: L1-2, L4-6, ..., L88-90)
    svg.rect(1472, 1528, 536, 586, fill="#FFFFFF", stroke=C_TEAL_DARK, stroke_width=1.8, rx=11, dash="7,4")
    svg.text(1488, 1548, "3× Kimi Delta Attention + LatentMoE (L1–2, L4–6, …, L88–90 · 68L)", size=12.6, weight="700", fill=C_TEAL_DARK, anchor="start")

    svg.box(cx, 1588, 240, 30, "prefix_sum += moe_out", fill="#EEF2FF", text_color=C_INDIGO_DARK, stroke=C_INDIGO, size=11.6)
    svg.arrow([(cx, 1618), (cx, 1605)], color_key="indigo")
    svg.box(cx, 1650, 356, 60, "Stable LatentMoE (896E Top-16 + 2 Shared)", sublabel="7168→3584 Latent · MXFP4 SiTU-GLU · MoonEP", fill="#FFFFFF", text_color=C_BLUE_DARK, stroke=C_BLUE_DARK, stroke_width=2.0, dash="7,4", size=13.4, sub_size=10.4)
    svg.arrow([(cx, 1700), (cx, 1682)], color_key="blk")
    svg.box(cx, 1720, 316, 36, "mlp_res (AttnRes) → post_attention_layernorm", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=11.8)
    svg.arrow([(cx, 1760), (cx, 1740)], color_key="indigo")

    svg.box(cx, 1776, 260, 30, "prefix_sum = attn_out (或 +=)", fill="#EEF2FF", text_color=C_INDIGO_DARK, stroke=C_INDIGO, size=11.4)
    svg.arrow([(cx, 1808), (cx, 1793)], color_key="indigo")
    svg.box(
        cx,
        1856,
        396,
        88,
        "KimiDeltaAttention (KDA · 线性注意力)",
        sublabel="96 Heads × 128 Dim · Q/K/V ShortConv (W=4)\nChannel Forget Gate (-5·σ) + Householder Delta Rule\nO(1) State: S_t [96,128,128] + FusedRMSNormGated",
        fill=C_TEAL_LIGHT,
        text_color=C_TEAL_DARK,
        stroke=C_TEAL_DARK,
        stroke_width=2.0,
        dash="7,4",
        size=13.8,
        sub_size=10.0,
    )
    svg.arrow([(cx, 1922), (cx, 1902)], color_key="blk")
    svg.box(cx, 1944, 316, 36, "self_attention_res → input_layernorm", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=11.8)

    # Residual rails on right of KDA sub-block
    svg.arrow([(cx + 158, 1944), (1978, 1944), (1978, 1776), (cx + 132, 1776)], color_key="indigo", width=1.6, dash="5,4")
    svg.arrow([(cx + 158, 1720), (1978, 1720), (1978, 1588), (cx + 122, 1588)], color_key="indigo", width=1.6, dash="5,4")

    # 12-layer Block AttnRes Commit callout at bottom of KDA sub-block (y=2002..2096)
    svg.box(
        cx,
        2048,
        486,
        66,
        "Block AttnRes 边界流 (layer_idx ∈ {12, 24, …, 84})",
        sublabel="均恰为 3×(3 KDA + 1 MLA) 起点 · 执行顺序: ① 先跑上方 self_attention_res\n② 将完成的 12 层块和追加至 block_residual (B1..B7) → 清空 prefix_sum = None",
        fill="#FEF3C7",
        text_color="#92400E",
        stroke=C_ORANGE_DARK,
        stroke_width=1.6,
        size=11.8,
        sub_size=9.4,
        rx=9,
    )
    svg.arrow([(cx, 2015), (cx, 1964)], color_key="indigo", width=1.8)

    svg.arrow([(cx, 2166), (cx, 2083)], color_key="indigo", width=2.0)

    # =========================================================================
    # Stage 1: Layer 0 — Dense KDA Starter Block (1x · L0, y=2166..2614)
    # =========================================================================
    svg.rect(1445, 2166, 590, 448, fill="#F8FAFC", stroke=C_SLATE, stroke_width=2.0, rx=14, dash="10,6", layer="panels")
    svg.text(1465, 2188, "Layer 0 · Dense KDA Starter (1× · L0)", size=15.5, weight="800", fill=C_SLATE, anchor="start")
    svg.text(2015, 2188, "first_k_dense_replace = 1", size=12.0, mono=True, weight="700", fill=C_MUTED, anchor="end")

    svg.box(cx, 2240, 384, 54, "Dense KimiMLP (SiTU-GLU · BF16 · 0.73B)", sublabel="7168 → 33,792 → 7168 (β₁=4, β₂=25) → prefix_sum += mlp_out", fill=C_GREEN_LIGHT, text_color=C_GREEN_DARK, stroke=C_GREEN_DARK, stroke_width=1.8, size=13.0, sub_size=10.0)
    svg.arrow([(cx, 2292), (cx, 2269)], color_key="blk")
    svg.box(cx, 2314, 348, 36, "mlp_res (mix [B0, attn_out]) → post_attention_layernorm", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=11.4)
    svg.arrow([(cx, 2362), (cx, 2334)], color_key="indigo")
    svg.box(cx, 2394, 384, 56, "KimiDeltaAttention (KDA · L0)", sublabel="96h × 128d · Q/K/V ShortConv (W=4) → prefix_sum = attn_out", fill=C_TEAL_LIGHT, text_color=C_TEAL_DARK, stroke=C_TEAL_DARK, stroke_width=1.8, dash="6,4", size=13.2, sub_size=10.2)
    svg.arrow([(cx, 2450), (cx, 2424)], color_key="blk")
    svg.box(cx, 2472, 260, 34, "input_layernorm (RMSNorm 7168)", fill=C_BLUE, stroke=C_BLUE_DARK, size=11.8)
    svg.arrow([(cx, 2514), (cx, 2491)], color_key="indigo")

    svg.box(
        cx,
        2552,
        494,
        66,
        "初始化 Block AttnRes · Commit B0 = inputs_embeds",
        sublabel="block_residual 初始为空(0块) → 跳过 L0 self_attention_res\n0 % 12 == 0 立即将 inputs_embeds 提交为 B0 ([N,1,7168])，置 prefix_sum = None",
        fill="#EEF2FF",
        text_color=C_INDIGO_DARK,
        stroke=C_INDIGO_DARK,
        stroke_width=1.6,
        size=11.8,
        sub_size=9.6,
        rx=9,
    )

    # =========================================================================
    # Bottom Inputs (y=2648..2916)
    # =========================================================================
    svg.arrow([(cx, 2678), (cx, 2587)], color_key="indigo", width=2.0)

    svg.box(
        cx,
        2712,
        368,
        60,
        "embed_tokens [163840, 7168] BF16",
        sublabel="1.174B · _merge_input_ids_with_image_features\n将 <|media_pad|>(163605) 原地展开为 [N_vis, 7168]",
        fill=C_BLUE,
        stroke=C_BLUE_DARK,
        size=13.2,
        sub_size=9.8,
    )
    svg.arrow([(cx, 2776), (cx, 2744)], color_key="blk")

    svg.box(cx, 2806, 304, 48, "TikTokenTokenizer + KimiK3Processor", sublabel="vocab = 163,840 · Preserved Thinking History", fill=C_BLUE, stroke=C_BLUE_DARK, size=13.0, sub_size=10.2)
    svg.arrow([(cx, 2876), (cx, 2832)], color_key="blk")
    svg.text(cx, 2896, "Text + Image / Video Input (context_length = 1,048,576)", size=14.2, weight="700", fill=C_INK)

    # Vision (L5) -> Embedding connector cleanly routed in center-left gutter (x=1358)
    svg.arrow([(1277, 2420), (1358, 2420), (1358, 2712), (1554, 2712)], color_key="sky", width=2.2)
    svg.text(1456, 2694, "Visual Spans [N_vis, 7168]", size=11.0, mono=True, weight="700", fill=C_SKY_DARK)

    # =========================================================================
    # Dashed Zoom-out Connectors (Center Spine -> Left & Right Panels)
    # =========================================================================
    # Spine LatentMoE -> Left L2 Stable LatentMoE
    svg.zoom_line(1562, 1096, 1310, 876, color=C_BLUE_DARK)
    svg.zoom_line(1562, 1156, 1310, 1326, color=C_BLUE_DARK)

    # Spine AttnRes -> Left L3 Block AttnRes
    svg.zoom_line(1582, 1720, 1310, 1356, color=C_INDIGO_DARK)
    svg.zoom_line(1497, 2048, 1310, 1846, color=C_INDIGO_DARK)

    # Spine KDA -> Right R1 KDA
    svg.zoom_line(1938, 1812, 2170, 306, color=C_TEAL_DARK, opacity=0.58)
    svg.zoom_line(1938, 1900, 2170, 1146, color=C_TEAL_DARK, opacity=0.58)

    # Spine Gated MLA -> Right R2 Gated MLA
    svg.zoom_line(1938, 1287, 2170, 1176, color=C_ORANGE_DARK, opacity=0.65)
    svg.zoom_line(1938, 1365, 2170, 1966, color=C_ORANGE_DARK, opacity=0.65)


# =============================================================================
# Section 3: Right Column (R1 KDA, R2 Gated MLA NoPE, R3 Cache/Accounting)
# =============================================================================


def draw_right_column(svg: SVGBuilder) -> None:
    # =========================================================================
    # R1: Kimi Delta Attention (KDA · 69 Layers)  (x=2170..3550, y=306..1146)
    # =========================================================================
    svg.panel(
        2170,
        306,
        1380,
        840,
        "Kimi Delta Attention (KDA · 69 Layers: L0–2, L4–6, …, L88–90)",
        color=C_TEAL_DARK,
        subtitle="96 Heads × 128 Dim · ShortConv W=4 · Channel Decay + Householder Delta",
    )

    # Spec card in top-left of R1 (x=2194..2546, y=354..514)
    svg.rect(2194, 354, 352, 160, fill=C_TEAL_LIGHT, stroke=C_TEAL, stroke_width=1.3, rx=9)
    svg.text_lines(
        2206,
        364,
        [
            "num_heads = 96    | head_dim = 128",
            "proj_dim = 12,288 | conv_kernel = 4",
            "gate_lower_bound = -5.0 (有界衰减)",
            "use_full_rank_gate = True (g_proj)",
            "A_log: F32 [128] (96 有效 + 32 零填充)",
            "o_norm: FusedRMSNormGated(128, σ)",
            "参数量: 443.74M/层 × 69 = 30.62B",
        ],
        size=11.0,
        line_h=20.6,
        mono=True,
        fill=C_INK,
    )

    # Top Output Path (ox_kda = 2850)
    ox_kda = 2850
    svg.arrow([(ox_kda, 370), (ox_kda, 344)], color_key="blk")
    svg.text(ox_kda + 114, 354, "attn_out [T, 7168] BF16", size=11.2, mono=True, weight="700", fill=C_INK)

    svg.trap(
        ox_kda,
        396,
        280,
        226,
        46,
        "Linear (o_proj · BF16)",
        sublabel="12,288 → 7,168",
        fill=C_TEAL_DARK,
        stroke="#115E59",
        size=13.2,
        sub_size=10.6,
    )
    svg.arrow([(ox_kda, 444), (ox_kda, 421)], color_key="blk")
    svg.text(ox_kda + 106, 434, "[T, 12288] BF16", size=10.6, mono=True, fill=C_INK)

    svg.box(
        ox_kda,
        476,
        390,
        56,
        "o_norm: FusedRMSNormGated (FP32 w [128])",
        sublabel="o = RMSNorm(o_t, eps=1e-5) ⊙ σ(g_out)  →  [T, 96, 128]",
        fill=C_TEAL,
        stroke=C_TEAL_DARK,
        size=12.6,
        sub_size=10.4,
    )
    svg.arrow([(ox_kda, 542), (ox_kda, 506)], color_key="teal", width=2.0)
    svg.text(ox_kda + 96, 524, "o_t [T, 96, 128]", size=10.8, mono=True, weight="700", fill=C_TEAL_DARK)

    # Center Core Box: FlashKDA / FLA Kernel (x=2194..3260, y=542..724)
    svg.rect(2194, 542, 1066, 182, fill="#F0FDFA", stroke=C_TEAL_DARK, stroke_width=2.0, rx=12)
    svg.text(
        2212,
        562,
        "FlashKDA / FLA Linear Recurrence Core (Prefill: chunk_kda · Decode q_len=1: fused_recurrent_kda)",
        size=13.4,
        weight="700",
        fill=C_TEAL_DARK,
        anchor="start",
    )

    # Inside Core Left: Recurrent State Cache (Red box + slot bars)
    svg.box(
        2378,
        626,
        336,
        62,
        "recurrent_state S_{t-1} (O(1) 常数态)",
        sublabel="[B, 96, 128, 128] (transpose_state_layout=True)\n6.0 MiB/层 (FP32) · 3.0 MiB/层 (BF16)",
        fill=C_RED,
        stroke=C_RED_DARK,
        size=11.8,
        sub_size=9.5,
    )
    svg.kv_slots(2378, 686, bar_w=12, bar_h=24, left_n=3, right_n=3)
    svg.arrow([(2378, 657), (2378, 672)], color_key="red", head_end=False)
    svg.arrow([(2546, 626), (2594, 626)], color_key="red", width=2.0)

    # Inside Core Right: 3-step mathematical update cards
    svg.box(
        2704,
        646,
        214,
        118,
        "① 核内 Q/K L2Norm",
        sublabel="q̂_t = q_t / ‖q_t‖₂\nk̂_t = k_t / ‖k_t‖₂\n(每头 128 维归一化\n稳态防特征值发散)",
        fill="#FFFFFF",
        text_color=C_TEAL_DARK,
        stroke=C_TEAL,
        size=11.8,
        sub_size=9.8,
    )
    svg.arrow([(2811, 646), (2834, 646)], color_key="teal")

    svg.box(
        3040,
        646,
        408,
        118,
        "② 通道衰减 + 广义 Householder Delta 更新",
        sublabel="衰减: S̃_t = S_{t-1} · Diag(α_t)\n纠错写: S_t = S̃_t + β_t · (v_t − S̃_t k̂_t) k̂_tᵀ\n= S_{t-1} Diag(α_t)(I − β_t k̂_t k̂_tᵀ) + β_t v_t k̂_tᵀ\n读出: o_t = S_t · q̂_t   [T, 96, 128]",
        fill="#FFFFFF",
        text_color=C_INK,
        stroke=C_TEAL_DARK,
        stroke_width=1.6,
        size=11.8,
        sub_size=9.9,
    )

    # Bottom 6-Channel Input Bus (y=1110, h_in [T, 7168] BF16)
    c_q, c_k, c_v, c_f, c_b, c_g = 2286, 2486, 2686, 2948, 3194, 3408
    svg.arrow([(2850, 1132), (2850, 1108)], color_key="blk", head_end=False)
    svg.text(2954, 1122, "h_in [T, 7168] BF16", size=11.4, mono=True, weight="700", fill=C_INK)
    svg.arrow([(c_q, 1108), (c_g, 1108)], color_key="blk", head_end=False)
    for cx_ch in (c_q, c_k, c_v, c_f, c_b, c_g):
        svg.arrow([(cx_ch, 1108), (cx_ch, 1084)], color_key="blk")

    # Channel 1-3: Q, K, V projections + ShortConvolution (W=4, FP32, SiLU) + conv_state
    for cx_ch, nm, out_lbl in (
        (c_q, "q", "q [T,96,128]"),
        (c_k, "k", "k [T,96,128]"),
        (c_v, "v", "v [T,96,128]"),
    ):
        svg.trap(
            cx_ch,
            1056,
            148,
            174,
            52,
            f"{nm}_proj (BF16)",
            sublabel="7168 → 12288",
            fill=C_TEAL,
            stroke=C_TEAL_DARK,
            size=12.0,
            sub_size=9.8,
        )
        svg.arrow([(cx_ch, 1030), (cx_ch, 998)], color_key="blk")
        svg.box(
            cx_ch,
            966,
            174,
            60,
            f"{nm}_conv1d (W=4)",
            sublabel="Depthwise [12288,1,4]\nFP32 weight + SiLU",
            fill=C_PERI,
            stroke=C_PERI_DARK,
            size=11.4,
            sub_size=9.4,
        )
        svg.arrow([(cx_ch, 936), (cx_ch, 902)], color_key="peri")
        svg.box(
            cx_ch,
            872,
            166,
            52,
            f"conv_state_{nm}",
            sublabel="[B, 12288, 3] BF16\n因果滑窗状态",
            fill=C_RED_DARK,
            stroke="#7F1D1D",
            size=11.0,
            sub_size=9.2,
        )
        svg.arrow([(cx_ch, 846), (cx_ch, 726)], color_key="teal", width=1.9)
        svg.text(cx_ch + 44, 776, out_lbl, size=9.6, mono=True, weight="700", fill=C_TEAL_DARK)

    # Channel 4: Low-Rank Forget Gate (f_a_proj -> f_b_proj + dt_bias + A_log -> Bounded -5*sigma)
    svg.trap(
        c_f,
        1056,
        244,
        186,
        52,
        "f_a_proj (7168 → 128)",
        sublabel="Low-Rank Bottleneck · BF16",
        fill=C_BLUE,
        stroke=C_BLUE_DARK,
        size=11.8,
        sub_size=9.6,
    )
    svg.arrow([(c_f, 1030), (c_f, 1002)], color_key="blue")
    svg.trap(
        c_f,
        974,
        186,
        252,
        52,
        "f_b_proj (128 → 12288)",
        sublabel="g_raw [T, 96, 128] BF16",
        fill=C_BLUE,
        stroke=C_BLUE_DARK,
        size=11.8,
        sub_size=9.6,
    )
    svg.arrow([(c_f, 948), (c_f, 922)], color_key="blue")
    svg.box(
        c_f,
        864,
        294,
        110,
        "有界通道遗忘门 (gate_lower_bound = -5.0)",
        sublabel="dt_bias [12288] F32 · A_log [96+32pad] F32\ng_log = -5.0 · σ(exp(A_log) ⊙ (g_raw + dt_bias))\nα_t = exp(g_log) ∈ (e⁻⁵, 1)  [T, 96, 128]",
        fill=C_BLUE_LIGHT,
        text_color=C_BLUE_DARK,
        stroke=C_BLUE_DARK,
        stroke_width=1.6,
        size=11.4,
        sub_size=9.4,
    )
    svg.arrow([(c_f, 809), (c_f, 726)], color_key="blue", width=1.9)
    svg.text(c_f + 64, 766, "α_t [T,96,128]", size=9.8, mono=True, weight="700", fill=C_BLUE_DARK)

    # Channel 5: Scalar Per-Head Write Rate (b_proj -> sigmoid)
    svg.trap(
        c_b,
        1056,
        148,
        118,
        52,
        "b_proj (BF16)",
        sublabel="7168 → 96",
        fill=C_ORANGE,
        stroke=C_ORANGE_DARK,
        size=11.8,
        sub_size=9.8,
    )
    svg.arrow([(c_b, 1030), (c_b, 940)], color_key="orange")
    svg.box(
        c_b,
        904,
        150,
        66,
        "Write Rate β_t",
        sublabel="β_t = σ(b_proj(x))\n[T, 96] FP32",
        fill=C_ORANGE_LIGHT,
        text_color=C_ORANGE_DARK,
        stroke=C_ORANGE_DARK,
        size=11.4,
        sub_size=9.6,
    )
    svg.arrow([(c_b, 871), (c_b, 726)], color_key="orange", width=1.9)
    svg.text(c_b + 42, 776, "β_t [T,96]", size=9.6, mono=True, weight="700", fill=C_ORANGE_DARK)

    # Channel 6: Full-Rank Output Gate (g_proj -> FusedRMSNormGated)
    svg.trap(
        c_g,
        1056,
        172,
        204,
        52,
        "g_proj (Full-Rank Gate)",
        sublabel="7168 → 12288 BF16",
        fill=C_AMBER,
        stroke="#B45309",
        size=11.6,
        sub_size=9.6,
    )
    svg.arrow([(c_g, 1030), (c_g, 476), (ox_kda + 197, 476)], color_key="amber", width=2.0)
    svg.text(c_g - 56, 864, "g_out\n[T,96,128]\nBF16", size=9.8, mono=True, weight="700", fill="#B45309")

    # =========================================================================
    # R2: Gated Multi-Head Latent Attention with NoPE (24 Layers)  (x=2170..3550, y=1176..1966)
    # =========================================================================
    svg.panel(
        2170,
        1176,
        1380,
        790,
        "Gated Multi-Head Latent Attention · NoPE (KimiMLAAttention · 24 Layers)",
        color=C_ORANGE_DARK,
        subtitle="L3, 7, …, 91 + L92 · mla_use_nope = True · mla_use_output_gate = True",
    )

    # Top-left MLA Spec Box (x=2194..2580, y=1224..1396)
    svg.rect(2194, 1224, 386, 172, fill=C_ORANGE_LIGHT, stroke=C_ORANGE, stroke_width=1.3, rx=9)
    svg.text_lines(
        2206,
        1234,
        [
            "heads = 96  | q_lora_rank = 1536",
            "kv_lora_rank = 512 | k_shared = 64",
            "q_head_dim = 128 + 64 = 192 (NoPE)",
            "v_head_dim = 128 | scale = 1/√192",
            "mla_use_nope = True (rotary_emb=None)",
            "mla_use_output_gate = True (g_proj)",
            "HF FA2: V 零填充 128→192 后切片 [:128]",
            "参数量: 232.20M/层 × 24 = 5.573B",
        ],
        size=10.8,
        line_h=19.8,
        mono=True,
        fill=C_INK,
    )

    # Top Output Path (ox_mla = 2876)
    ox_mla = 2876
    svg.arrow([(ox_mla, 1242), (ox_mla, 1216)], color_key="blk")
    svg.text(ox_mla + 114, 1226, "attn_out [T, 7168] BF16", size=11.0, mono=True, weight="700", fill=C_INK)

    svg.trap(
        ox_mla,
        1268,
        280,
        224,
        46,
        "Linear (o_proj · BF16)",
        sublabel="12,288 → 7,168",
        fill=C_ORANGE,
        stroke=C_ORANGE_DARK,
        size=13.2,
        sub_size=10.6,
    )
    svg.arrow([(ox_mla, 1326), (ox_mla, 1293)], color_key="blk")
    svg.text(ox_mla + 92, 1310, "[T, 12288] BF16", size=10.4, mono=True, fill=C_INK)

    # Output gate multiply circle
    svg.circle_op(ox_mla, 1344, 16, "mul", fill=C_AMBER, stroke="#B45309")
    svg.text(ox_mla + 148, 1328, "attn_out ⊙ σ(g_proj(x))", size=10.6, mono=True, weight="700", fill="#B45309")
    svg.arrow([(ox_mla, 1404), (ox_mla, 1362)], color_key="blk")
    svg.text(ox_mla - 96, 1384, "reshape [T, 12288]", size=10.4, mono=True, fill=C_INK)

    # Wide Attention Core (x=2196..3304, cy=1430, h=48)
    svg.box(
        2750,
        1430,
        1108,
        48,
        "Causal Softmax( Q · Kᵀ / √192 ) · V   (96 Heads · NoPE · FlashMLA 矩阵吸收推理)",
        fill=C_ORANGE,
        stroke=C_ORANGE_DARK,
        size=14.0,
    )

    # Bottom Input Bus (y=1932)
    b_kv, b_q, b_g = 2504, 3076, 3416
    svg.arrow([(2876, 1954), (2876, 1932)], color_key="blk", head_end=False)
    svg.text(2978, 1946, "h_in [T, 7168] BF16", size=11.0, mono=True, weight="700", fill=C_INK)
    svg.arrow([(b_kv, 1932), (b_g, 1932)], color_key="blk", head_end=False)
    for bx_ch in (b_kv, b_q, b_g):
        svg.arrow([(bx_ch, 1932), (bx_ch, 1906)], color_key="blk")

    # ---- Branch 1 (Left): KV Latent Compression + Paged MLA Cache + Up-Proj ----
    svg.trap(
        b_kv,
        1880,
        326,
        266,
        46,
        "kv_a_proj_with_mqa (BF16)",
        sublabel="7168 → 512 (c_KV) + 64 (k_shared) = 576",
        fill=C_ORANGE,
        stroke=C_ORANGE_DARK,
        size=12.4,
        sub_size=9.8,
    )
    svg.arrow([(b_kv, 1857), (b_kv, 1842)], color_key="blk", head_end=False)
    svg.arrow([(b_kv, 1842), (2356, 1842), (2356, 1824)], color_key="blk")
    svg.arrow([(b_kv, 1842), (2676, 1842), (2676, 1824)], color_key="blk")

    svg.box(2356, 1802, 224, 38, "kv_a_layernorm (512)", sublabel="RMSNorm BF16", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=11.8, sub_size=9.6)
    svg.box(2676, 1802, 224, 38, "k_shared [T, 1, 64]", sublabel="NoPE · 无 RoPE 无 Norm", fill="#DCFCE7", text_color="#166534", stroke=C_GREEN_DARK, size=11.6, sub_size=9.6)

    svg.arrow([(2356, 1783), (2356, 1756)], color_key="red")
    svg.arrow([(2676, 1783), (2676, 1756)], color_key="red")

    # Red Paged MLA Latent KV Cache Box
    svg.box(
        b_kv,
        1724,
        556,
        58,
        "Paged MLA Latent KV Cache  [S_kv, 576]  (vLLM / SGLang 矩阵吸收)",
        sublabel="仅缓存 [kv_a_layernorm(c_KV) (512) | k_shared (64)] · 1,152 B/tok (BF16) · 576 B/tok (FP8)",
        fill=C_RED,
        stroke=C_RED_DARK,
        size=12.0,
        sub_size=9.7,
    )
    svg.kv_slots(b_kv, 1668, bar_w=12, bar_h=24, left_n=3, right_n=3)
    svg.arrow([(b_kv, 1695), (b_kv, 1682)], color_key="red", head_end=False)

    # Split from Cache up to kv_b_proj (left) & k_shared expand (right)
    svg.arrow([(b_kv, 1656), (b_kv, 1640)], color_key="red", head_end=False)
    svg.arrow([(b_kv, 1640), (2370, 1640), (2370, 1622)], color_key="red")
    svg.arrow([(b_kv, 1640), (2694, 1640), (2694, 1622)], color_key="red")

    svg.trap(
        2370,
        1594,
        276,
        312,
        50,
        "kv_b_proj (512→96×256 · Decode 吸收)",
        sublabel="split: k_pass [96,128] + V [96,128]",
        fill=C_PERI,
        stroke=C_PERI_DARK,
        size=11.4,
        sub_size=9.6,
    )
    svg.box(
        2694,
        1594,
        214,
        50,
        "Expand k_shared (×96)",
        sublabel="[S_kv, 1, 64] → [S_kv, 96, 64]\n(MQA 共享键尾 · NoPE)",
        fill="#FEF3C7",
        text_color="#92400E",
        stroke=C_ORANGE_DARK,
        size=11.4,
        sub_size=9.4,
    )

    # V goes straight up from left of kv_b_proj to Attention Core (label cleanly to the left of arrow!)
    svg.arrow([(2294, 1569), (2294, 1456)], color_key="peri", width=2.0)
    svg.text(2242, 1510, "V\n[S_kv,96,128]", size=9.6, mono=True, weight="700", fill=C_PERI_DARK)

    # k_pass + k_shared -> Concat -> K [S_kv, 96, 192]
    svg.box(2550, 1510, 260, 36, "Concat(k_pass [128], k_shared [64])", fill=C_ORANGE_DARK, stroke="#9A3412", size=11.2)
    svg.arrow([(2442, 1569), (2442, 1546), (2510, 1546), (2510, 1530)], color_key="blk")
    svg.arrow([(2694, 1569), (2694, 1546), (2590, 1546), (2590, 1530)], color_key="blk")
    svg.arrow([(2550, 1492), (2550, 1456)], color_key="orange", width=2.0)
    svg.text(2656, 1474, "K [S_kv, 96, 192]", size=10.2, mono=True, weight="700", fill=C_ORANGE_DARK)

    # ---- Branch 2 (Center-Right): Query LoRA (NoPE!) ----
    svg.trap(
        b_q,
        1880,
        236,
        184,
        46,
        "q_a_proj (BF16)",
        sublabel="7168 → 1536",
        fill=C_ORANGE,
        stroke=C_ORANGE_DARK,
        size=12.4,
        sub_size=10.0,
    )
    svg.arrow([(b_q, 1857), (b_q, 1824)], color_key="blk")
    svg.box(b_q, 1802, 212, 38, "q_a_layernorm (1536)", sublabel="RMSNorm BF16", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=11.8, sub_size=9.6)
    svg.arrow([(b_q, 1783), (b_q, 1748)], color_key="blk")

    svg.trap(
        b_q,
        1720,
        196,
        252,
        52,
        "q_b_proj (BF16)",
        sublabel="1536 → 96 × 192 = 18,432",
        fill=C_ORANGE,
        stroke=C_ORANGE_DARK,
        size=12.4,
        sub_size=10.0,
    )
    svg.arrow([(b_q, 1694), (b_q, 1624)], color_key="blk")
    svg.text(b_q + 94, 1658, "[T, 96, 192]", size=10.2, mono=True, fill=C_INK)

    svg.box(
        b_q,
        1594,
        256,
        54,
        "NoPE (无位置编码 · 无 RoPE)",
        sublabel="split [q_pass(128), q_tail(64)] 不旋转\n序列位置感由交替 KDA 指数衰减原生提供",
        fill="#DCFCE7",
        text_color="#166534",
        stroke=C_GREEN_DARK,
        stroke_width=1.6,
        size=11.4,
        sub_size=9.4,
    )
    svg.arrow([(b_q, 1567), (b_q, 1456)], color_key="green", width=2.0)
    svg.text(b_q + 82, 1510, "Q [T, 96, 192]\nBF16", size=10.2, mono=True, weight="700", fill=C_GREEN_DARK)

    # ---- Branch 3 (Far Right): Sigmoid Output Gate ----
    svg.trap(
        b_g,
        1848,
        178,
        214,
        52,
        "g_proj (Output Gate)",
        sublabel="7168 → 12,288 BF16",
        fill=C_AMBER,
        stroke="#B45309",
        size=11.8,
        sub_size=9.6,
    )
    svg.arrow([(b_g, 1822), (b_g, 1742)], color_key="amber")
    svg.box(b_g, 1714, 178, 48, "Sigmoid σ(g)", sublabel="[T, 12288] BF16\n抑制 Attention Sink", fill="#FEF3C7", text_color="#92400E", stroke="#B45309", size=11.8, sub_size=9.4)
    svg.arrow([(b_g, 1690), (b_g, 1344), (ox_mla + 18, 1344)], color_key="amber", width=2.0)

    # =========================================================================
    # R3: Hybrid Prefix Cache · Checkpoint Breakdown · 1M Memory Accounting  (x=2170..3550, y=1996..2922)
    # =========================================================================
    svg.panel(
        2170,
        1996,
        1380,
        926,
        "Hybrid Paged Prefix Cache · Checkpoint 精确核算 (1.56 TB) · 1M 显存账本",
        color=C_PERI_DARK,
        subtitle="497,220 Tensors / 96 Shards · 24L MLA Latent KV + 69L KDA O(1) State",
    )

    # ---- Zone 1 (Left): KDA-Aware Paged Prefix Cache & Speculative Serving (x=2192..2624, y=2048..2898) ----
    svg.rect(2192, 2048, 432, 850, fill=C_PERI_LIGHT, stroke=C_PERI, stroke_width=1.5, rx=10, dash="6,4")
    svg.text(2208, 2068, "KimiDynamicCache & KDA-Aware 分页前缀缓存", size=13.0, weight="700", fill=C_PERI_DARK, anchor="start")

    # Visual: Dual-Granularity Paged Layout
    svg.rect(2210, 2094, 396, 266, fill="#FFFFFF", stroke=C_PERI_DARK, stroke_width=1.3, rx=9)
    svg.text(2224, 2114, "vLLM / SGLang 解耦双粒度前缀缓存布局", size=12.0, weight="700", fill=C_INK, anchor="start")

    # Track 1: MLA Token Pages
    svg.text(2224, 2142, "24L Gated MLA · 细粒度 Token Page [blk, B_tok, 576]:", size=10.4, weight="700", fill=C_ORANGE_DARK, anchor="start")
    for p_i in range(6):
        px = 2226 + p_i * 61
        svg.box(px + 27, 2174, 54, 28, f"P{p_i}", fill=C_ORANGE if p_i < 4 else "#FED7AA", text_color="#FFFFFF" if p_i < 4 else "#9A3412", stroke=C_ORANGE_DARK, rx=4, size=10.4)

    # Track 2: KDA Coarse State Checkpoints
    svg.text(2224, 2212, "69L KDA · 粗粒度递归状态快照 (解耦匹配步长):", size=10.4, weight="700", fill=C_TEAL_DARK, anchor="start")
    svg.box(2276, 2248, 106, 34, "Ckpt0 (S₀+Conv)", fill=C_TEAL, stroke=C_TEAL_DARK, rx=5, size=9.8)
    svg.box(2422, 2248, 106, 34, "Ckpt1 (S₁+Conv)", fill=C_TEAL, stroke=C_TEAL_DARK, rx=5, size=9.8)
    svg.box(2554, 2248, 76, 34, "Replay", fill="#CCFBF1", text_color=C_TEAL_DARK, stroke=C_TEAL_DARK, dash="4,3", rx=5, size=10.0)
    svg.arrow([(2329, 2248), (2367, 2248)], color_key="teal", width=1.6)
    svg.arrow([(2475, 2248), (2514, 2248)], color_key="teal", width=1.6)

    svg.text_lines(
        2224,
        2280,
        [
            "• 避免每 Token 存 414 MiB KDA 状态，按粗块设快照点",
            "• 部分前缀命中: MLA 直接复用精确页；KDA 回退到最近",
            "  快照点并用 FlashKDA chunk_kda 重放剩余后缀",
            "• KDA/MLA 缓存页为字节不透明视图，与分页分配器协同",
        ],
        size=10.4,
        line_h=18.2,
        fill=C_INK,
    )

    # HF Reference Cache Card
    svg.rect(2210, 2376, 396, 230, fill="#FFFFFF", stroke=C_BLUE, stroke_width=1.3, rx=9)
    svg.text(2224, 2396, "HF 参考缓存实现 (KimiDynamicCache)", size=12.2, weight="700", fill=C_BLUE_DARK, anchor="start")
    svg.text_lines(
        2224,
        2418,
        [
            "• 4 组按层索引状态数组 (len = 93):",
            "  - recurrent_states[L]: 69L KDA 矩阵 [B,96,128,128]",
            "  - conv_states[L]: 69L (q,k,v) 短卷积三元组缓存",
            "  - key_cache[L] / value_cache[L]: 24L MLA 缓存",
            "• 左填充 linear_attn_mask 优化:",
            "  Decode (cache_pos>0) 或全 1 掩码直接跳过置零",
            "• 注意: HF 教学代码缓存展开态 K[96,192]+V[96,128]",
            "  生产引擎 (vLLM/SGLang) 矩阵吸收仅缓存 576 维潜向量",
        ],
        size=10.6,
        line_h=22.4,
        fill=C_INK,
    )

    # External EAGLE-3 MLA Speculative Decoding Card
    svg.rect(2210, 2622, 396, 258, fill=C_VIOLET_LIGHT, stroke=C_VIOLET_DARK, stroke_width=1.4, rx=9)
    svg.text(2224, 2642, "外部 EAGLE-3 MLA 投机解码 (生产加速)", size=12.2, weight="700", fill=C_VIOLET_DARK, anchor="start")
    svg.text_lines(
        2224,
        2666,
        [
            "• 开源底座权重本身无内置 MTP 头:",
            "  config.json: num_nextn_predict_layers = 0",
            "• 生产推理挂载 MLA 架构 EAGLE-3 草稿模型:",
            "  - 如 kimi-k3-eagle3-mla (匹配 576 维潜缓存布局)",
            "  - vLLM: --speculative-config '{\"method\":\"eagle3\"}'",
            "  - SGLang: --speculative-algorithm EAGLE3",
            "• 验证阶段需兼容混合状态回滚:",
            "  - 24L MLA 走树/块验证；69L KDA 状态快照验证",
            "• 显著缓解 104B 激活权重 Decode 访存带宽瓶颈",
        ],
        size=10.8,
        line_h=22.4,
        fill=C_INK,
    )

    # ---- Zone 2 (Middle): Exact Checkpoint Weight Breakdown & Multi-Node Serving (x=2642..3066, y=2048..2898) ----
    svg.rect(2642, 2048, 424, 850, fill="#FFFFFF", stroke=C_BLUE_DARK, stroke_width=1.5, rx=10)
    svg.text(2658, 2068, "Checkpoint 精确参数与字节核算 (diff = 0 B)", size=13.0, weight="700", fill=C_BLUE_DARK, anchor="start")

    svg.rect(2658, 2094, 392, 376, fill="#F8FAFC", stroke="#CBD5E1", stroke_width=1.2, rx=9)
    svg.text_lines(
        2670,
        2106,
        [
            "总计: 2,779.93B (2.78T) | 1,560.86 GB (1.420 TiB)",
            "结构: 497,220 Tensors (60 种模式) · 96 Shards",
            "────────────────────────────────────────────",
            "1. 92L 路由专家 (92×896 MXFP4+UE8M0):",
            "   2.7227T (97.94%) · 1,446.46 GB (92.67%)",
            "2. 92L Shared(2E)+Latent Down/Up+Gate:",
            "   17.473B (BF16/F32) · 34.95 GB",
            "3. 69L KDA Attention (BF16 + F32 conv/bias):",
            "   30.618B (443.7M/L) · 61.26 GB",
            "4. 24L Gated MLA NoPE (全 BF16):",
            "   5.573B  (232.2M/L) · 11.15 GB",
            "5. L0 Dense SiTU MLP (33,792 · BF16):",
            "   0.727B             ·  1.45 GB",
            "6. Embed + Untied LM-Head + Norms + AttnRes:",
            "   2.353B  (BF16)     ·  4.71 GB",
            "7. 27L MoonViT-V2 (401.2M) + Merger (46.1M):",
            "   0.447B  (BF16)     ·  0.89 GB",
        ],
        size=10.6,
        line_h=20.8,
        mono=True,
        fill=C_INK,
    )

    # Active params card
    svg.rect(2658, 2486, 392, 168, fill=C_GREEN_LIGHT, stroke=C_GREEN_DARK, stroke_width=1.3, rx=9)
    svg.text(2672, 2506, "单 Token 激活参数核算 (3.7% 极致稀疏度)", size=12.0, weight="700", fill=C_GREEN_DARK, anchor="start")
    svg.text_lines(
        2672,
        2528,
        [
            "• 激活非嵌入参数:  103.015B (含 92L×16 路由专家)",
            "  - 92L MoE 激活:   66.09B (路由 48.62B + 共/潜 17.47B)",
            "  - 69L KDA + 24L MLA + L0 Dense: 36.92B",
            "• 含 LM-Head (+1.174B): 104.19B (官方口径 ~104B)",
            "• 含 Embed+LM-Head (+2.349B): 105.36B",
        ],
        size=10.6,
        line_h=22.4,
        mono=True,
        fill=C_INK,
    )

    # Multi-Node Serving Card
    svg.rect(2658, 2670, 392, 210, fill=C_ORANGE_LIGHT, stroke=C_ORANGE_DARK, stroke_width=1.3, rx=9)
    svg.text(2672, 2690, "多机推理部署 & 推理引擎支持", size=12.2, weight="700", fill=C_ORANGE_DARK, anchor="start")
    svg.text_lines(
        2672,
        2714,
        [
            "• 权重显存占用: 1.420 TiB (原生 MXFP4 打包权重)",
            "• 推荐集群规模:",
            "  - 2 节点 × 8×B200 (2.88 TB HBM) / H200 (2.25 TB)",
            "  - 4 节点 × 8×H20 (3.07 TB / 4.5 TB HBM)",
            "• 推荐并行策略: TP8 (Attn/Shared) + EP16/32/64",
            "  (896 专家按 EP 切分，Latent 3584 降通信带宽)",
            "• 官方推荐引擎: vLLM · SGLang · TokenSpeed",
        ],
        size=10.8,
        line_h=22.4,
        fill=C_INK,
    )

    # ---- Zone 3 (Right): 1M-Token Persistent Cache Accounting & Dark Summary Card (x=3084..3530, y=2048..2898) ----
    svg.rect(3084, 2048, 446, 850, fill="#FFFFFF", stroke=C_RED_DARK, stroke_width=1.6, rx=10)
    svg.text(3100, 2068, "1M 上下文显存精确核算 (1,048,576 tok)", size=13.0, weight="700", fill=C_RED_DARK, anchor="start")

    # Box 1: 24L MLA Latent KV
    svg.rect(3102, 2094, 410, 198, fill="#FFF5F5", stroke=C_RED, stroke_width=1.3, rx=9)
    svg.text(3116, 2114, "24L Gated MLA 潜空间 KV (唯一随长度增长)", size=11.8, weight="700", fill=C_RED_DARK, anchor="start")
    svg.text_lines(
        3116,
        2134,
        [
            "• 仅 24 / 93 层 (25.8%) 维护随序列增长的 KV",
            "• 单层槽位: c_KV(512) + k_shared(64) = 576 dims",
            "• BF16: 24 × 576 × 2B = 27.0 KiB / token",
            "  → 1M (1,048,576 tok) 仅需 27.00 GiB / req",
            "• FP8 E4M3: 24 × 576 × 1B = 13.5 KiB / token",
            "  → 1M 上下文仅需 13.50 GiB / req",
            "• 对比压缩比: 较 HF 展开 K/V (1440 KiB/tok) 省 53.3×",
            "  较 93L 全 MLA (104.6 KiB/tok) 省 3.875×",
        ],
        size=10.3,
        line_h=19.2,
        mono=True,
        fill=C_INK,
    )

    # Box 2: 69L KDA Constant O(1) State
    svg.rect(3102, 2308, 410, 174, fill=C_TEAL_LIGHT, stroke=C_TEAL_DARK, stroke_width=1.3, rx=9)
    svg.text(3116, 2328, "69L KDA 常数状态缓存 (O(1) · 无关 1M 长度)", size=11.8, weight="700", fill=C_TEAL_DARK, anchor="start")
    svg.text_lines(
        3116,
        2348,
        [
            "• 递归矩阵状态 S_t [96, 128, 128] × 69 层:",
            "  - FP32: 69 × 6.0 MiB = 414.00 MiB / req",
            "  - BF16: 69 × 3.0 MiB = 207.00 MiB / req",
            "• 3 路短卷积状态 (Q, K, V · W=4) × 69 层:",
            "  - 3-tap 历史 (BF16): 69 × 216 KiB = 14.55 MiB",
            "  - 4-slot 环形 (BF16): 69 × 288 KiB = 19.41 MiB",
            "• 结论: 1M 长文总缓存 ≈ 27.4 GiB (BF16) / 13.9 GiB (FP8)",
        ],
        size=10.3,
        line_h=18.8,
        mono=True,
        fill=C_INK,
    )

    # Box 3: Context Length Memory Scaling Mini-Table (explicit aligned SVG columns!)
    svg.rect(3102, 2498, 410, 146, fill="#F8FAFC", stroke="#CBD5E1", stroke_width=1.2, rx=9)
    svg.text(3116, 2516, "不同上下文长度单请求总缓存 (MLA + KDA FP32)", size=11.6, weight="700", fill=C_INK, anchor="start")
    col1_x, col2_x, col3_x = 3118, 3338, 3492
    svg.text(col1_x, 2542, "上下文长度", size=10.2, weight="700", fill=C_MUTED, anchor="start")
    svg.text(col2_x, 2542, "BF16 MLA + KDA", size=10.2, weight="700", fill=C_RED_DARK, anchor="end")
    svg.text(col3_x, 2542, "FP8 MLA + KDA", size=10.2, weight="700", fill=C_TEAL_DARK, anchor="end")
    svg.add('<line x1="3116" y1="2554" x2="3496" y2="2554" stroke="#CBD5E1" stroke-width="1.1"/>', layer="shapes")
    mem_rows = [
        ("32K tokens", "1.26 GiB", "0.84 GiB"),
        ("128K tokens", "3.79 GiB", "2.11 GiB"),
        ("512K tokens", "13.92 GiB", "7.17 GiB"),
        ("1024K (1M)", "27.42 GiB", "13.92 GiB"),
    ]
    for r_i, (r_ctx, r_bf16, r_fp8) in enumerate(mem_rows):
        ry = 2568 + r_i * 19.5
        w_row = "700" if r_i == 3 else "500"
        svg.text(col1_x, ry, r_ctx, size=10.4, mono=True, weight=w_row, fill=C_INK, anchor="start")
        svg.text(col2_x, ry, r_bf16, size=10.4, mono=True, weight=w_row, fill=C_INK, anchor="end")
        svg.text(col3_x, ry, r_fp8, size=10.4, mono=True, weight=w_row, fill=C_INK, anchor="end")

    # Box 4: Signature Dark Slate Summary Card
    svg.rect(3102, 2660, 410, 220, fill="#1E293B", stroke="#0F172A", stroke_width=1.5, rx=10)
    svg.text(3120, 2682, "Kimi-K3 架构核心设计收益速览", size=13.0, weight="700", fill="#FDE68A", anchor="start")
    svg.text_lines(
        3120,
        2704,
        [
            "1. 3:1 KDA + Gated MLA (NoPE):",
            "   74% 线性层常数态 + 零 RoPE 实现 1M 上下文 13.9 GiB 缓存",
            "2. Stable LatentMoE (7168→3584, 16/896):",
            "   3.7% 极致稀疏度 + EP 通信减半 + SiTU 双软截断稳态训练",
            "3. Block AttnRes (block_size = 12):",
            "   8 块 + 局部和 9 路深度 FP32 路由，消除 93 层 PreNorm 稀释",
            "4. QAT MXFP4×MXFP8 + MoonViT-V2:",
            "   1.42 TiB 权重直装 2 节点 B200/H200，NTP 直训原生多模态",
        ],
        size=10.7,
        line_h=21.2,
        fill="#F8FAFC",
    )


def draw_footer(svg: SVGBuilder) -> None:
    svg.text(
        W / 2,
        2954,
        "Verified against moonshotai/Kimi-K3 config.json, modeling_kimi_k3.py, modeling_kimi_linear.py, model.safetensors.index.json (497,220 tensors / 1,560.86 GB) & Technical Report (arXiv:2607.24653)",
        size=13.0,
        weight="500",
        fill=C_SUBTLE,
    )


def build_svg() -> str:
    svg = SVGBuilder(W, H)
    draw_header_and_layer_map(svg)
    draw_left_column(svg)
    draw_center_backbone(svg)
    draw_right_column(svg)
    draw_footer(svg)
    return svg.render()


def find_chrome() -> str:
    env_bin = os.environ.get("CHROME_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    mac_bundle = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if Path(mac_bundle).exists():
        return mac_bundle
    raise FileNotFoundError(
        "Google Chrome / Chromium not found. Install Chrome or set CHROME_BIN=/path/to/chrome."
    )


def render_outputs(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "kimi_k3_architecture.svg"
    png_path = out_dir / "kimi_k3_architecture.png"
    jpg_path = out_dir / "kimi_k3_architecture.jpg"

    svg_content = build_svg()
    chrome = find_chrome()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_svg = Path(tmpdir) / svg_path.name
        tmp_png = Path(tmpdir) / png_path.name
        tmp_jpg = Path(tmpdir) / jpg_path.name
        tmp_svg.write_text(svg_content, encoding="utf-8")

        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={W},{H}",
            f"--screenshot={tmp_png}",
            f"file://{tmp_svg.resolve()}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not tmp_png.exists() or tmp_png.stat().st_size == 0:
            raise RuntimeError(f"Chrome screenshot failed:\n{res.stderr}")

        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        im = Image.open(tmp_png).convert("RGB")
        im.save(tmp_jpg, "JPEG", quality=95, subsampling=0)

        shutil.move(str(tmp_svg), str(svg_path))
        shutil.move(str(tmp_png), str(png_path))
        shutil.move(str(tmp_jpg), str(jpg_path))

    print(f"Wrote SVG: {svg_path} ({svg_path.stat().st_size:,} bytes)")
    print(f"Wrote PNG: {png_path} ({png_path.stat().st_size:,} bytes)")
    print(f"Wrote JPG: {jpg_path} ({jpg_path.stat().st_size:,} bytes, {im.size[0]}x{im.size[1]})")


if __name__ == "__main__":
    render_outputs(Path(__file__).resolve().parent)

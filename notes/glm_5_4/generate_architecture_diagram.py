#!/usr/bin/env python3
"""Generate publication-grade GLM-5.4 inference architecture diagram (SVG + high-res PNG/JPG).

Style modeled after the Kimi-K3 / Ling-3.3-max / DeepSeek-V4.1-Flash architecture diagrams in Poiesis:
- Clean white background, vibrant semantic color-coded modules, trapezoid projections,
  red dual-bank KV & compact DSA Index-K cache blocks with slot bars, dashed zoom-out
  connectors, and exact tensor names, shapes, dtypes, formulas, and zero-diff byte accounting
  verified against:
  - zai-org/GLM-5.4 config.json, processor_config.json, generation_config.json,
    model.safetensors.index.json (118,980 tensors / 282 shards / 780,221,386,756 B)
  - HuggingFace Transformers PR #52355 (configuration_glm_loop.py, modeling_glm_loop.py)
  - SGLang LoopLM Runtime PRs #60922 & #60975 (glm_loop.py, glm_loop_nextn.py,
    glm_loop_region_entry.cuh, glm_loop_fp8_dual_bank_decode_h64.cuh, swa_memory_pool.py)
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
        title_size: float = 19.5,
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
                size=12.2,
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
        bar_w: float = 11,
        bar_h: float = 22,
        left_n: int = 3,
        right_n: int = 3,
        fill: str = C_PINK_BAR,
        stroke: str = "#7F1D1D",
        gap: float = 0,
        dots_w: float = 26,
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
            self.text(cur + dots_w / 2, cy, "• • •", size=10.0, weight="700", fill=C_INK)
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
# Section 0: Header & Full 78L Physical -> 106S Effective (+ L78 MTP) Topology
# =============================================================================


def draw_header_and_layer_map(svg: SVGBuilder) -> None:
    svg.text(
        W / 2,
        44,
        "GLM-5.4 推理架构全景图 (754.0B Total / 744.0B Target · 78L→106S LoopLM + Dual-Bank DSA/MLA + NextN MTP + 0.66B ViT)",
        size=30.0,
        weight="800",
        fill="#0F172A",
    )

    pills = [
        ("Active: 41.3B Phys / 55.4B Compute-Equiv (+Embed&LMH)", "#DBEAFE", "#1D4ED8"),
        ("LoopLM: 26 Prelude + 2×28 Shared Loop + 24 Coda = 106S (+L78 MTP)", "#FEF3C7", "#B45309"),
        ("Dual-Bank DSA/MLA: 64H (v=256) · Top-2048 + SWA-128 · 1M Ctx", "#E0E7FF", "#3730A3"),
        ("Cache @ 1M: 46.6 GiB Raw FP8 (52.7 GiB FlashMLA) + 1.97 MiB SWA", "#FEE2E2", "#B91C1C"),
        ("Quant: Native MXFP8 (1×32 UE8M0) + BF16 · 780.22 GB (diff=0 B)", "#DCFCE7", "#166534"),
    ]
    pill_ws = [444, 536, 496, 514, 504]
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
            size=12.4,
            weight="700",
        )
        x += pw + gap

    # Full 78 physical layers + L78 MTP topology strip (y=118..290, h=172)
    sx, sy, sw, sh = 50, 118, 3500, 172
    svg.rect(sx, sy, sw, sh, fill="#F8FAFC", stroke="#CBD5E1", stroke_width=1.6, rx=12, layer="panels")
    svg.text(
        sx + 18,
        sy + 19,
        "全模型 78 物理层 → 106 有效执行槽 + L78 内置 NextN 映射图: Prelude (26L) → 权重共享 Loop (28L × 2 轮 · G₀/G₁ 阻尼门控) → Coda (24L) + MTP (L78)",
        size=13.4,
        weight="700",
        fill=C_INK,
        anchor="start",
    )

    cw, cg = 37, 3
    reg_gap = 24
    # 26 Prelude (0..25), 28 Loop (26..53), 24 Coda (54..77), 1 MTP (78)
    total_strip_w = 79 * cw + (25 + 27 + 23) * cg + 3 * reg_gap  # 2923 + 225 + 72 = 3220
    x_start = (W - total_strip_w) / 2
    cy_cell = sy + 84
    ch_cell = 42

    def cell_x(i: int) -> float:
        if i < 26:
            return x_start + i * (cw + cg)
        if i < 54:
            return x_start + 26 * cw + 25 * cg + reg_gap + (i - 26) * (cw + cg)
        if i < 78:
            return x_start + 54 * cw + 52 * cg + 2 * reg_gap + (i - 54) * (cw + cg)
        return x_start + 78 * cw + 75 * cg + 3 * reg_gap

    def draw_bracket(bx1: float, bx2: float, label: str, color: str, y_b: float) -> None:
        svg.add(
            f'<path d="M {bx1:.1f} {y_b+7:.1f} L {bx1:.1f} {y_b:.1f} L {bx2:.1f} {y_b:.1f} L {bx2:.1f} {y_b+7:.1f}" '
            f'fill="none" stroke="{color}" stroke-width="1.6"/>',
            layer="arrows",
        )
        svg.text((bx1 + bx2) / 2, y_b - 9, label, size=10.8, weight="700", fill=color)

    draw_bracket(
        cell_x(0),
        cell_x(25) + cw,
        "Prelude · L0–L25 (26L → S0–S25: 3 Dense + 23 MoE · 8 Full + 18 Shared Idx)",
        C_BLUE_DARK,
        sy + 48,
    )
    draw_bracket(
        cell_x(26),
        cell_x(53) + cw,
        "Shared Loop · L26–L53 (28L × 2 Cycles → S26–S53 [Bank A, 7F+21S] ↻ S54–S81 [Bank A∪B SWA-128, 0 Idx])",
        C_INDIGO_DARK,
        sy + 48,
    )
    draw_bracket(
        cell_x(54),
        cell_x(77) + cw,
        "Coda · L54–L77 (24L → S82–S105: 6×(1 Full + 3 Shared Idx))",
        C_TEAL_DARK,
        sy + 48,
    )
    draw_bracket(
        cell_x(78),
        cell_x(78) + cw,
        "MTP",
        C_ROSE_DARK,
        sy + 48,
    )

    # Region boundary damp gate markers
    g0_x = (cell_x(25) + cw + cell_x(26)) / 2
    g1_x = (cell_x(53) + cw + cell_x(54)) / 2
    mtp_sep_x = (cell_x(77) + cw + cell_x(78)) / 2
    for gx_m, glbl, gcol in (
        (g0_x, "G₀", C_INDIGO_DARK),
        (g1_x, "G₁", C_RED_DARK),
        (mtp_sep_x, "NextN", C_ROSE_DARK),
    ):
        svg.add(
            f'<line x1="{gx_m:.1f}" y1="{sy+54:.1f}" x2="{gx_m:.1f}" y2="{sy+114:.1f}" '
            f'stroke="{gcol}" stroke-width="1.8" stroke-dasharray="4,3"/>',
            layer="arrows",
        )
        bw = 42 if glbl == "NextN" else 28
        svg.badge(gx_m, sy + 122, glbl, fill=gcol, w=bw, h=17, size=9.2, rx=7)

    # Loop-back rail under L26..L53 (split cleanly around center badge so dashed wire never crosses text)
    loop_l = cell_x(26) + cw / 2
    loop_r = cell_x(53) + cw / 2
    loop_mid = (loop_l + loop_r) / 2
    badge_w = 520
    svg.arrow(
        [(loop_r, cy_cell + 23), (loop_r, sy + 123), (loop_mid + badge_w / 2 + 2, sy + 123)],
        color_key="indigo",
        width=1.8,
        dash="6,3",
        head_end=False,
    )
    svg.arrow(
        [(loop_mid - badge_w / 2 - 2, sy + 123), (loop_l, sy + 123), (loop_l, cy_cell + 23)],
        color_key="indigo",
        width=1.8,
        dash="6,3",
    )
    svg.badge(
        loop_mid,
        sy + 123,
        "↻ loop_cycles = 2 · 共享物理参数 L26–L53 · Cycle 1 复用 cycle0_topk[0..27] + SWA-128",
        fill="#E0E7FF",
        text_color="#312E81",
        stroke=C_INDIGO_DARK,
        w=badge_w,
        h=19,
        size=9.8,
        rx=9,
    )

    # Full indexer physical indices in L0..L77: i < 3 or i % 4 == 2 (21 target layers + L78 MTP)
    full_idx_layers = {i for i in range(78) if i < 3 or i % 4 == 2}

    for i in range(79):
        cx = cell_x(i) + cw / 2
        if i < 3:
            fill, tc, stroke, mode = C_SLATE, "#FFFFFF", "#0F172A", "Dns·F"
        elif i == 78:
            fill, tc, stroke, mode = C_ROSE, "#FFFFFF", C_ROSE_DARK, "MTP·F"
        elif 26 <= i < 54:
            if i in full_idx_layers:
                fill, tc, stroke, mode = C_VIOLET, "#FFFFFF", C_VIOLET_DARK, "2×·F"
            else:
                fill, tc, stroke, mode = C_INDIGO, "#FFFFFF", C_INDIGO_DARK, "2×·S"
        else:
            if i in full_idx_layers:
                fill, tc, stroke, mode = C_ORANGE, "#FFFFFF", C_ORANGE_DARK, "Idx·F"
            else:
                fill, tc, stroke, mode = C_TEAL, "#FFFFFF", C_TEAL_DARK, "Idx·S"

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
            size=9.6,
            sublabel=mode,
            sub_size=7.9,
            sub_color=tc,
        )
        if i < 3:
            svg.badge(cx, cy_cell - ch_cell / 2 - 2, "D", fill=C_ROSE, w=15, h=13, size=8.4, rx=5)

    # Legend strip at y = sy + 153
    legend_items = [
        (C_SLATE, "#0F172A", "L0–L2: Dense SwiGLU (12,288) + Full DSA [D]"),
        (C_ORANGE, C_ORANGE_DARK, "Prelude/Coda Full Indexer (11L: L6..22, L54..74)"),
        (C_TEAL, C_TEAL_DARK, "Prelude/Coda Shared Indexer (36L: 复用前锚点 Top-2048)"),
        (C_VIOLET, C_VIOLET_DARK, "Loop Full 锚点 (7L: L26..50 · Cyc0 算 / Cyc1 跳过)"),
        (C_INDIGO, C_INDIGO_DARK, "Loop Shared (21L: Cyc0+1 权重共享 · 双库 SWA-128)"),
        (C_ROSE, C_ROSE_DARK, "L78: 内置 NextN MTP (第 22 个 Full Indexer · 9.95B)"),
    ]
    lx = sx + 26
    ly = sy + 154
    for fill, stroke, lbl in legend_items:
        svg.rect(lx, ly - 7, 14, 14, fill=fill, stroke=stroke, stroke_width=1.2, rx=3)
        svg.text(lx + 19, ly, lbl, size=11.0, weight="600", fill=C_INK, anchor="start")
        est_w = sum(11.2 if ord(ch) > 127 else 6.1 for ch in lbl)
        lx += 19 + est_w + 18


# =============================================================================
# Section 1: Left Column (Router, MXFP8 SwiGLU, MoE, Loop DampGate, NextN/Infra, ViT)
# =============================================================================


def draw_left_column(svg: SVGBuilder) -> None:
    # =========================================================================
    # L1a: Router (GlmLoopTopkRouter)  (x=50..600, y=306..846)
    # =========================================================================
    svg.panel(50, 306, 550, 540, "Router (GlmLoopTopkRouter)", color=C_TEAL_DARK, subtitle="sigmoid · noaux_tc · 256E Top-8")

    rx = 420
    lx = 228

    svg.arrow([(rx, 830), (rx, 798)], color_key="blk")
    svg.text(rx + 10, 816, "mlp_in [T,6144] BF16", size=9.8, mono=True, fill=C_INK, anchor="start")

    svg.trap(
        rx,
        774,
        228,
        180,
        46,
        "Linear (gate.weight · BF16)",
        sublabel="[256, 6144] → FP32 Matmul",
        fill=C_TEAL,
        stroke=C_TEAL_DARK,
        size=12.4,
        sub_size=10.2,
    )
    svg.arrow([(rx, 751), (rx, 716)], color_key="blk")
    svg.text(rx + 10, 734, "logits [T,256] FP32", size=9.8, mono=True, fill=C_INK, anchor="start")

    svg.box(rx, 696, 172, 38, "Sigmoid", fill=C_TEAL, stroke=C_TEAL_DARK, size=14.0)
    svg.arrow([(rx, 677), (rx, 526)], color_key="blk")
    svg.text(rx + 12, 604, "unbiased scores\n[T,256] FP32", size=9.8, mono=True, fill=C_MUTED, anchor="start")

    svg.arrow([(rx, 664), (lx, 664), (lx, 602)], color_key="blk")

    svg.box(
        116,
        626,
        122,
        56,
        "e_score_bias",
        sublabel="[256] FP32\n全模型唯一 F32",
        fill="#CCFBF1",
        text_color=C_TEAL_DARK,
        stroke=C_TEAL_DARK,
        stroke_width=1.4,
        size=11.4,
        sub_size=9.4,
        rx=8,
    )
    svg.arrow([(116, 598), (116, 586), (lx - 16, 586)], color_key="teal")

    svg.circle_op(lx, 586, 14, "plus", fill=C_TEAL, stroke=C_TEAL_DARK)
    svg.arrow([(lx, 572), (lx, 526)], color_key="blk")
    svg.text(lx + 10, 548, "choice [T,256] FP32", size=9.4, mono=True, fill=C_MUTED, anchor="start")

    svg.box(
        lx,
        504,
        156,
        42,
        "TopK (k = 8)",
        sublabel="flat n_group = 1",
        fill=C_TEAL,
        stroke=C_TEAL_DARK,
        size=13.4,
        sub_size=10.2,
    )
    svg.arrow([(lx, 483), (lx, 366)], color_key="blk")
    svg.text(lx - 10, 412, "topk_idx", size=11.4, mono=True, weight="700", fill=C_INK, anchor="end")
    svg.text(lx + 10, 412, "[T,8] INT64", size=10.2, mono=True, fill=C_INK, anchor="start")
    svg.arrow([(lx + 78, 504), (rx - 74, 504)], color_key="blk")
    svg.text((lx + 78 + rx - 74) / 2, 491, "idx", size=9.0, mono=True, fill=C_MUTED)

    svg.box(rx, 504, 144, 40, "Gather", fill=C_TEAL, stroke=C_TEAL_DARK, size=14.0)
    svg.arrow([(rx, 484), (rx, 458)], color_key="blk")
    svg.text(rx + 10, 471, "vals [T,8] FP32", size=9.4, mono=True, fill=C_MUTED, anchor="start")

    svg.box(rx, 442, 164, 32, "/= (sum + 1e-20)", fill=C_TEAL, stroke=C_TEAL_DARK, size=12.4)
    svg.arrow([(rx, 426), (rx, 402)], color_key="blk")
    svg.text(rx + 10, 414, "norm_w [T,8] FP32", size=9.4, mono=True, fill=C_MUTED, anchor="start")

    svg.box(rx, 386, 164, 32, "× 2.5 (scale)", fill=C_TEAL_DARK, stroke="#115E59", size=12.8)
    svg.arrow([(rx, 370), (rx, 344)], color_key="blk")
    svg.text(rx + 10, 356, "topk_w [T,8] FP32", size=10.0, mono=True, weight="600", fill=C_INK, anchor="start")

    svg.rect(66, 704, 224, 128, fill=C_TEAL_LIGHT, stroke=C_TEAL, stroke_width=1.2, rx=8)
    svg.text_lines(
        76,
        714,
        [
            "• 路由精度: moe_router_dtype=fp32",
            "• 256 专家扁平 Top-8 (n_group=1)",
            "• norm_topk_prob=True · scale=2.5",
            "• e_score_correction_bias: 76×256",
            "• Cycle 1 别名共享 gate 与 bias 指针",
        ],
        size=10.6,
        line_h=21.6,
        fill=C_INK,
    )

    # =========================================================================
    # L1b: MXFP8 SwiGLU Expert / Dense MLP (GlmLoopMLP)  (x=630..1310, y=306..846)
    # =========================================================================
    svg.panel(
        630,
        306,
        680,
        540,
        "MXFP8 SwiGLU (GlmLoopMLP)",
        color=C_GREEN_DARK,
        subtitle="SiLU · swiglu_limit=None · MXFP8+UE8M0/32",
        title_size=18.5,
    )

    ux = 804
    gx = 1126

    svg.arrow([(965, 830), (965, 788)], color_key="blk", head_end=False)
    svg.text(975, 814, "x [M_e,6144] BF16/MXFP8", size=10.0, mono=True, fill=C_INK, anchor="start")
    svg.arrow([(965, 788), (ux, 788), (ux, 760)], color_key="blk")
    svg.arrow([(965, 788), (gx, 788), (gx, 760)], color_key="blk")

    svg.trap(
        ux,
        734,
        232,
        186,
        48,
        "Linear (up_proj · MXFP8)",
        sublabel="6144 → 2048 (+ [2048,192] UE8M0)",
        fill=C_GREEN,
        stroke=C_GREEN_DARK,
        size=12.4,
        sub_size=9.8,
    )
    svg.trap(
        gx,
        734,
        232,
        186,
        48,
        "Linear (gate_proj · MXFP8)",
        sublabel="6144 → 2048 (+ [2048,192] UE8M0)",
        fill=C_GREEN,
        stroke=C_GREEN_DARK,
        size=12.4,
        sub_size=9.8,
    )

    svg.arrow([(ux, 710), (ux, 676)], color_key="blk")
    svg.arrow([(gx, 710), (gx, 676)], color_key="blk")
    svg.text(ux - 10, 692, "up [M_e,2048] BF16", size=9.4, mono=True, fill=C_INK, anchor="end")
    svg.text(gx + 10, 692, "g [M_e,2048] BF16", size=9.4, mono=True, fill=C_INK, anchor="start")

    svg.box(
        ux,
        650,
        216,
        48,
        "Identity (Unclamped)",
        sublabel="swiglu_limit = None (无软截断)",
        fill="#DCFCE7",
        text_color="#166534",
        stroke=C_GREEN_DARK,
        size=12.4,
        sub_size=10.0,
    )
    svg.box(
        gx,
        650,
        238,
        48,
        "SiLU(g) = g · σ(g)",
        sublabel="silu_mul_mxfp8.cuh 核内量化",
        fill="#A3D95B",
        text_color="#1A2E05",
        stroke=C_GREEN_DARK,
        size=12.8,
        sub_size=10.0,
    )

    svg.arrow([(ux, 626), (ux, 578)], color_key="blk")
    svg.arrow([(gx, 626), (gx, 560), (ux + 18, 560)], color_key="blk")
    svg.text(gx + 10, 594, "act_g [M_e,2048] BF16", size=9.2, mono=True, fill=C_INK, anchor="start")
    svg.text(972, 578, "SiLU(g) ⊙ up → 动态 MXFP8 量化", size=9.8, mono=True, fill=C_GREEN_DARK)

    svg.circle_op(ux, 560, 16, "mul", fill=C_GREEN, stroke=C_GREEN_DARK)
    svg.arrow([(ux, 544), (ux, 494)], color_key="blk")
    svg.text(ux + 12, 518, "inter [M_e,2048]\nMXFP8+UE8M0", size=9.4, mono=True, fill=C_INK, anchor="start")

    svg.trap(
        ux,
        468,
        186,
        234,
        48,
        "Linear (down_proj · MXFP8)",
        sublabel="2048 → 6144 (+ [6144,64] UE8M0)",
        fill=C_GREEN,
        stroke=C_GREEN_DARK,
        size=12.4,
        sub_size=9.8,
    )
    svg.arrow([(ux, 444), (ux, 356)], color_key="blk")
    svg.text(ux + 12, 386, "y_e [M_e,6144]\nBF16", size=10.2, mono=True, weight="600", fill=C_INK, anchor="start")

    svg.rect(960, 350, 332, 188, fill=C_GREEN_LIGHT, stroke=C_GREEN, stroke_width=1.4, rx=10)
    svg.text_lines(
        974,
        360,
        [
            "• 路由专家 (L3–77 + L78 · 256E/层):",
            "  6144→2048→6144 · 37.75M / 38.93 MB",
            "  MXFP8 E4M3 + [1,32] UE8M0 (1.03125 B/p)",
            "• 共享专家 (1E/层 · MXFP8):",
            "  6144→2048→6144 · 37.75M / 38.93 MB",
            "• L0–L2 稠密 MLP (first_k_dense=3):",
            "  [T,6144]→[T,12288]→[T,6144] (226.5M/L)",
            "• HF 权重加载合并 gate+up → gate_up_proj",
        ],
        size=10.8,
        line_h=21.6,
        fill=C_INK,
    )

    # =========================================================================
    # L2: GlmLoopMoE Layer (L3-L77 + L78)  (x=50..1310, y=876..1326)
    # =========================================================================
    svg.panel(
        50,
        876,
        1260,
        450,
        "GlmLoopMoE Layer (L3–L77 + L78 MTP)",
        color=C_BLUE_DARK,
        subtitle="Full-Width 6144 · 256E Top-8 + 1 Shared · MXFP8 · MegaMoE / DeepEP",
    )

    # Bottom input bus at y=1296
    svg.arrow([(556, 1318), (556, 1296)], color_key="blk", head_end=False)
    svg.text(568, 1310, "mlp_in [T,6144] BF16/MXFP8", size=10.4, mono=True, fill=C_INK, anchor="start")
    svg.arrow([(556, 1296), (196, 1296), (196, 1266)], color_key="blk")
    svg.arrow([(556, 1296), (556, 1252)], color_key="blk")
    svg.arrow([(556, 1296), (890, 1296), (890, 1172)], color_key="blk")
    svg.text(898, 1236, "mlp_in\n[T,6144]\nMXFP8", size=9.0, mono=True, fill=C_INK, anchor="start")

    # Left: Router Gate
    svg.box(
        196,
        1236,
        220,
        54,
        "Router (GlmLoopTopkRouter)",
        sublabel="6144 → 256 · Top-8 active",
        fill=C_TEAL,
        stroke=C_TEAL_DARK,
        size=12.6,
        sub_size=10.6,
    )
    svg.arrow([(196, 1209), (196, 1114), (334, 1114)], color_key="teal", dash="5,4", width=1.8)
    svg.text(204, 1152, "idx [T,8] I64\nw [T,8] F32", size=9.4, mono=True, weight="700", fill=C_TEAL_DARK, anchor="start")

    # Center: Dispatch -> 256 Routed Experts -> Weighted Combine
    svg.badge(
        556,
        1230,
        "MegaMoE / DeepEP / TRTLLM-MXFP8 Dispatch [T, 6144]",
        fill="#DBEAFE",
        text_color="#1E40AF",
        stroke=C_BLUE_DARK,
        w=340,
        h=24,
        size=10.4,
    )
    svg.arrow([(556, 1218), (556, 1170)], color_key="blk")
    svg.text(566, 1194, "x_disp [M_e,6144] MXFP8 (∑M_e=8T)", size=9.2, mono=True, fill=C_INK, anchor="start")

    svg.rect(336, 1066, 440, 102, fill="#F8FAFC", stroke=C_BLUE, stroke_width=1.6, rx=10, dash="7,4")
    svg.text(350, 1084, "256 Routed Experts (MXFP8 · 6144→2048→6144 · Top-8)", size=11.2, weight="700", fill=C_BLUE_DARK, anchor="start")
    svg.box(406, 1130, 106, 42, "E0 (SwiGLU)", fill=C_GREEN, stroke=C_GREEN_DARK, size=11.6)
    svg.box(526, 1130, 106, 42, "E1 (SwiGLU)", fill=C_GREEN, stroke=C_GREEN_DARK, size=11.6)
    svg.text(612, 1130, "• • •", size=15.0, weight="800", fill=C_INK)
    svg.box(704, 1130, 116, 42, "E255 (SwiGLU)", fill=C_GREEN, stroke=C_GREEN_DARK, size=11.4)

    svg.arrow([(556, 1066), (556, 1018)], color_key="blk")
    svg.text(566, 1042, "y_e [M_e,6144] BF16", size=9.4, mono=True, fill=C_INK, anchor="start")
    svg.box(
        556,
        992,
        324,
        44,
        "Weighted Combine: ∑_{i=1}^{8} w_i · E_{idx_i}(x)",
        sublabel="Cycle 0/1 共享专家存储 · FP32 累加 → [T, 6144] BF16",
        fill=C_PERI,
        stroke=C_PERI_DARK,
        size=11.8,
        sub_size=9.6,
    )

    # Right branch: 1 Shared Expert (MXFP8)
    svg.rect(800, 1042, 180, 128, fill=C_GREEN_LIGHT, stroke=C_BLUE, stroke_width=1.6, rx=10, dash="7,4")
    svg.text(890, 1060, "1 Shared (MXFP8)", size=11.8, weight="700", fill=C_BLUE_DARK)
    svg.box(
        890,
        1114,
        156,
        66,
        "Shared GlmLoopMLP",
        sublabel="6144 → 2048 → 6144\nSwiGLU (常驻并行)",
        fill=C_GREEN,
        stroke=C_GREEN_DARK,
        size=11.8,
        sub_size=9.8,
    )

    # Combine + at (720, 934) cleanly below L2 header (label placed cleanly to left of arrow)
    svg.circle_op(720, 934, 15, "plus", fill=C_BLUE, stroke=C_BLUE_DARK)
    svg.arrow([(556, 970), (556, 934), (703, 934)], color_key="blk")
    svg.text(566, 952, "routed_out [T,6144] BF16", size=9.2, mono=True, fill=C_INK, anchor="start")
    svg.arrow([(890, 1042), (890, 934), (737, 934)], color_key="blk")
    svg.text(898, 990, "shared_out\n[T,6144]\nBF16", size=9.0, mono=True, fill=C_INK, anchor="start")
    svg.arrow([(720, 919), (720, 894)], color_key="blk")
    svg.text(710, 908, "moe_out [T,6144] BF16", size=10.2, mono=True, fill=C_INK, anchor="end")

    # Right summary card
    svg.rect(1002, 922, 288, 384, fill=C_BLUE_LIGHT, stroke=C_BLUE, stroke_width=1.4, rx=10)
    svg.text(1018, 942, "GlmLoopMoE 精确核算", size=13.4, weight="700", fill=C_BLUE_DARK, anchor="start")
    svg.text_lines(
        1018,
        964,
        [
            "• 目标层: L3–L77 (75 物理 / 103 有效槽)",
            "• 每层总参数: 9.703B (10.01 GB)",
            "  - 256 路由专家: 9.664B (MXFP8)",
            "  - 1 共享专家:   37.75M (MXFP8)",
            "  - Router Gate:   1.57M (BF16/F32)",
            "• 75 目标层合计: 727.72B (750.58 GB)",
            "  (占 743.4B 文本主干 97.89%)",
            "• 单槽激活: 341.31M / 有效层",
            "  (8 路由 + 1 共享 = 9×37.75M + Gate)",
            "• 物理唯一激活 (75L): 25.60B",
            "• 等效算力激活 (103S): 35.16B",
            "• 另含 L78 MTP 同构 MoE: 9.703B",
            "• Blackwell: post_norm 融合 Mega 量化",
            "• Hopper/PPU: DeepEP / SAIL MegaMoE",
        ],
        size=11.0,
        line_h=23.0,
        fill=C_INK,
    )

    svg.zoom_line(196, 1209, 50, 846, color=C_TEAL_DARK, dash="7,5")
    svg.zoom_line(306, 1209, 600, 846, color=C_TEAL_DARK, dash="7,5")
    svg.zoom_line(406, 1066, 630, 846, color=C_GREEN_DARK, dash="7,5")
    svg.zoom_line(704, 1066, 1310, 846, color=C_GREEN_DARK, dash="7,5")

    # =========================================================================
    # L3: LoopLM Gated Progressive Update & Weight-Sharing  (x=50..1310, y=1356..1846)
    # =========================================================================
    svg.panel(
        50,
        1356,
        1260,
        490,
        "LoopLM 门控渐进更新 & 权重共享机制 (GlmLoopDampGate · loop_cycles = 2)",
        color=C_INDIGO_DARK,
        subtitle="x_{c+1} = x_c + β_c ⊙ (z_c − x_c) · 无参 RMSNorm + 逐 Token 标量阻尼门",
    )

    # Left half: GlmLoopDampGate mathematical flow (x=72..674, y=1404..1826)
    svg.rect(72, 1404, 602, 422, fill="#FAF9FF", stroke=C_INDIGO, stroke_width=1.5, rx=10, dash="6,4")
    svg.text(88, 1424, "逐 Token 阻尼门控更新流 (loop_region_gate_1_{0,1} → loop_damp_gates)", size=12.8, weight="700", fill=C_INDIGO_DARK, anchor="start")

    # Cycle input x_c box
    svg.box(
        373,
        1466,
        412,
        42,
        "Cycle c 输入状态: x_c [T, 6144] BF16",
        sublabel="c = 0: 来自 Prelude L25 输出 x₀  |  c = 1: 来自 Cycle 0 融合输出 x₁",
        fill=C_INDIGO,
        stroke=C_INDIGO_DARK,
        size=12.0,
        sub_size=9.4,
    )

    # Three downward paths from x_c:
    # Left (x=144): identity bypass x_c
    # Middle (x=330): damp gate branch -> beta_c
    # Right (x=558): 28L shared stack -> z_c
    svg.arrow([(220, 1487), (144, 1487), (144, 1662), (254, 1662)], color_key="indigo", dash="5,4", width=1.8)
    svg.text(136, 1574, "cycle_input\nx_c\n[T,6144]\nBF16", size=8.8, mono=True, weight="700", fill=C_INDIGO_DARK, anchor="end")

    svg.arrow([(330, 1487), (330, 1510)], color_key="indigo")
    svg.text(338, 1498, "x_c [T,6144] BF16", size=8.6, mono=True, fill=C_MUTED, anchor="start")
    svg.box(
        330,
        1536,
        244,
        48,
        "无参 F.rms_norm(x_c, (6144,))",
        sublabel="无权重参数 · 使用 dtype 默认 eps\n→ gate_c: Linear(6144→1, bias) BF16",
        fill="#E0E7FF",
        text_color="#1E1B4B",
        stroke=C_INDIGO_DARK,
        size=11.0,
        sub_size=9.0,
    )
    svg.arrow([(330, 1560), (330, 1582)], color_key="indigo")
    svg.text(338, 1571, "gate_logit [T,1] BF16", size=8.6, mono=True, fill=C_MUTED, anchor="start")
    svg.box(
        330,
        1598,
        244,
        28,
        "β_c = σ(gate_c(rms_norm(x_c))) [T,1]",
        fill=C_VIOLET,
        stroke=C_VIOLET_DARK,
        size=10.4,
    )
    svg.arrow([(330, 1612), (330, 1636)], color_key="violet")
    svg.text(338, 1624, "β_c [T,1] BF16", size=8.8, mono=True, weight="700", fill=C_VIOLET_DARK, anchor="start")

    svg.arrow([(528, 1487), (558, 1487), (558, 1512)], color_key="orange")
    svg.text(566, 1498, "x_c [T,6144]", size=8.6, mono=True, fill=C_ORANGE_DARK, anchor="start")
    svg.box(
        558,
        1562,
        196,
        96,
        "28L 共享循环体\n(L26 → L53)",
        sublabel="c=0: S26–S53 (Bank A)\nc=1: S54–S81 (A∪B)\n输出 z_c [T, 6144]",
        fill=C_ORANGE_LIGHT,
        text_color=C_ORANGE_DARK,
        stroke=C_ORANGE_DARK,
        stroke_width=1.6,
        size=11.4,
        sub_size=9.3,
    )
    svg.arrow([(558, 1610), (558, 1662), (498, 1662)], color_key="orange")
    svg.text(566, 1636, "z_c [T,6144]\nBF16", size=8.8, mono=True, weight="700", fill=C_ORANGE_DARK, anchor="start")

    # Blend output box
    svg.box(
        376,
        1662,
        240,
        48,
        "门控渐进融合 (Cycle Commit)",
        sublabel="x_{c+1} = x_c + β_c ⊙ (z_c − x_c)\n= (1 − β_c) x_c + β_c z_c",
        fill=C_INDIGO_DARK,
        stroke="#312E81",
        size=11.4,
        sub_size=9.4,
    )
    svg.arrow([(376, 1686), (376, 1716)], color_key="indigo", width=1.9)
    svg.text(386, 1701, "x_{c+1} [T,6144] BF16 → Cycle 1 / Coda", size=9.4, mono=True, weight="700", fill=C_INDIGO_DARK, anchor="start")

    svg.rect(90, 1722, 566, 92, fill="#EEF2FF", stroke="#C7D2FE", stroke_width=1.2, rx=8)
    svg.text_lines(
        102,
        1730,
        [
            "• 训练初始化: w = 0, bias = −ln(loop_cycles − 1) = 0 → 初始 β = 0.5 抑制循环激活幅值爆炸",
            "• 边界融合核 (SGLang glm_loop_region_entry.cuh, M ≤ 16, SM90+):",
            "  在 S26 / S54 / S82 单次 PDL Launch 融合 residual fold + 上轮 blend + 无参 RMSNorm",
            "  + gate_w 点积 + σ + cycle_input 写入，替代 5–8 个零散核并逐算子复现 BF16 舍入",
        ],
        size=10.4,
        line_h=19.6,
        fill=C_INK,
    )

    # Right half: Cycle 0 vs Cycle 1 & GlmLoopSharedSlots.rebind (x=694..1288, y=1404..1826)
    svg.rect(694, 1404, 594, 422, fill="#FFFFFF", stroke=C_INDIGO, stroke_width=1.5, rx=10)
    svg.text(712, 1424, "Cycle 0 (S26–S53) vs. Cycle 1 (S54–S81) 运行时契约", size=13.0, weight="700", fill=C_INDIGO_DARK, anchor="start")

    steps_loop = [
        ("① 权重零拷贝别名 (GlmLoopSharedSlots.rebind)", "量化后处理仅在 Cycle 0 跑一次；随后将 S54–81 的 Parameters、UE8M0 缩放、e_score_bias、w_kc/w_vc 绑定至 S26–53", "#EEF2FF", C_INDIGO_DARK, C_INDIGO_DARK),
        ("② Cycle 0 全局构图 (S26–S53 → Bank A + Top-K 快照)", "执行 7 Full + 21 Shared DSA Indexer，写入 1M 级 Bank A 全长 MLA 缓存，并锁存 28 份 cycle0_topk[0..27]", C_TEAL_LIGHT, C_TEAL_DARK, C_TEAL_DARK),
        ("③ Cycle 1 零索引开销 (S54–S81 → 0 Indexers)", "所有 28 槽 (含物理锚点 L26,30,…,50) 均强制设为 shared，直接复用配对 Cycle 0 的 cycle0_topk[offset]", "#F5F3FF", C_VIOLET_DARK, C_VIOLET_DARK),
        ("④ Cycle 1 双库混合注意力 (Bank A Top-2048 ∪ Bank B SWA-128)", "仅写 128-token 局部滑窗 Bank B，与 Bank A 的全局 Top-2048 拼入单次 Softmax (近窗重叠 token 保留双轮表征)", "#FEF3C7", "#92400E", C_ORANGE_DARK),
        ("⑤ 退出至 Coda (S82–S105 · 24L 接续全局链)", "S82 完成 Cycle 1 阻尼融合 x₂；L54 (54%4==2) 恰为 Full Indexer 锚点，独立开启 Coda 的 6×(1F+3S) 索引链", "#FFE4E6", C_RED_DARK, C_RED),
    ]
    sy_lp = 1446
    for idx_s, (st_title, st_sub, st_bg, st_fg, st_stk) in enumerate(steps_loop):
        svg.box(
            991,
            sy_lp + 30,
            558,
            58,
            st_title,
            sublabel=st_sub,
            fill=st_bg,
            text_color=st_fg,
            stroke=st_stk,
            stroke_width=1.4,
            rx=8,
            size=11.4,
            sub_size=9.4,
        )
        if idx_s < len(steps_loop) - 1:
            svg.arrow([(991, sy_lp + 59), (991, sy_lp + 74)], color_key="indigo", width=1.6)
        sy_lp += 74

    # =========================================================================
    # L4: Built-in NextN MTP (L78) & Serving Systems Co-Design  (x=50..1310, y=1876..2312)
    # =========================================================================
    svg.panel(
        50,
        1876,
        1260,
        436,
        "Built-in NextN MTP (L78 · 9.95B) & Serving Systems Co-Design",
        color=C_ROSE_DARK,
        subtitle="内置 EAGLE 投机草稿 · SM10x 双库融合核 · LoopLM 并行与 KV 分片约束",
    )

    infra_cards = [
        (
            72,
            "内置 NextN MTP 草稿头 (L78 / S106)",
            C_ROSE_LIGHT,
            C_ROSE_DARK,
            [
                "• 随主权重内嵌 (9.953B / 10.34 GB · 物理 L78):",
                "  输入: embed(y_t) [T,6144] ∥ h_target [T,6144]",
                "• 特征融合 (BF16 · fuse_eh_norm=False):",
                "  cat(enorm(e), hnorm(h)) → [T,12288] BF16",
                "  → eh_proj [6144,12288] → h_mtp [T,6144] BF16",
                "• 单层完整 Decoder + 第 22 个 Full Indexer:",
                "  165M MLA + 9.4M Idx + 9.70B MoE → [T,6144]",
                "• 共享主模型 embed_tokens 与 untied lm_head:",
                "  shared_head.norm → logits [T,154880] BF16",
                "• 线性链草稿输出: draft_ids [B, γ] INT64",
                "  (EAGLE topk=1 · TP 3/1/4 · DP 5/1/6 · IdxShare)",
            ],
        ),
        (
            482,
            "Blackwell / Hopper 定制融合算子",
            C_BLUE_LIGHT,
            C_BLUE_DARK,
            [
                "• Dual-Bank Sparse MLA Decode (SM10x):",
                "  glm_loop_fp8_dual_bank_decode_h64.cuh",
                "  单 Launch 单 Softmax 聚簇 Split-K 读双库",
                "• Raw FP8 写入转换 (kv_fp8_cast_on_write):",
                "  Blackwell trtllm/prims_ts 576 B/tok/层",
                "  Hopper flashmla_sparse 打包 656 B/tok/层",
                "• MXFP8 Norm 融合 (precompile_kernels):",
                "  RMSNorm + g32 swizzled quant 跳过 BF16",
                "• Loop 边界 PDL 融合核 (M ≤ 16):",
                "  glm_loop_region_entry.cuh 减 5–8 次启动",
                "• MegaMoE + DeepGEMM ≥ 0.3.0 / TRTLLM",
            ],
        ),
        (
            892,
            "LoopLM 并行拓扑与逻辑页 KV 分片",
            C_TEAL_LIGHT,
            C_TEAL_DARK,
            [
                "• Pipeline Parallel 严格约束: PP ∈ {1, 3}",
                "  PP3 按区切分 26 / 56 / 24 (Prelude/Loop/Coda)",
                "  禁止 PP2 (循环体内切分会撕裂阻尼融合)",
                "• Decode CP 约束: 禁止 DCP > 1",
                "  (双库 Decode 要求 Bank A 与 B 同卡驻留)",
                "• 1M Prefill CP (PCP4/8) + KV 分片:",
                "  --enable-kv-cache-sharding (PR #60975)",
                "  仅条带化 78L Bank A (省 75%–87.5% HBM)",
                "  Cycle 1 跳过 Index-K AG 并重聚 Chunk 行",
                "• 28L SWA-128 保持不切分 (PD 仅 Rank0 传)",
                "• 支持 HiSparse 卸载 Bank A (保留在卡 SWA)",
            ],
        ),
    ]
    for cx0, c_title, c_bg, c_col, c_lines in infra_cards:
        svg.rect(cx0, 1924, 394, 366, fill=c_bg, stroke=c_col, stroke_width=1.6, rx=10)
        svg.box(cx0 + 197, 1948, 370, 32, c_title, fill=c_col, text_color="#FFFFFF", rx=7, size=12.4)
        svg.text_lines(cx0 + 14, 1974, c_lines, size=11.0, line_h=27.6, fill=C_INK)

    # =========================================================================
    # L5: GlmLoopVisionModel + Conv2d Downsample + SwiGLU Merger (0.66B)  (x=50..1310, y=2342..2922)
    # =========================================================================
    svg.panel(
        50,
        2342,
        1260,
        580,
        "GlmLoopVisionModel + Conv2d Downsample + SwiGLU PatchMerger (0.66B BF16)",
        color=C_SKY_DARK,
        subtitle="24L ViT (404.2M) + Conv2d 2×2 (25.2M) + SwiGLU Merger (226.5M) → 6144",
    )

    vx1 = 212
    svg.box(
        vx1,
        2864,
        244,
        44,
        "Image / Video Input",
        sublabel="图: 16–8K tok · 视: 2fps · 16–240K tok",
        fill=C_SKY_LIGHT,
        text_color=C_SKY_DARK,
        stroke=C_SKY,
        size=12.4,
        sub_size=9.8,
    )
    svg.arrow([(vx1, 2842), (vx1, 2806)], color_key="sky")
    svg.text(vx1 + 10, 2824, "RGB [B,t,3,H,W] BF16", size=8.8, mono=True, fill=C_INK, anchor="start")
    svg.box(
        vx1,
        2782,
        244,
        46,
        "3D Patchify ([2, 14, 14] × 3)",
        sublabel="视频按时间戳拆分为单帧 [1, H, W] 网格",
        fill=C_SKY,
        stroke=C_SKY_DARK,
        size=12.0,
        sub_size=9.6,
    )
    svg.arrow([(vx1, 2759), (vx1, 2722)], color_key="sky")
    svg.text(vx1 + 10, 2740, "patches [L_p,3,2,14,14] BF16", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(
        vx1,
        2688,
        252,
        64,
        "GlmLoopVisionPatchEmbed",
        sublabel="Conv3d(3→1024, k=[2,14,14], s=[2,14,14])\nbias=True · 1.21M BF16 → [L_p, 1024]",
        fill=C_SKY_DARK,
        stroke="#0C4A6E",
        size=11.8,
        sub_size=9.4,
    )

    svg.arrow([(vx1, 2656), (vx1, 2582), (378, 2582), (378, 2872), (618, 2872), (618, 2856)], color_key="sky")
    svg.text(295, 2568, "x_vis [L_p,1024] BF16", size=10.2, mono=True, fill=C_INK)

    svg.rect(76, 2398, 284, 146, fill=C_SKY_LIGHT, stroke=C_SKY, stroke_width=1.2, rx=8)
    svg.text_lines(
        88,
        2408,
        [
            "• 24L ViT (全 BF16 · 无量化):",
            "  hidden=1024 · 16h×64d · inter=4096",
            "• attention_bias = True (qkv/proj/mlp 含偏置)",
            "• Per-Head q_norm / k_norm (RMSNorm 64)",
            "• Axial 2D-RoPE (16H+16W 频率对全维旋转)",
            "• 图像/视频共用占位符 <|image|>(154854)",
        ],
        size=10.5,
        line_h=21.2,
        fill=C_INK,
    )

    # Middle: 24x GlmLoopVisionBlock (x=402..834, y=2398..2896)
    svg.rect(402, 2398, 432, 498, fill="#F8FDFF", stroke=C_SKY_DARK, stroke_width=1.8, rx=12, dash="8,5")
    svg.text(420, 2418, "24× GlmLoopVisionBlock (双向 Varlen FA2)", size=13.2, weight="700", fill=C_SKY_DARK, anchor="start")

    vcx = 618
    svg.box(vcx, 2838, 294, 34, "norm1 (RMSNorm · 1024 · 1e-5)", fill=C_SKY, stroke=C_SKY_DARK, size=12.2)
    svg.arrow([(vcx, 2821), (vcx, 2794)], color_key="sky")
    svg.text(vcx + 10, 2807, "[L_p,1024] BF16", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(
        vcx,
        2762,
        366,
        60,
        "qkv (1024→3072, bias) + q/k_norm (64)",
        sublabel="qkv[L_p,3,16,64] + Axial 2D-RoPE + FA2 + proj(1024→1024, b)",
        fill=C_SKY_DARK,
        stroke="#0C4A6E",
        size=11.8,
        sub_size=9.2,
    )
    svg.arrow([(vcx, 2732), (vcx, 2704)], color_key="sky")
    svg.text(vcx + 10, 2718, "attn_out [L_p,1024] BF16", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.circle_op(vcx, 2690, 13, "plus", fill=C_SKY, stroke=C_SKY_DARK)
    svg.arrow([(430, 2872), (430, 2690), (vcx - 15, 2690)], color_key="sky", dash="5,4")
    svg.arrow([(vcx, 2677), (vcx, 2648)], color_key="sky")
    svg.text(vcx + 10, 2662, "[L_p,1024] BF16", size=8.6, mono=True, fill=C_INK, anchor="start")

    svg.box(vcx, 2630, 294, 34, "norm2 (RMSNorm · 1024 · 1e-5)", fill=C_SKY, stroke=C_SKY_DARK, size=12.2)
    svg.arrow([(vcx, 2613), (vcx, 2584)], color_key="sky")
    svg.text(vcx + 10, 2598, "[L_p,1024] BF16", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(
        vcx,
        2554,
        366,
        56,
        "GlmLoopVisionMLP (SwiGLU · bias=True)",
        sublabel="gate/up [L_p,4096] (SiLU) · down [L_p,1024] BF16",
        fill=C_GREEN,
        stroke=C_GREEN_DARK,
        size=12.2,
        sub_size=9.6,
    )
    svg.arrow([(vcx, 2526), (vcx, 2496)], color_key="sky")
    svg.text(vcx + 10, 2511, "mlp_out [L_p,1024] BF16", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.circle_op(vcx, 2482, 13, "plus", fill=C_SKY, stroke=C_SKY_DARK)
    svg.arrow([(430, 2662), (430, 2482), (vcx - 15, 2482)], color_key="sky", dash="5,4")

    svg.arrow([(vcx, 2469), (vcx, 2442), (864, 2442), (864, 2864), (918, 2864)], color_key="sky")
    svg.text(695, 2431, "x_vit [L_p,1024] BF16", size=9.0, mono=True, fill=C_INK, anchor="start")

    # Right inside L5 (ax = 1094)
    ax = 1094
    svg.box(ax, 2864, 346, 34, "post_layernorm (RMSNorm 1024)", fill=C_SKY, stroke=C_SKY_DARK, size=12.2)
    svg.arrow([(ax, 2847), (ax, 2816)], color_key="sky")
    svg.text(ax + 10, 2831, "[N_vis,1024,2,2] BF16 (N=L_p/4)", size=8.6, mono=True, fill=C_INK, anchor="start")

    svg.box(
        ax,
        2786,
        346,
        56,
        "downsample: Conv2d(1024→6144, k=2, s=2)",
        sublabel="2×2 空间下采样直映 6144 (bias=True · 25.17M BF16)",
        fill="#E0F2FE",
        text_color=C_SKY_DARK,
        stroke=C_SKY_DARK,
        size=11.6,
        sub_size=9.5,
    )
    svg.arrow([(ax, 2758), (ax, 2726)], color_key="sky")
    svg.text(ax + 10, 2742, "down [N_vis,6144] BF16", size=8.8, mono=True, fill=C_INK, anchor="start")

    svg.box(
        ax,
        2698,
        346,
        52,
        "merger.proj (6144→6144) → LayerNorm → GELU",
        sublabel="post_projection_norm (LayerNorm w+b, eps=1e-5)",
        fill=C_SKY_DARK,
        stroke="#0C4A6E",
        size=11.4,
        sub_size=9.4,
    )
    svg.arrow([(ax, 2672), (ax, 2640)], color_key="sky")
    svg.text(ax + 10, 2656, "[N_vis,6144] BF16", size=8.8, mono=True, fill=C_INK, anchor="start")

    svg.trap(
        ax,
        2610,
        280,
        344,
        56,
        "merger SwiGLU (6144 → 10,240 → 6144)",
        sublabel="gate/up [N_vis,10240] → down [N_vis,6144] (226.5M BF16)",
        fill=C_GREEN_DARK,
        stroke="#365314",
        size=11.6,
        sub_size=9.4,
    )
    svg.arrow([(ax, 2582), (ax, 2536)], color_key="sky")
    svg.text(ax + 10, 2558, "vis_emb [N_vis,6144] BF16", size=9.0, mono=True, fill=C_INK, anchor="start")

    svg.box(
        ax,
        2488,
        366,
        86,
        "Multimodal Span Scatter ([N_vis, 6144])",
        sublabel="图/视共用占位 token <|image|>(154854)\n由起止边界区分: img 154830/31 · vid 154832/33\n并同步生成 3D-MRoPE [3, B, T] 坐标 (T, H, W)",
        fill="#BAE6FD",
        text_color="#0C4A6E",
        stroke=C_SKY_DARK,
        size=11.8,
        sub_size=9.3,
    )


# =============================================================================
# Section 2: Center Backbone Spine (78 Physical -> 106 Effective + L78 NextN)
# =============================================================================


def draw_center_backbone(svg: SVGBuilder) -> None:
    cx = 1740

    # Top Readout + Built-in NextN MTP Tap (y=316..590)
    svg.box(
        cx,
        342,
        466,
        50,
        "Built-in NextN MTP Draft (L78 / S106 · 9.95B)",
        sublabel="cat(enorm(e),hnorm(h))[T,12288]→eh_proj→1L→draft_ids[B,γ] (topk=1)",
        fill=C_ROSE_LIGHT,
        text_color=C_ROSE_DARK,
        stroke=C_ROSE_DARK,
        stroke_width=1.8,
        dash="7,4",
        size=12.2,
        sub_size=9.3,
        rx=11,
    )
    svg.arrow([(cx, 396), (cx, 369)], color_key="rose", dash="5,4")
    svg.text(cx + 10, 382, "h_final+embed [T,6144] BF16 → [B,γ]", size=8.6, mono=True, fill=C_ROSE_DARK, anchor="start")

    svg.box(cx, 414, 326, 34, "Next-Token Logits [B, T, 154,880]", fill="#F1F5F9", text_color=C_INK, stroke="#64748B", size=12.6, rx=9)
    svg.arrow([(cx, 458), (cx, 433)], color_key="blk")
    svg.text(cx + 10, 445, "logits [B,T,154880] BF16/F32", size=8.8, mono=True, fill=C_INK, anchor="start")

    svg.box(cx, 480, 356, 42, "Untied LM-Head (lm_head.weight · BF16)", sublabel="6144 → 154,880 (0.952B · tie_word_embeddings=False)", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.6, sub_size=10.0)
    svg.arrow([(cx, 526), (cx, 503)], color_key="blk")
    svg.text(cx + 10, 514, "h_norm [T,6144] BF16", size=8.8, mono=True, fill=C_INK, anchor="start")

    svg.box(cx, 543, 296, 32, "Final RMSNorm (model.norm · 6144 · 1e-5)", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.0)
    svg.arrow([(cx, 590), (cx, 561)], color_key="blk")
    svg.text(cx + 10, 575, "h_final [T,6144] BF16", size=9.0, mono=True, fill=C_INK, anchor="start")

    # =========================================================================
    # Stage 3: Coda Region · 24x (L54-L77 -> Slots S82-S105, y=590..896)
    # =========================================================================
    svg.rect(1445, 590, 590, 306, fill="#F0FDFA", stroke=C_TEAL_DARK, stroke_width=2.0, rx=14, dash="10,6", layer="panels")
    svg.text(1465, 611, "Stage 3 · Coda Region (24× · L54–L77)", size=15.0, weight="800", fill=C_TEAL_DARK, anchor="start")
    svg.text(2015, 611, "Slots S82–S105 · 6×(1F+3S)", size=11.8, weight="700", fill=C_TEAL_DARK, anchor="end")

    svg.box(cx, 654, 376, 46, "GlmLoopMoE (256E Top-8 + 1 Shared · MXFP8)", sublabel="6144→2048→6144 · 9.70B/L · Residual Add (+)", fill="#FFFFFF", text_color=C_BLUE_DARK, stroke=C_BLUE_DARK, stroke_width=1.8, dash="6,4", size=12.2, sub_size=9.6)
    svg.arrow([(cx, 702), (cx, 679)], color_key="blk")
    svg.text(cx + 10, 690, "mlp_in [T,6144] MXFP8", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx, 716, 304, 26, "post_attention_layernorm (RMSNorm 6144)", fill=C_BLUE, stroke=C_BLUE_DARK, size=11.0)
    svg.arrow([(cx, 754), (cx, 731)], color_key="blk")
    svg.text(cx + 10, 742, "attn_out (+res) [T,6144] BF16", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx, 783, 396, 54, "Single-Bank Sparse MLA (Bank A · Top-2048)", sublabel="L54 锚点重启 1:3 IndexShare 链 (6 Full: L54,58,62,66,70,74)\n64H · q_lora=2048 · kv_lora=512 · qk=v=256 · MRoPE", fill=C_ORANGE_LIGHT, text_color=C_ORANGE_DARK, stroke=C_ORANGE_DARK, stroke_width=1.8, dash="6,4", size=12.2, sub_size=9.3)
    svg.arrow([(cx, 843), (cx, 812)], color_key="blk")
    svg.text(cx + 10, 827, "h_norm [T,6144] MXFP8", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx, 858, 304, 26, "input_layernorm (RMSNorm 6144)", fill=C_BLUE, stroke=C_BLUE_DARK, size=11.0)

    svg.arrow([(cx, 926), (cx, 873)], color_key="indigo", width=2.2)
    svg.text(cx + 10, 911, "x₂ [T,6144] BF16", size=9.0, mono=True, weight="700", fill=C_INDIGO_DARK, anchor="start")

    # =========================================================================
    # Stage 2: Weight-Shared Loop Region · 28L x 2 Cycles = 56 Slots (y=926..1940)
    # =========================================================================
    svg.rect(1445, 926, 590, 1014, fill="#FAF9FF", stroke=C_INDIGO_DARK, stroke_width=2.3, rx=14, dash="10,6", layer="panels")
    svg.text(1465, 948, "Stage 2 · Shared Loop Region (28L × 2 Cycles)", size=15.5, weight="800", fill=C_INDIGO_DARK, anchor="start")
    svg.text(2015, 948, "L26–L53 → 56 有效槽 (S26–S81)", size=11.8, weight="700", fill=C_INDIGO_DARK, anchor="end")

    # Top Commit Bar (Boundary S82): Cycle 1 Blend -> Coda (aligned to cx_lp=1715 so right corridor is open)
    cx_lp = 1715
    svg.box(
        cx_lp,
        984,
        494,
        42,
        "Boundary S82 (Cycle 1 Commit): x₂ = x₁ + β₁ ⊙ (z₁ − x₁)",
        sublabel="glm_loop_region_entry 单核融合 residual fold + 阻尼混合 → 送入 Coda L54",
        fill="#FFE4E6",
        text_color=C_RED_DARK,
        stroke=C_RED,
        stroke_width=1.6,
        size=11.2,
        sub_size=9.1,
        rx=8,
    )
    svg.arrow([(cx_lp, 1034), (cx_lp, 1007)], color_key="red", width=1.9)
    svg.text(cx_lp + 10, 1020, "z₁ [T,6144] BF16", size=8.8, mono=True, weight="700", fill=C_RED_DARK, anchor="start")

    # Upper Loop Sub-Block: Cycle 1 (S54-S81, weight-aliased onto L26-L53, y=1034..1394)
    svg.rect(1468, 1034, 494, 360, fill="#FFFFFF", stroke=C_VIOLET_DARK, stroke_width=1.8, rx=11, dash="7,4")
    svg.text(1484, 1053, "Cycle 1 · S54–S81 (28L 权重共享别名 · 0 Indexers · 双库注意力)", size=11.8, weight="700", fill=C_VIOLET_DARK, anchor="start")

    svg.box(cx_lp, 1102, 392, 50, "GlmLoopMoE (Aliased 256E Top-8 + 1S)", sublabel="100% 共享 Cycle 0 专家/路由/缩放指针 · Residual → z₁", fill="#FFFFFF", text_color=C_BLUE_DARK, stroke=C_BLUE_DARK, stroke_width=1.8, dash="6,4", size=12.2, sub_size=9.5)
    svg.arrow([(cx_lp, 1157), (cx_lp, 1129)], color_key="blk")
    svg.text(cx_lp + 10, 1143, "mlp_in [T,6144] MXFP8", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx_lp, 1172, 316, 28, "post_attention_layernorm (Aliased)", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=11.2)
    svg.arrow([(cx_lp, 1216), (cx_lp, 1188)], color_key="blk")
    svg.text(cx_lp + 10, 1202, "attn_out (+res) [T,6144] BF16", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(
        cx_lp,
        1262,
        436,
        88,
        "Dual-Bank Sparse MLA (Cycle 1 · 零索引)",
        sublabel="跳过 Indexer · 复用配对 Cycle 0 的 cycle0_topk[0..27]\n写 Bank B 滑窗 KV (loop_swa_window=128 · 1.97 MiB)\n单 Softmax 联合读 Bank A (Top-2048) ∪ Bank B (SWA-128)",
        fill=C_ORANGE_LIGHT,
        text_color=C_ORANGE_DARK,
        stroke=C_RED_DARK,
        stroke_width=2.0,
        dash="6,4",
        size=12.6,
        sub_size=9.4,
    )
    svg.arrow([(cx_lp, 1340), (cx_lp, 1308)], color_key="blk")
    svg.text(cx_lp + 10, 1324, "h_norm [T,6144] MXFP8", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx_lp, 1356, 316, 28, "input_layernorm (Aliased · RMSNorm 6144)", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=11.2)

    # Middle Boundary Bar (Boundary S54): Commit Cycle 0 & Compute Gate beta_1
    svg.arrow([(cx_lp, 1436), (cx_lp, 1372)], color_key="indigo", width=1.9)
    svg.text(cx_lp + 10, 1415, "x₁ [T,6144] · β₁ [T,1] BF16", size=8.8, mono=True, weight="700", fill=C_INDIGO_DARK, anchor="start")
    svg.box(
        cx_lp,
        1462,
        494,
        52,
        "Boundary S54: x₁ = x₀ + β₀⊙(z₀−x₀) & β₁ = σ(gate₁(rms(x₁)))",
        sublabel="提交 Cycle 0 阻尼输出 x₁，计算 Cycle 1 阻尼系数 β₁ (loop_region_gate_1_1) 并存 x₁",
        fill="#FEF3C7",
        text_color="#92400E",
        stroke=C_ORANGE_DARK,
        stroke_width=1.7,
        size=11.0,
        sub_size=9.0,
        rx=8,
    )
    svg.arrow([(cx_lp, 1518), (cx_lp, 1490)], color_key="indigo", width=1.9)
    svg.text(cx_lp + 10, 1503, "z₀ [T,6144] BF16", size=8.8, mono=True, weight="700", fill=C_INDIGO_DARK, anchor="start")

    # Lower Loop Sub-Block: Cycle 0 (S26-S53, physical L26-L53, y=1518..1844)
    svg.rect(1468, 1518, 494, 326, fill="#FFFFFF", stroke=C_INDIGO_DARK, stroke_width=1.8, rx=11, dash="7,4")
    svg.text(1484, 1536, "Cycle 0 · S26–S53 (28L 物理 L26–L53 · 7 Full + 21 Shared Idx)", size=11.8, weight="700", fill=C_INDIGO_DARK, anchor="start")

    svg.box(cx_lp, 1578, 392, 48, "GlmLoopMoE (256E Top-8 + 1 Shared · MXFP8)", sublabel="物理权重主副本 · 9.70B/L · Residual → z₀", fill="#FFFFFF", text_color=C_BLUE_DARK, stroke=C_BLUE_DARK, stroke_width=1.8, dash="6,4", size=12.2, sub_size=9.5)
    svg.arrow([(cx_lp, 1628), (cx_lp, 1604)], color_key="blk")
    svg.text(cx_lp + 10, 1616, "mlp_in [T,6144] MXFP8", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx_lp, 1642, 316, 26, "post_attention_layernorm (RMSNorm 6144)", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=11.2)
    svg.arrow([(cx_lp, 1681), (cx_lp, 1657)], color_key="blk")
    svg.text(cx_lp + 10, 1669, "attn_out (+res) [T,6144] BF16", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(
        cx_lp,
        1724,
        436,
        82,
        "Single-Bank Sparse MLA (Cycle 0 · Bank A)",
        sublabel="7 Full 锚点 (L26,30,34,38,42,46,50) + 21 Shared 层\n写 1M 级全长 Bank A KV，并快照 28 份 cycle0_topk[0..27]",
        fill=C_TEAL_LIGHT,
        text_color=C_TEAL_DARK,
        stroke=C_TEAL_DARK,
        stroke_width=1.9,
        dash="6,4",
        size=12.4,
        sub_size=9.4,
    )
    svg.arrow([(cx_lp, 1795), (cx_lp, 1767)], color_key="blk")
    svg.text(cx_lp + 10, 1781, "h_norm [T,6144] MXFP8", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx_lp, 1810, 316, 28, "input_layernorm (RMSNorm 6144)", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=11.2)

    # Bottom Entry Bar (Boundary S26): Save x_0 & Compute Gate beta_0
    svg.arrow([(cx_lp, 1880), (cx_lp, 1826)], color_key="indigo", width=1.9)
    svg.text(cx_lp + 10, 1862, "x₀ [T,6144] · β₀ [T,1] BF16", size=8.8, mono=True, weight="700", fill=C_INDIGO_DARK, anchor="start")
    svg.box(
        cx_lp,
        1904,
        494,
        48,
        "Boundary S26 (Loop Entry): Save x₀ · β₀ = σ(gate₀(rms(x₀)))",
        sublabel="进入循环区: 保存 cycle_input = x₀ · loop_region_gate_1_0 (Linear 6144→1)",
        fill="#EEF2FF",
        text_color=C_INDIGO_DARK,
        stroke=C_INDIGO_DARK,
        stroke_width=1.6,
        size=11.3,
        sub_size=9.1,
        rx=8,
    )

    # Weight-sharing vertical side rail inside Stage 2 open right corridor (split cleanly around badge)
    svg.arrow([(1964, 1680), (1998, 1680), (1998, 1492)], color_key="violet", width=2.2, dash="5,3", head_start=True, head_end=False)
    svg.arrow([(1998, 1432), (1998, 1224), (1964, 1224)], color_key="violet", width=2.2, dash="5,3", head_end=True)
    svg.box(1998, 1462, 48, 56, "共享\n物理\n权重", fill="#EDE9FE", text_color=C_VIOLET_DARK, stroke=C_VIOLET_DARK, stroke_width=1.3, rx=7, size=9.6)

    svg.arrow([(cx, 1968), (cx, 1930)], color_key="indigo", width=2.2)
    svg.text(cx + 10, 1954, "x₀ [T,6144] BF16 · prev_topk [T,≤2048]", size=8.6, mono=True, weight="700", fill=C_INDIGO_DARK, anchor="start")

    # =========================================================================
    # Stage 1: Prelude Region · 26x (L0-L25 -> Slots S0-S25, y=1968..2620)
    # =========================================================================
    svg.rect(1445, 1968, 590, 652, fill="#FAFCFF", stroke=C_BLUE_DARK, stroke_width=2.0, rx=14, dash="10,6", layer="panels")
    svg.text(1465, 1988, "Stage 1 · Prelude Region (26× · L0–L25)", size=15.0, weight="800", fill=C_BLUE_DARK, anchor="start")
    svg.text(2015, 1988, "Slots S0–S25 · 3 Dense + 23 MoE", size=11.8, weight="700", fill=C_BLUE_DARK, anchor="end")

    # Upper Prelude sub-box: 23x MoE (L3-L25, y=2008..2288)
    svg.rect(1472, 2008, 536, 280, fill="#FFFFFF", stroke=C_BLUE, stroke_width=1.7, rx=11, dash="7,4")
    svg.text(1488, 2026, "MoE Prelude · 23× (L3–L25: L3–5 复用 L2 + 5×(1F+3S))", size=12.0, weight="700", fill=C_BLUE_DARK, anchor="start")

    svg.box(cx, 2070, 384, 48, "GlmLoopMoE (256E Top-8 + 1 Shared · MXFP8)", sublabel="6144→2048→6144 · 9.70B/L · Residual (+)", fill="#FFFFFF", text_color=C_BLUE_DARK, stroke=C_BLUE_DARK, stroke_width=1.8, dash="6,4", size=12.2, sub_size=9.6)
    svg.arrow([(cx, 2120), (cx, 2096)], color_key="blk")
    svg.text(cx + 10, 2108, "mlp_in [T,6144] MXFP8", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx, 2134, 304, 26, "post_attention_layernorm (RMSNorm 6144)", fill=C_BLUE, stroke=C_BLUE_DARK, size=11.0)
    svg.arrow([(cx, 2173), (cx, 2149)], color_key="blk")
    svg.text(cx + 10, 2161, "attn_out (+res) [T,6144] BF16", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx, 2202, 412, 54, "Single-Bank Sparse MLA (Bank A · Top-2048)", sublabel="5 Full 锚点 (L6,10,14,18,22) + 18 Shared · 64H · qk=v=256", fill=C_ORANGE_LIGHT, text_color=C_ORANGE_DARK, stroke=C_ORANGE_DARK, stroke_width=1.8, dash="6,4", size=12.2, sub_size=9.4)
    svg.arrow([(cx, 2255), (cx, 2231)], color_key="blk")
    svg.text(cx + 10, 2243, "h_norm [T,6144] MXFP8", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx, 2269, 286, 24, "input_layernorm (RMSNorm 6144)", fill=C_BLUE, stroke=C_BLUE_DARK, size=10.8)

    svg.arrow([(cx, 2320), (cx, 2283)], color_key="blk", width=1.9)
    svg.text(cx + 10, 2304, "h [T,6144] BF16 · topk_L2 [T,≤2048]", size=8.6, mono=True, fill=C_INK, anchor="start")

    # Lower Prelude sub-box: 3x Dense Starter (L0-L2, y=2320..2604)
    svg.rect(1472, 2320, 536, 284, fill="#F8FAFC", stroke=C_SLATE, stroke_width=1.8, rx=11, dash="7,4")
    svg.text(1488, 2338, "Dense Starter · 3× (L0–L2 · first_k_dense_replace = 3)", size=12.0, weight="700", fill=C_SLATE, anchor="start")

    svg.box(cx, 2382, 404, 48, "Dense GlmLoopMLP (SwiGLU · MXFP8 · 226.5M/L)", sublabel="6144 → 12,288 → 6144 (3L 共 0.679B) · Residual (+)", fill=C_GREEN_LIGHT, text_color=C_GREEN_DARK, stroke=C_GREEN_DARK, stroke_width=1.8, size=12.2, sub_size=9.6)
    svg.arrow([(cx, 2432), (cx, 2408)], color_key="blk")
    svg.text(cx + 10, 2420, "mlp_in [T,6144] MXFP8", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx, 2446, 304, 26, "post_attention_layernorm (RMSNorm 6144)", fill=C_BLUE, stroke=C_BLUE_DARK, size=11.0)
    svg.arrow([(cx, 2485), (cx, 2461)], color_key="blk")
    svg.text(cx + 10, 2473, "attn_out (+res) [T,6144] BF16", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx, 2514, 412, 54, "Single-Bank Sparse MLA (3× Full DSA Indexer)", sublabel="L0, L1, L2 均运行完整 Indexer (L2 结果供 L3–L5 共享)", fill=C_TEAL_LIGHT, text_color=C_TEAL_DARK, stroke=C_TEAL_DARK, stroke_width=1.8, dash="6,4", size=12.2, sub_size=9.4)
    svg.arrow([(cx, 2567), (cx, 2543)], color_key="blk")
    svg.text(cx + 10, 2555, "h_norm [T,6144] MXFP8", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx, 2581, 286, 24, "input_layernorm (RMSNorm 6144)", fill=C_BLUE, stroke=C_BLUE_DARK, size=10.8)

    # =========================================================================
    # Bottom Inputs (y=2642..2916)
    # =========================================================================
    svg.arrow([(cx, 2682), (cx, 2595)], color_key="blk", width=2.0)
    svg.text(cx + 10, 2648, "inputs_embeds [T,6144] BF16", size=9.2, mono=True, weight="700", fill=C_INK, anchor="start")

    svg.box(
        cx,
        2714,
        384,
        60,
        "embed_tokens [154880, 6144] BF16",
        sublabel="0.952B · masked_scatter 替换 <|image|>(154854)\n+ compute_3d_position_ids → [3, B, T] (T, H, W) MRoPE",
        fill=C_BLUE,
        stroke=C_BLUE_DARK,
        size=12.6,
        sub_size=9.5,
    )
    svg.arrow([(cx, 2782), (cx, 2746)], color_key="blk")
    svg.text(cx + 10, 2764, "input_ids [B,T] I64 · pos_ids [3,B,T] I64", size=8.8, mono=True, fill=C_INK, anchor="start")

    svg.box(cx, 2808, 344, 48, "Tokenizer + Glm5NextProcessor", sublabel="vocab = 154,880 · 默认开启思维链 (reasoning_effort=max)", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.6, sub_size=9.8)
    svg.arrow([(cx, 2878), (cx, 2834)], color_key="blk")
    svg.text(cx + 10, 2856, "raw text + images/video", size=8.8, mono=True, fill=C_MUTED, anchor="start")
    svg.text(cx, 2898, "Text + Image / Video Input (max_position_embeddings = 1,048,576)", size=13.8, weight="700", fill=C_INK)

    # Vision (L5) -> Embedding connector in center-left gutter (x=1358)
    svg.arrow([(1277, 2488), (1358, 2488), (1358, 2714), (1546, 2714)], color_key="sky", width=2.2)
    svg.text(1452, 2698, "vis_emb [N_vis,6144] BF16", size=9.8, mono=True, weight="700", fill=C_SKY_DARK)

    # =========================================================================
    # Dashed Zoom-out Connectors (Center Spine -> Left & Right Panels)
    # =========================================================================
    # Spine MoE -> Left L2 GlmLoopMoE
    svg.zoom_line(1519, 1082, 1310, 876, color=C_BLUE_DARK)
    svg.zoom_line(1519, 1126, 1310, 1326, color=C_BLUE_DARK)

    # Spine Loop Boundaries -> Left L3 LoopLM Damp Gate
    svg.zoom_line(1477, 1462, 1310, 1356, color=C_INDIGO_DARK)
    svg.zoom_line(1477, 1904, 1310, 1846, color=C_INDIGO_DARK)

    # Spine Dual-Bank MLA (Cycle 1) -> Right R1 Dual-Bank Sparse MLA
    svg.zoom_line(1933, 1222, 2170, 306, color=C_ORANGE_DARK, opacity=0.60)
    svg.zoom_line(1933, 1304, 2170, 1180, color=C_ORANGE_DARK, opacity=0.60)

    # Spine Cycle 0 Sparse MLA -> Right R2 DSA IndexShare
    svg.zoom_line(1933, 1688, 2170, 1206, color=C_VIOLET_DARK, opacity=0.62)
    svg.zoom_line(1933, 1762, 2170, 1966, color=C_VIOLET_DARK, opacity=0.62)


# =============================================================================
# Section 3: Right Column (R1 Dual-Bank MLA, R2 DSA IndexShare, R3 Cache & Ledger)
# =============================================================================


def draw_right_column(svg: SVGBuilder) -> None:
    # =========================================================================
    # R1: Dual-Bank Sparse Multi-Head Latent Attention  (x=2170..3550, y=306..1180)
    # =========================================================================
    svg.panel(
        2170,
        306,
        1380,
        874,
        "Dual-Bank Sparse Multi-Head Latent Attention (GlmLoopAttention · 64H)",
        color=C_ORANGE_DARK,
        subtitle="q_lora=2048 · kv_lora=512 · qk=192+64=256 · v=256 · Bank A (Full) ∪ Bank B (SWA-128)",
    )

    # Top-left MLA Spec Box (x=2194..2580, y=354..518)
    svg.rect(2194, 354, 386, 164, fill=C_ORANGE_LIGHT, stroke=C_ORANGE, stroke_width=1.3, rx=9)
    svg.text_lines(
        2206,
        363,
        [
            "num_heads = 64    | q_lora_rank = 2048",
            "kv_lora_rank = 512| qk_rope_dim = 64",
            "qk_nope = 192     | qk_head_dim = 256",
            "v_head_dim = 256  | scale = 1/√256 = 0.0625",
            "MRoPE [8,12,12] 交错旋转 · θ = 8,000,000",
            "Decode 矩阵吸收: w_kc[64,192,512], w_vc[64,256,512]",
            "单层主 MLA: 165.02M (MXFP8) × 78 = 12.87B",
        ],
        size=10.4,
        line_h=20.6,
        mono=True,
        fill=C_INK,
    )

    # Top-right Absorption vs Eager Note (x=3190..3528, y=354..518)
    svg.rect(3190, 354, 338, 164, fill=C_PERI_LIGHT, stroke=C_PERI_DARK, stroke_width=1.3, rx=9)
    svg.text_lines(
        3202,
        364,
        [
            "推理期矩阵吸收 (vLLM / SGLang):",
            "• 缓存压缩率 50× (576 vs 32,768 展开)",
            "• Q_nope[64,192] × w_kc → [64,512]",
            "  拼 Q_rot[64,64] → Q_abs [T,64,576]",
            "• 直接对 576 维潜缓存做 Top-K 点积",
            "• 潜输出 O[T,64,512] × w_vc → [64,256]",
            "• 注意: 缩放仍为 1/√256 (非 1/√576)",
        ],
        size=10.3,
        line_h=20.6,
        fill=C_INK,
    )

    # Top Output Path (ox_mla = 2884)
    ox_mla = 2884
    svg.arrow([(ox_mla, 370), (ox_mla, 344)], color_key="blk")
    svg.text(ox_mla + 10, 355, "attn_out [T,6144] BF16", size=10.4, mono=True, weight="700", fill=C_INK, anchor="start")

    svg.trap(
        ox_mla,
        396,
        290,
        232,
        46,
        "Linear (o_proj · MXFP8)",
        sublabel="64 × 256 = 16,384 → 6,144",
        fill=C_ORANGE,
        stroke=C_ORANGE_DARK,
        size=12.8,
        sub_size=10.2,
    )
    svg.arrow([(ox_mla, 446), (ox_mla, 421)], color_key="blk")
    svg.text(ox_mla + 10, 433, "o_cat [T,16384] BF16/MXFP8", size=9.6, mono=True, fill=C_INK, anchor="start")

    svg.box(
        ox_mla,
        476,
        412,
        52,
        "Decode: × w_vc [64, 512→256]  |  Prefill: Direct V [64, 256]",
        sublabel="reshape [T, 64, 256] → [T, 16,384] (每头 V 宽 256 维)",
        fill=C_PERI,
        stroke=C_PERI_DARK,
        size=11.4,
        sub_size=9.8,
    )
    svg.arrow([(ox_mla, 540), (ox_mla, 504)], color_key="blk", width=2.0)
    svg.text(ox_mla + 10, 522, "O_lat [T,64,512] (Dec) / O [T,64,256] (Pre) BF16", size=9.0, mono=True, weight="700", fill=C_PERI_DARK, anchor="start")

    # Wide Sparse MLA Core (x=2194..3528, cy=582, h=82)
    svg.box(
        2861,
        582,
        1334,
        82,
        "Sparse MLA Unified Softmax Core  ·  Softmax( Q · Kᵀ / √256 ) · V   (scale = 0.0625)",
        sublabel="Prelude / Cycle-0 / Coda (78 槽): Single-Bank Sparse Attention over Bank A [topk_indices ≤ 2048]\nCycle 1 (28 槽): Dual-Bank Single Softmax over concat( Bank A [cycle0_topk ≤ 2048], Bank B [SWA ≤ 128] )  (SM10x: glm_loop_fp8_dual_bank_decode_h64)",
        fill=C_ORANGE,
        stroke=C_ORANGE_DARK,
        stroke_width=2.0,
        size=13.4,
        sub_size=10.2,
    )

    # Bottom Input Bus (y=1148, h_in [T, 6144])
    b_kv, b_q = 2566, 3238
    svg.arrow([(2902, 1170), (2902, 1148)], color_key="blk", head_end=False)
    svg.text(2912, 1160, "h_in [T,6144] BF16/MXFP8", size=10.6, mono=True, weight="700", fill=C_INK, anchor="start")
    svg.arrow([(b_kv, 1148), (b_q, 1148)], color_key="blk", head_end=False)
    svg.arrow([(b_kv, 1148), (b_kv, 1122)], color_key="blk")
    svg.arrow([(b_q, 1148), (b_q, 1122)], color_key="blk")

    # ---- Left Branch: KV Latent Compression -> Dual Banks (Bank A + Bank B) ----
    svg.trap(
        b_kv,
        1098,
        344,
        280,
        44,
        "kv_a_proj_with_mqa (MXFP8)",
        sublabel="6144 → 512 (c_KV) + 64 (k_rot) = 576",
        fill=C_ORANGE,
        stroke=C_ORANGE_DARK,
        size=12.4,
        sub_size=9.8,
    )
    svg.arrow([(b_kv, 1076), (b_kv, 1060)], color_key="blk", head_end=False)
    svg.arrow([(b_kv, 1060), (2414, 1060), (2414, 1038)], color_key="blk")
    svg.arrow([(b_kv, 1060), (2766, 1060), (2766, 1038)], color_key="blk")
    svg.text(2406, 1052, "kv_raw [T,512] BF16", size=8.8, mono=True, fill=C_INK, anchor="end")
    svg.text(2774, 1052, "k_rot_raw [T,1,64] BF16", size=8.8, mono=True, fill=C_INK, anchor="start")

    svg.box(2414, 1016, 250, 40, "kv_a_layernorm (512)", sublabel="RMSNorm BF16 · eps=1e-5", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=11.6, sub_size=9.4)
    svg.box(2766, 1016, 272, 40, "k_rot [T,1,64] + 3D-MRoPE", sublabel="交错旋转 [8,12,12] · θ=8M", fill="#FEF3C7", text_color="#92400E", stroke=C_ORANGE_DARK, size=11.4, sub_size=9.4)

    # Merge c_KV + k_rot into 576-dim latent row bus at y=978, then route to Bank A and Bank B
    svg.arrow([(2414, 996), (2414, 978), (2766, 978), (2766, 996)], color_key="red", head_end=False)
    svg.arrow([(2414, 978), (2414, 960)], color_key="red")
    svg.arrow([(2766, 978), (2766, 960)], color_key="red")
    svg.text(2590, 969, "[c_KV(512) | k_rot(64)] = [T,576] BF16/FP8", size=8.8, mono=True, weight="700", fill=C_RED_DARK)

    # Red Bank A (Full-Context 78L) & Bank B (Cycle-1 SWA-128 28L) — clear of left x=2184 violet rail!
    svg.box(
        2414,
        926,
        366,
        66,
        "Bank A: Full Paged MLA KV [S_kv, 576]",
        sublabel="78L (26 Pre + 28 Cyc0 + 24 Coda) · 1M 上下文\n576 B Raw FP8 (SM10x) / 656 B FlashMLA / 1152 B BF16",
        fill=C_RED,
        stroke=C_RED_DARK,
        size=11.4,
        sub_size=9.1,
    )
    svg.kv_slots(2414, 872, bar_w=11, bar_h=20, left_n=3, right_n=3)
    svg.arrow([(2414, 893), (2414, 884)], color_key="red", head_end=False)

    svg.box(
        2766,
        926,
        304,
        66,
        "Bank B: Cycle-1 SWA-128 [128, 576]",
        sublabel="28L 循环二轮专用环形窗 (loop_swa_window=128)\nO(1) 仅 1.97 MiB/req (Raw FP8) · 省 26.4% 长 KV",
        fill="#DC2626",
        stroke="#7F1D1D",
        size=11.4,
        sub_size=9.2,
    )
    svg.kv_slots(2766, 872, bar_w=11, bar_h=20, left_n=2, right_n=2)
    svg.arrow([(2766, 893), (2766, 884)], color_key="red", head_end=False)

    # Up from Bank A & Bank B to kv_b_proj / Dual-Bank Fetch -> Core
    svg.arrow([(2414, 860), (2414, 816)], color_key="red")
    svg.text(2424, 838, "c_KV [S_kv,512]", size=8.6, mono=True, fill=C_RED_DARK, anchor="start")
    svg.arrow([(2766, 860), (2766, 816)], color_key="red")
    svg.text(2776, 838, "kv_swa [≤128,576]", size=8.6, mono=True, fill=C_RED_DARK, anchor="start")

    svg.trap(
        2414,
        782,
        336,
        366,
        62,
        "kv_b_proj (512 → 64×(192+256) = 28,672)",
        sublabel="Prefill 展开 K_nope[192]+V[256] (MXFP8)\nDecode 矩阵吸收 w_kc / w_vc 直读 576 维潜缓存",
        fill=C_PERI,
        stroke=C_PERI_DARK,
        size=11.0,
        sub_size=9.2,
    )
    svg.box(
        2766,
        782,
        304,
        62,
        "Cycle 1 双库联合拉取 (Dual-Bank)",
        sublabel="Bank A[cycle0_topk ≤2048] ∥ Bank B[SWA ≤128]\n近窗重叠 token 在单 Softmax 内保留两轮表征",
        fill="#FEE2E2",
        text_color="#991B1B",
        stroke=C_RED_DARK,
        stroke_width=1.5,
        size=11.2,
        sub_size=9.2,
    )

    svg.arrow([(2414, 751), (2414, 625)], color_key="peri", width=2.0)
    svg.text(2424, 688, "Bank A KV\n[≤2048,576] FP8\n(Pre: K[192],V[256])", size=8.8, mono=True, weight="700", fill=C_PERI_DARK, anchor="start")
    svg.arrow([(2766, 751), (2766, 625)], color_key="red", width=2.0)
    svg.text(2776, 688, "Bank A∪B\n[≤2176,576] FP8\n(2048 + 128)", size=8.8, mono=True, weight="700", fill=C_RED_DARK, anchor="start")

    # ---- Right Branch: Query LoRA (q_lora = 2048) + Tap to R2 Indexer ----
    svg.trap(
        b_q,
        1098,
        262,
        214,
        44,
        "q_a_proj (MXFP8)",
        sublabel="6144 → 2048 (Wide Q-LoRA)",
        fill=C_ORANGE,
        stroke=C_ORANGE_DARK,
        size=12.4,
        sub_size=9.8,
    )
    svg.arrow([(b_q, 1076), (b_q, 1038)], color_key="blk")
    svg.text(b_q + 10, 1057, "q_a [T,2048] BF16", size=9.0, mono=True, fill=C_INK, anchor="start")
    svg.box(b_q, 1016, 250, 40, "q_a_layernorm (2048)", sublabel="RMSNorm BF16 → q_resid", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=11.6, sub_size=9.5)

    # Tap q_resid right & down cleanly to R2 boundary
    svg.arrow([(b_q + 125, 1016), (3474, 1016), (3474, 1174)], color_key="violet", width=2.0, dash="6,3")
    svg.text(3536, 998, "q_resid [T,2048] BF16 → R2", size=8.8, mono=True, weight="700", fill=C_VIOLET_DARK, anchor="end")

    svg.arrow([(b_q, 996), (b_q, 956)], color_key="blk")
    svg.text(b_q + 10, 976, "q_resid [T,2048] BF16", size=9.0, mono=True, fill=C_INK, anchor="start")
    svg.trap(
        b_q,
        926,
        214,
        276,
        54,
        "q_b_proj (MXFP8)",
        sublabel="2048 → 64 × 256 = 16,384",
        fill=C_ORANGE,
        stroke=C_ORANGE_DARK,
        size=12.4,
        sub_size=9.8,
    )
    svg.arrow([(b_q, 899), (b_q, 816)], color_key="blk")
    svg.text(b_q + 10, 858, "q_b [T,64,256] BF16", size=9.4, mono=True, fill=C_INK, anchor="start")

    svg.box(
        b_q,
        782,
        304,
        62,
        "Split + 3D-MRoPE + Decode 吸收 w_kc",
        sublabel="q_nope [64,192] (Decode→512) | q_rot [64,64]\n交错 MRoPE [8,12,12] → Q [T,64,256 / 576]",
        fill="#FEF3C7",
        text_color="#92400E",
        stroke=C_ORANGE_DARK,
        stroke_width=1.6,
        size=11.2,
        sub_size=9.2,
    )
    svg.arrow([(b_q, 751), (b_q, 625)], color_key="orange", width=2.0)
    svg.text(b_q + 10, 688, "Q [T,64,576] FP8/BF16\n(Prefill: [T,64,256])", size=9.0, mono=True, weight="700", fill=C_ORANGE_DARK, anchor="start")

    # Top-K index input arrow coming up from R2 along clean left corridor x=2184 -> R1 Core left edge!
    svg.arrow([(2184, 1206), (2184, 598), (2194, 598)], color_key="violet", width=2.2)
    svg.badge(2258, 690, "topk_idx\n[T,≤2048]", fill="#FFFFFF", text_color=C_VIOLET_DARK, stroke=C_VIOLET_DARK, w=82, h=32, size=8.8, rx=6)

    # =========================================================================
    # R2: Cross-Layer & Cross-Cycle DSA IndexShare  (x=2170..3550, y=1206..1966)
    # =========================================================================
    svg.panel(
        2170,
        1206,
        1380,
        760,
        "Cross-Layer & Cross-Cycle DSA IndexShare (GlmLoopIndexer · 21 目标 + 1 MTP)",
        color=C_VIOLET_DARK,
        subtitle="index_n_heads=32 · dim=128 · Hadamard · Top-2048 · 106 槽仅跑 21 次索引 (-80.2%)",
    )

    # ---- Left Zone of R2: Full GlmLoopIndexer Mathematical Pipeline (x=2194..3044, y=1254..1946) ----
    svg.rect(2194, 1254, 850, 692, fill="#FAF5FF", stroke=C_VIOLET, stroke_width=1.5, rx=10, dash="6,4")
    svg.text(2210, 1274, "GlmLoopIndexer 锚点层计算流 (9.37M/层 · 每 4 层 1 锚点 · 无块池化 index_group_size=1)", size=12.2, weight="700", fill=C_VIOLET_DARK, anchor="start")

    cx_q, cx_k, cx_w = 2348, 2678, 2936

    # Bottom inputs (y=1924)
    svg.arrow([(cx_q, 1938), (cx_q, 1904)], color_key="violet")
    svg.text(cx_q + 10, 1924, "q_resid [T,2048] BF16", size=9.0, mono=True, weight="700", fill=C_VIOLET_DARK, anchor="start")
    svg.arrow([(cx_k, 1938), (cx_k, 1904)], color_key="blk")
    svg.arrow([(cx_k, 1924), (cx_w, 1924), (cx_w, 1904)], color_key="blk")
    svg.text(2810, 1936, "h_in [T,6144] BF16", size=9.4, mono=True, weight="700", fill=C_INK)

    # Row 1 (cy=1880): Projections
    svg.trap(cx_q, 1880, 214, 248, 44, "wq_b (MXFP8)", sublabel="2048 → 32×128 = 4096", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=11.6, sub_size=9.4)
    svg.trap(cx_k, 1880, 248, 196, 44, "wk (MXFP8)", sublabel="6144 → 128 (MQA Key)", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=11.6, sub_size=9.4)
    svg.trap(cx_w, 1880, 174, 138, 44, "weights_proj", sublabel="6144→32 BF16(F32)", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=11.0, sub_size=9.0)

    # Row 2: Norm / MRoPE / Scale
    svg.arrow([(cx_q, 1858), (cx_q, 1824)], color_key="violet")
    svg.text(cx_q + 10, 1841, "q_raw [T,32,128] BF16", size=8.8, mono=True, fill=C_INK, anchor="start")
    svg.box(cx_q, 1798, 250, 48, "Split [q_rot(64) | q_pass(64)]", sublabel="前 64 维交错 MRoPE [8,12,12]", fill="#EDE9FE", text_color=C_VIOLET_DARK, stroke=C_VIOLET_DARK, size=11.0, sub_size=9.2)

    svg.arrow([(cx_k, 1858), (cx_k, 1830)], color_key="violet")
    svg.text(cx_k + 10, 1844, "k_raw [T,128] BF16", size=8.8, mono=True, fill=C_INK, anchor="start")
    svg.box(cx_k, 1808, 254, 40, "k_norm: FP32 LayerNorm(128)", sublabel="eps=1e-6 · BF16 w+b 转 FP32 计算", fill="#EDE9FE", text_color=C_VIOLET_DARK, stroke=C_VIOLET_DARK, size=10.8, sub_size=9.0)
    svg.arrow([(cx_k, 1788), (cx_k, 1762)], color_key="violet")
    svg.text(cx_k + 10, 1775, "k_norm [T,128] FP32", size=8.6, mono=True, fill=C_INK, anchor="start")
    svg.box(cx_k, 1736, 254, 44, "MRoPE(64) + Pass(64) → Hadamard", sublabel="FP32 正交 128 维归一化 Hadamard", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=10.8, sub_size=9.0)

    svg.arrow([(cx_w, 1858), (cx_w, 1776)], color_key="indigo")
    svg.text(cx_w + 10, 1818, "w_raw [T,32]\nFP32", size=8.8, mono=True, fill=C_INDIGO_DARK, anchor="start")
    svg.box(cx_w, 1748, 166, 48, "× (1 / √32) FP32", sublabel="head weights w_h\n[T, 32] FP32", fill="#E0E7FF", text_color=C_INDIGO_DARK, stroke=C_INDIGO_DARK, size=11.0, sub_size=9.2)

    # Row 3: Q Hadamard & Compact Index-K Cache
    svg.arrow([(cx_q, 1774), (cx_q, 1724)], color_key="violet")
    svg.text(cx_q + 10, 1749, "q_rot [T,32,128] BF16", size=8.8, mono=True, fill=C_INK, anchor="start")
    svg.box(cx_q, 1696, 250, 48, "FP32 Orthonormal Hadamard", sublabel="128 维蝴蝶变换 × 1/√128 → FP8", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=11.0, sub_size=9.2)

    svg.arrow([(cx_k, 1714), (cx_k, 1676)], color_key="red")
    svg.text(cx_k + 10, 1695, "k_new [T,128] FP8 + s F32", size=8.6, mono=True, fill=C_RED_DARK, anchor="start")
    svg.box(
        cx_k,
        1640,
        294,
        66,
        "Compact DSA Index-K Cache [S_kv, 132B]",
        sublabel="128B FP8 E4M3 + 4B FP32 scale · 仅存 21 锚点层\n57 共享层 + 28 Cycle-1 槽全部省略 (-79% 索引缓存)",
        fill=C_RED,
        stroke=C_RED_DARK,
        size=10.8,
        sub_size=8.8,
    )
    svg.kv_slots(cx_k, 1588, bar_w=10, bar_h=18, left_n=3, right_n=3)
    svg.arrow([(cx_k, 1607), (cx_k, 1598)], color_key="red", head_end=False)

    # Arrows into Scoring Box (cy=1490)
    svg.arrow([(cx_q, 1672), (cx_q, 1534)], color_key="violet", width=2.0)
    svg.text(cx_q + 10, 1598, "q_idx\n[T,32,128]\nFP8", size=8.8, mono=True, weight="700", fill=C_VIOLET_DARK, anchor="start")
    svg.arrow([(cx_k, 1578), (cx_k, 1534)], color_key="red", width=2.0)
    svg.text(cx_k + 10, 1554, "k_idx [S_kv,128] FP8+F32s", size=8.8, mono=True, weight="700", fill=C_RED_DARK, anchor="start")
    svg.arrow([(cx_w, 1724), (cx_w, 1534)], color_key="indigo", width=2.0)
    svg.text(cx_w + 10, 1612, "w_h [T,32]\nFP32", size=8.8, mono=True, weight="700", fill=C_INDIGO_DARK, anchor="start")

    # Top Scoring & TopK Box (cx=2619, cy=1490, w=810, h=84)
    svg.box(
        2619,
        1490,
        810,
        84,
        "FP8 MQA Indexer 打分 & Top-2048 选点 (DeepGEMM / FlashInfer)",
        sublabel="index_scores = ∑_{h=1}^{32} w_h · ReLU( (q_h · kᵀ) / √128 ) + causal_mask\nTopK (k = 2048) → topk_indices [T, ≤2048] INT32   (精确单 Token 粒度，无块近似)",
        fill=C_VIOLET_DARK,
        stroke="#4C1D95",
        size=12.4,
        sub_size=10.0,
    )

    # Dispatch Output Bar (cy=1358) + arrow connecting out to R1 at x=2184
    svg.arrow([(2619, 1448), (2619, 1392)], color_key="violet", width=2.0)
    svg.text(2629, 1420, "scores [T,S_kv] FP32 → topk_indices [T,≤2048] INT32", size=9.2, mono=True, weight="700", fill=C_VIOLET_DARK, anchor="start")
    svg.box(
        2619,
        1358,
        810,
        66,
        "三路输出分发: topk_indices [T, ≤2048] INT32",
        sublabel="① 送入本层 R1 Sparse MLA (沿左轨直达 Core)  ·  ② 沿 prev_topk_indices 下传后续 3 个 Shared 层\n③ Cycle 0 (S26–53) 额外锁存至 cycle0_topk[0..27] 供 Cycle 1 (S54–81) 零开销复用",
        fill="#FFFFFF",
        text_color=C_VIOLET_DARK,
        stroke=C_VIOLET_DARK,
        stroke_width=1.6,
        size=11.6,
        sub_size=9.5,
    )
    svg.arrow([(2214, 1358), (2184, 1358), (2184, 1206)], color_key="violet", width=2.2, head_end=False)

    # ---- Right Zone of R2: 3-Level IndexShare Schedule (x=3066..3528, y=1254..1946) ----
    svg.rect(3066, 1254, 462, 692, fill="#FFFFFF", stroke=C_VIOLET_DARK, stroke_width=1.6, rx=10)
    svg.text(3082, 1276, "三级 IndexShare 复用体系 (106 槽 → 21 次索引)", size=12.6, weight="700", fill=C_VIOLET_DARK, anchor="start")

    share_cards = [
        (
            "① 同区 1:3 跨层共享 (78 物理层 → 21 Full)",
            [
                "• 规则: i < 3 或 i % 4 == 2 为 Full 锚点",
                "• Prelude (26L): 8 Full (L0,1,2,6,10,14,18,22)",
                "  L0–2 Dense 全开；L3–5 共享 L2 Top-2048",
                "• Loop (28L): 7 Full (L26,30,34,38,42,46,50)",
                "  恰为 7×4 完整周期 (L26 整除对齐锚点)",
                "• Coda (24L): 6 Full (L54,58,62,66,70,74)",
                "  恰为 6×4 完整周期，不跨循环区污染链",
            ],
            C_ORANGE_LIGHT,
            C_ORANGE_DARK,
            1302,
            184,
        ),
        (
            "② 跨轮成对复用 (Cycle 0 → Cycle 1: 0 次)",
            [
                "• Cycle 0 (S26–S53) 记录 28 份 Top-2048:",
                "  cycle0_topk[offset] (offset = 0..27)",
                "• Cycle 1 (S54–S81) 全部 28 槽跳过索引:",
                "  即便物理 L26,30,…,50 也强制置为 shared",
                "• 收益: 106 有效目标槽仅执行 21 次 Indexer",
                "  索引算力与 Index-K 显存均直降 5.05×",
            ],
            "#F5F3FF",
            C_VIOLET_DARK,
            1502,
            162,
        ),
        (
            "③ MTP 多步迭代共享 (L78 · 第 22 个 Indexer)",
            [
                "• index_share_for_mtp_iteration = True",
                "• draft_extend 跑一次 L78 Indexer 写种子",
                "• 3/5 步 EAGLE 自回归草稿复用同一 Top-2048",
                "  避免 1M 长文下每步草稿重扫全量索引键",
            ],
            C_ROSE_LIGHT,
            C_ROSE_DARK,
            1680,
            122,
        ),
        (
            "确定性 Greedy 评测提示 (> 2,048 tokens)",
            [
                "• 设 SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC=1",
                "• 同时指定 --dsa-topk-backend flashinfer 与",
                "  --speculative-dsa-topk-backend flashinfer",
            ],
            "#F8FAFC",
            C_SLATE,
            1818,
            106,
        ),
    ]
    for sc_title, sc_lines, sc_bg, sc_col, sc_y, sc_h in share_cards:
        svg.rect(3082, sc_y, 430, sc_h, fill=sc_bg, stroke=sc_col, stroke_width=1.3, rx=9)
        svg.text(3096, sc_y + 18, sc_title, size=11.4, weight="700", fill=sc_col, anchor="start")
        svg.text_lines(3096, sc_y + 36, sc_lines, size=10.3, line_h=20.0, fill=C_INK)

    # =========================================================================
    # R3: SWAKVPool Dual-Bank Cache · Checkpoint Exact Breakdown · 1M Ledger (x=2170..3550, y=1996..2922)
    # =========================================================================
    svg.panel(
        2170,
        1996,
        1380,
        926,
        "SWAKVPool 双库三池缓存 · Checkpoint 精确核算 (780.22 GB · diff=0 B) · 1M 显存账本",
        color=C_PERI_DARK,
        subtitle="118,980 Tensors / 282 Shards · 78L Bank A + 21L Index-K + 28L SWA-128 Bank B",
    )

    # ---- Zone 1 (Left): SWAKVPool 3-Pool + CP KV Sharding + Checkpoint Ecosystem (x=2192..2624, y=2048..2898) ----
    svg.rect(2192, 2048, 432, 850, fill=C_PERI_LIGHT, stroke=C_PERI, stroke_width=1.5, rx=10, dash="6,4")
    svg.text(2208, 2068, "SWAKVPool 三池架构与 CP 逻辑页分片", size=12.8, weight="700", fill=C_PERI_DARK, anchor="start")

    # Visual: 3-Pool Layout
    svg.rect(2210, 2094, 396, 266, fill="#FFFFFF", stroke=C_PERI_DARK, stroke_width=1.3, rx=9)
    svg.text(2224, 2114, "SGLang SWAKVPool 三类显存状态 (page_size = 64)", size=11.6, weight="700", fill=C_INK, anchor="start")

    svg.text(2224, 2140, "① 78L Bank A 全长 MLA KV · 576B Raw / 656B FlashMLA:", size=10.0, weight="700", fill=C_ORANGE_DARK, anchor="start")
    for p_i in range(6):
        px = 2226 + p_i * 61
        svg.box(px + 27, 2168, 54, 26, f"P{p_i}", fill=C_ORANGE if p_i < 4 else "#FED7AA", text_color="#FFFFFF" if p_i < 4 else "#9A3412", stroke=C_ORANGE_DARK, rx=4, size=10.2)

    svg.text(2224, 2202, "② 21L Compact DSA Index-K · 132 B/tok/层 (57 共享省略):", size=10.0, weight="700", fill=C_VIOLET_DARK, anchor="start")
    for p_i in range(4):
        px = 2226 + p_i * 92
        svg.box(px + 42, 2230, 84, 26, f"IdxP{p_i}", fill=C_VIOLET, stroke=C_VIOLET_DARK, rx=4, size=9.8)

    svg.text(2224, 2264, "③ 28L Bank B Cycle-1 滑窗 (loop_swa_window = 128):", size=10.0, weight="700", fill=C_RED_DARK, anchor="start")
    svg.box(2320, 2296, 188, 30, "SWA Ring (128 tok · O(1))", fill=C_RED, stroke=C_RED_DARK, rx=5, size=9.8)
    svg.box(2510, 2296, 164, 30, "--swa-full-ratio 0.1", fill="#FEE2E2", text_color=C_RED_DARK, stroke=C_RED_DARK, rx=5, size=9.6)

    svg.text_lines(
        2224,
        2320,
        [
            "• 较 106L 全长 MLA 省 26.4% 潜 KV + 80.2% 索引键",
            "• 支持 +L78 NextN 草稿池 (+1 MLA + 1 Indexer 层)",
        ],
        size=10.0,
        line_h=17.5,
        fill=C_INK,
    )

    # Logical-Page KV Cache Sharding Card
    svg.rect(2210, 2374, 396, 240, fill="#FFFFFF", stroke=C_BLUE, stroke_width=1.3, rx=9)
    svg.text(2224, 2394, "Prefill CP 逻辑页 KV 分片 (PR #60975)", size=11.8, weight="700", fill=C_BLUE_DARK, anchor="start")
    svg.text_lines(
        2224,
        2416,
        [
            "• 仅对 78L Bank A 启用 1/cp_size 条带化分片:",
            "  CP4 省 75% · CP8 省 87.5% Prefill KV 显存",
            "• 非单调预取计划 glm_loop_full_kv_read_schedule:",
            "  双缓冲按 step % 2 切换防奇偶层数冲突",
            "• Cycle 1 读阶段优化:",
            "  - include_index_k=False (跳过 Index-K AG)",
            "  - include_chunk=True (重聚本轮 Cycle 0 Chunk)",
            "• 28L SWA 子池保持不切分 (各 CP 卡副本一致)",
            "• PD 分离 (NIXL/Mooncake): 仅 CP Rank 0 传 SWA",
        ],
        size=10.1,
        line_h=21.2,
        fill=C_INK,
    )

    # Checkpoint Variants Ecosystem Card
    svg.rect(2210, 2628, 396, 254, fill=C_GREEN_LIGHT, stroke=C_GREEN_DARK, stroke_width=1.3, rx=9)
    svg.text(2224, 2648, "官方与生态量化权重家族 (均内置 L78 MTP)", size=11.8, weight="700", fill=C_GREEN_DARK, anchor="start")
    svg.text_lines(
        2224,
        2670,
        [
            "• zai-org/GLM-5.4 (MXFP8 1×32 UE8M0):",
            "  ~727 GiB (780.22 GB) · B300/GB300/MI355X 默认",
            "• zai-org/GLM-5.4-FP8 (Block-128 FP8):",
            "  ~705 GiB · 8×H200 / 2×2×2 TPU7x / M890",
            "• RadixArk/GLM-5.4-NVFP4 (W4A4 ModelOpt):",
            "  ~434 GiB · 单托盘 4×GB200/GB300 原生 1M 满血",
            "• RadixArk/GLM-5.4-MXFP4-FP8 (~384 GiB):",
            "  -45.5% 体积 · 镇武 M890 单机 1M NIAH 实测通过",
            "• RadixArk/GLM-5.4-INT8 (W8A8 ~705 GiB):",
            "  16× 镇武 810E (96 GiB/卡) DEP16 / CP16 适配",
        ],
        size=10.1,
        line_h=20.6,
        fill=C_INK,
    )

    # ---- Zone 2 (Middle): Exact Checkpoint Weight Breakdown & Active / Cluster Cards (x=2642..3066, y=2048..2898) ----
    svg.rect(2642, 2048, 424, 850, fill="#FFFFFF", stroke=C_BLUE_DARK, stroke_width=1.5, rx=10)
    svg.text(2658, 2068, "Checkpoint 精确参数与字节核算 (diff = 0 B)", size=12.6, weight="700", fill=C_BLUE_DARK, anchor="start")

    svg.rect(2658, 2094, 392, 378, fill="#F8FAFC", stroke="#CBD5E1", stroke_width=1.2, rx=9)
    svg.text_lines(
        2668,
        2105,
        [
            "总计: 753.986B (目标 744.03B) | 780.22 GB (726.6 GiB)",
            "结构: 118,980 Tensors (77 模式) · 282 Shards",
            "──────────────────────────────────────────────",
            "1. 75L 目标路由专家 (75×256 MXFP8+UE8M0):",
            "   724.776B (96.13%) · 747.425 GB (95.80%)",
            "2. 75L 目标共享专家(1E·FP8) + Router Gate:",
            "   2.949B            ·   3.156 GB (Gate=BF16/F32)",
            "3. 78L 主 MLA (165.0M/L) + 21L Indexer (9.4M):",
            "   13.069B           ·  13.481 GB (MXFP8+BF16)",
            "4. 3L Dense SwiGLU MLP (L0–2 · 12,288 · FP8):",
            "   0.679B (226.5M/L) ·   0.701 GB",
            "5. Embed + Untied LMH + Norms + 2 Damp Gates:",
            "   1.904B (全 BF16)  ·   3.808 GB (Emb=0.952B)",
            "6. 24L ViT (404.2M) + Down/Merger (251.7M):",
            "   0.656B (全 BF16)  ·   1.312 GB",
            "7. 1L 内置 NextN MTP (L78 · 含 22nd Idx/256E):",
            "   9.953B            ·  10.339 GB (diff = 0 B)",
        ],
        size=9.5,
        line_h=20.6,
        mono=True,
        fill=C_INK,
    )

    # Physical vs Compute-Equivalent Active Params Card
    svg.rect(2658, 2486, 392, 174, fill=C_GREEN_LIGHT, stroke=C_GREEN_DARK, stroke_width=1.3, rx=9)
    svg.text(2672, 2504, "单 Token 激活参数: 物理唯一 vs 等效 106 槽", size=11.6, weight="700", fill=C_GREEN_DARK, anchor="start")
    svg.text_lines(
        2672,
        2524,
        [
            "• 物理唯一激活 (78L · 5.30% 目标文本稀疏):",
            "  Non-Emb 39.35B | +LMH 40.30B | +Both 41.25B",
            "  (含 0.66B ViT = 41.91B · 官方口径 ~42B)",
            "• 展开等效算力 (106 槽 = 78 + Cycle1 28L):",
            "  Non-Emb 53.52B | +LMH 54.48B | +Both 55.43B",
            "  (+14.18B 动态算力, 0 索引增量 · 官方 ~56B)",
        ],
        size=9.9,
        line_h=21.2,
        mono=True,
        fill=C_INK,
    )

    # Multi-Platform Deployment Card
    svg.rect(2658, 2674, 392, 208, fill=C_ORANGE_LIGHT, stroke=C_ORANGE_DARK, stroke_width=1.3, rx=9)
    svg.text(2672, 2694, "多平台验证部署拓扑 (SGLang / vLLM / TokenSpeed)", size=11.6, weight="700", fill=C_ORANGE_DARK, anchor="start")
    svg.text_lines(
        2672,
        2716,
        [
            "• 8×B300 / 2×4 GB300 (MXFP8 & NVFP4):",
            "  TP8 / DEP8 / TP8+PCP8 (991K TTFT 46.9–49.1s)",
            "  PD 分离: 4P+4D (NIXL MXFP8 / Mooncake NVFP4)",
            "• 单托盘 4×GB300: TP4 / DEP4 / TP4+PCP4 (1M)",
            "• 8×H200 (Block-128 FP8): TP8 / DEP8+DeepEP",
            "• 2×2×2 TPU7x (FP8): DEP16 + Raiden HiCache",
            "• 镇武 M890 (MXFP4-FP8): 单机 1M · 6×8 PD",
        ],
        size=10.3,
        line_h=22.4,
        fill=C_INK,
    )

    # ---- Zone 3 (Right): 1M-Token Persistent Cache Accounting & Dark Summary Card (x=3084..3530, y=2048..2898) ----
    svg.rect(3084, 2048, 446, 850, fill="#FFFFFF", stroke=C_RED_DARK, stroke_width=1.6, rx=10)
    svg.text(3100, 2068, "1M 上下文显存精确核算 (1,048,576 tok)", size=12.8, weight="700", fill=C_RED_DARK, anchor="start")

    # Box 1: 78L Full Bank A + 21L Compact Index-K
    svg.rect(3102, 2094, 410, 202, fill="#FFF5F5", stroke=C_RED, stroke_width=1.3, rx=9)
    svg.text(3116, 2113, "78L Bank A + 21L Compact Index-K (随长度增长)", size=11.4, weight="700", fill=C_RED_DARK, anchor="start")
    svg.text_lines(
        3116,
        2133,
        [
            "• 78L 全长 MLA (26 Pre + 28 Cyc0 + 24 Coda):",
            "  - Blackwell Raw FP8: 78×576B = 43.88 KiB/tok",
            "  - FlashMLA 打包 FP8: 78×656B = 49.97 KiB/tok",
            "  - BF16 潜缓存:       78×1152B = 87.75 KiB/tok",
            "• 21L DSA Index-K: 21×132B = 2.71 KiB/tok",
            "• 合并目标每 Token 占用 (不含 MTP):",
            "  - Raw FP8: 46.58 KiB/tok → 1M = 46.58 GiB",
            "  - FlashMLA: 52.68 KiB/tok → 1M = 52.68 GiB",
        ],
        size=10.0,
        line_h=19.2,
        mono=True,
        fill=C_INK,
    )

    # Box 2: 28L Cycle-1 SWA-128 Bank B & Optional L78 MTP
    svg.rect(3102, 2310, 410, 172, fill=C_TEAL_LIGHT, stroke=C_TEAL_DARK, stroke_width=1.3, rx=9)
    svg.text(3116, 2329, "28L Bank B (O(1) SWA-128) & 可选 L78 MTP", size=11.4, weight="700", fill=C_TEAL_DARK, anchor="start")
    svg.text_lines(
        3116,
        2349,
        [
            "• 28L Cycle-1 滑窗 (128 tok · 与 1M 无关):",
            "  - Raw FP8:      28×128×576B = 1.97 MiB/req",
            "  - FlashMLA FP8: 28×128×656B = 2.24 MiB/req",
            "  - BF16:         28×128×1152B = 3.94 MiB/req",
            "• 启用内置 L78 NextN MTP (+1 MLA + 1 Idx):",
            "  +708 B (Raw) / +788 B (Flash) → +0.70/0.77 GiB",
            "• PCP8 逻辑页分片后每卡 1M Bank A 仅 ~5.82 GiB",
        ],
        size=9.9,
        line_h=18.4,
        mono=True,
        fill=C_INK,
    )

    # Box 3: Context Length Memory Scaling Mini-Table
    svg.rect(3102, 2496, 410, 148, fill="#F8FAFC", stroke="#CBD5E1", stroke_width=1.2, rx=9)
    svg.text(3116, 2514, "单请求目标总缓存 (78L Bank A + 21L Idx + SWA)", size=11.2, weight="700", fill=C_INK, anchor="start")
    col1_x, col2_x, col3_x = 3118, 3338, 3494
    svg.text(col1_x, 2540, "上下文长度", size=10.0, weight="700", fill=C_MUTED, anchor="start")
    svg.text(col2_x, 2540, "Raw FP8 (SM10x)", size=10.0, weight="700", fill=C_RED_DARK, anchor="end")
    svg.text(col3_x, 2540, "FlashMLA FP8", size=10.0, weight="700", fill=C_TEAL_DARK, anchor="end")
    svg.add('<line x1="3116" y1="2552" x2="3498" y2="2552" stroke="#CBD5E1" stroke-width="1.1"/>', layer="shapes")
    mem_rows = [
        ("32K tokens", "1.46 GiB", "1.65 GiB"),
        ("128K tokens", "5.82 GiB", "6.59 GiB"),
        ("512K tokens", "23.29 GiB", "26.34 GiB"),
        ("1024K (1M)", "46.58 GiB", "52.68 GiB"),
    ]
    for r_i, (r_ctx, r_raw, r_fl) in enumerate(mem_rows):
        ry = 2566 + r_i * 19.8
        w_row = "700" if r_i == 3 else "500"
        svg.text(col1_x, ry, r_ctx, size=10.4, mono=True, weight=w_row, fill=C_INK, anchor="start")
        svg.text(col2_x, ry, r_raw, size=10.4, mono=True, weight=w_row, fill=C_INK, anchor="end")
        svg.text(col3_x, ry, r_fl, size=10.4, mono=True, weight=w_row, fill=C_INK, anchor="end")

    # Box 4: Signature Dark Slate Summary Card
    svg.rect(3102, 2660, 410, 222, fill="#1E293B", stroke="#0F172A", stroke_width=1.5, rx=10)
    svg.text(3120, 2682, "GLM-5.4 架构核心设计收益速览", size=12.8, weight="700", fill="#FDE68A", anchor="start")
    svg.text_lines(
        3120,
        2704,
        [
            "1. LoopLM (26 + 2×28 + 24 = 106 有效槽):",
            "   744B 物理体量撬动 106 层推理深度 (等效 56B 算力)",
            "2. 逐 Token 阻尼门控 (GlmLoopDampGate):",
            "   无参 RMSNorm + β·(z−x) 渐进更新，稳住 750B 递归",
            "3. Dual-Bank MLA + 三级 DSA IndexShare:",
            "   Cycle 1 零索引 + SWA-128 双库，1M 缓存 46.6 GiB",
            "4. 原生 MXFP8 + 内置 L78 NextN + 0.66B ViT:",
            "   780.22 GB 直装单机 8×B300 / 4×GB300 高吞吐解码",
        ],
        size=10.4,
        line_h=21.2,
        fill="#F8FAFC",
    )


def draw_footer(svg: SVGBuilder) -> None:
    svg.text(
        W / 2,
        2954,
        "Verified against zai-org/GLM-5.4 config.json & model.safetensors.index.json (118,980 tensors / 282 shards / 780.22 GB), HF Transformers modeling_glm_loop.py (PR #52355) & SGLang LoopLM Runtime (PRs #60922, #60975)",
        size=12.4,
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
    svg_path = out_dir / "glm_5_4_architecture.svg"
    png_path = out_dir / "glm_5_4_architecture.png"
    jpg_path = out_dir / "glm_5_4_architecture.jpg"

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

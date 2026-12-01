#!/usr/bin/env python3
"""Generate publication-grade Inkling-2-Mini inference architecture diagram (SVG + high-res PNG/JPG).

Style modeled after the DeepSeek-V4.1-Flash / CalvinXKY / InfraTech architecture diagrams:
- Clean white background, vibrant semantic color-coded modules, trapezoid projections,
  red KV cache blocks with pink token-slot bars, dashed zoom-out connectors, and exact
  tensor shapes, formulas, and cache accounting verified against:
  - thinkingmachines/Inkling-2-Mini config.json, hf_quant_config.json, model.safetensors.index.json
  - vLLM vllm/models/inkling2/ implementation (Inkling2LoopForConditionalGeneration & Inkling2DSparkModel)
"""

from __future__ import annotations

import html
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

W, H = 3600, 2980

FONT_SANS = '"PingFang SC", "SF Pro Display", "Helvetica Neue", Arial, sans-serif'
FONT_MONO = '"SF Mono", Menlo, Consolas, "PingFang SC", monospace'

# Semantic color palette (matching DeepSeek-V4.1-Flash diagram style)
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
C_PURPLE_DARK = "#6D3598"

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
    "purple": C_PURPLE_DARK,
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
        title_size: float = 20.5,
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
                size=13.0,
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
        size: float = 14.5,
        weight: str = "700",
        sublabel: Optional[str] = None,
        sub_size: float = 11.2,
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
            s_gap = sub_size * 1.32
            block_gap = max(4.0, (size + sub_size) * 0.22)
            total_h = (
                len(label_lines) * l_gap
                + len(sub_lines) * s_gap
                + block_gap
            )
            cur_y = cy - total_h / 2 + l_gap / 2
            for ln in label_lines:
                self.text(
                    cx,
                    cur_y,
                    ln,
                    size=size,
                    weight=weight,
                    fill=text_color,
                    layer="labels",
                )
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
            l_gap = size * 1.32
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
            self.text(
                cx,
                cy,
                label,
                size=size,
                weight=weight,
                fill=text_color,
                layer="labels",
            )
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
        size: float = 14,
        weight: str = "700",
        sublabel: Optional[str] = None,
        sub_size: float = 11.0,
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
            self.text(
                cx,
                cy - h * 0.17,
                label,
                size=size,
                weight=weight,
                fill=text_color,
                layer="labels",
            )
            self.text(
                cx,
                cy + h * 0.21,
                sublabel,
                size=sub_size,
                weight="500",
                fill=text_color,
                layer="labels",
            )
        else:
            self.text(
                cx,
                cy,
                label,
                size=size,
                weight=weight,
                fill=text_color,
                layer="labels",
            )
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
        opacity: float = 0.72,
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
        bar_w: float = 13,
        bar_h: float = 32,
        left_n: int = 2,
        right_n: int = 2,
        fill: str = C_PINK_BAR,
        stroke: str = "#7F1D1D",
        gap: float = 0,
        dots_w: float = 30,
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
            self.text(cur + dots_w / 2, cy, "• • •", size=11.0, weight="700", fill=C_INK)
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
        h: float = 24,
        size: float = 11.5,
        rx: float = 12,
    ) -> None:
        bw = w if w is not None else max(48, len(text) * (size * 0.62) + 18)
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
# Section builders
# =============================================================================

def draw_header_and_layer_map(svg: SVGBuilder) -> None:
    # Title
    svg.text(
        W / 2,
        44,
        "Inkling-2-Mini 推理架构全景图 (26.7B Total · 26.1B 24L Looped Backbone + 0.32B Vision + 0.32B DSpark MTP)",
        size=33,
        weight="800",
        fill="#0F172A",
    )

    # Spec pills bar
    pills = [
        ("Active: ~4.4B Eff. (48 Visits) / ~2.2B Unique", "#DBEAFE", "#1D4ED8"),
        ("24L → 48 Visits (6 Prelude + 12×3 Core + 6 Coda) + 3L MTP", "#FEF3C7", "#B45309"),
        ("Context: 1M (Rel-Bias + Log-Tau) · Vocab: 200,058 / 201,024", "#E0E7FF", "#3730A3"),
        ("Global KV (8 Full Visits): 32 KiB/tok BF16 · 16 KiB/tok FP8", "#FEE2E2", "#B91C1C"),
        ("Quant: NVFP4 (L0–19) + MXFP8 (L20–23) Experts · 19.5 GB", "#DCFCE7", "#166534"),
    ]
    pill_ws = [342, 466, 442, 434, 416]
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
            size=13.0,
            weight="700",
        )
        x += pw + gap

    # 48 Runtime Visits + 3 DSpark MTP Layer Topology Strip (y=118..284, h=166)
    sx, sy, sw, sh = 50, 118, 3500, 166
    svg.rect(sx, sy, sw, sh, fill="#F8FAFC", stroke="#CBD5E1", stroke_width=1.6, rx=12, layer="panels")
    svg.text(
        sx + 18,
        sy + 19,
        "全模型 24 物理层 → 48 次运行时访问 (Visits) + 3 层 DSpark MTP 层级映射图（每 6 层 = 5 Local SWA-1024 + 1 Full Global · 1 个 AttnRes Block）",
        size=13.8,
        weight="700",
        fill=C_INK,
        anchor="start",
    )

    # Build 48 visits: Prelude(6) + Core P0(12) + Core P1(12) + Core P2(12) + Coda(6)
    visits: list[tuple[int, int]] = []
    visits += [(i, 0) for i in range(6)]
    for p in range(3):
        visits += [(i, p) for i in range(6, 18)]
    visits += [(i, 0) for i in range(18, 24)]

    full_layers = {5, 11, 17, 23}
    mxfp8_layers = {20, 21, 22, 23}
    dspark_tap_visits = {5, 23, 41}  # + Final Norm (visit 48)

    # Stage breaks before visit index: 6 (Prelude|P0), 18 (P0|P1), 30 (P1|P2), 42 (P2|Coda)
    cw, cg = 58, 4
    stage_gap = 20
    mtp_gap = 28
    # Total width: 48*58 + 47*4 + 4*20 + 28 + 3*58 + 2*4 = 2784 + 188 + 80 + 28 + 174 + 8 = 3262
    x_start = (W - 3262) / 2
    cy_cell = sy + 84
    ch_cell = 46

    def visit_x(v: int) -> float:
        gaps = sum(1 for b in (6, 18, 30, 42) if v >= b)
        return x_start + v * (cw + cg) + gaps * stage_gap

    def draw_bracket(bx1: float, bx2: float, label: str, color: str, y_b: float) -> None:
        svg.add(
            f'<path d="M {bx1:.1f} {y_b+7:.1f} L {bx1:.1f} {y_b:.1f} L {bx2:.1f} {y_b:.1f} L {bx2:.1f} {y_b+7:.1f}" '
            f'fill="none" stroke="{color}" stroke-width="1.6"/>',
            layer="arrows",
        )
        svg.text((bx1 + bx2) / 2, y_b - 9, label, size=11.6, weight="700", fill=color)

    draw_bracket(visit_x(0), visit_x(5) + cw, "Prelude · L0–5 (6V · Block 1)", C_MUTED, sy + 46)
    draw_bracket(visit_x(6), visit_x(17) + cw, "Core Pass 0 · L6–17 (12V · 2 Blocks → Bank₀)", C_ORANGE_DARK, sy + 46)
    draw_bracket(visit_x(18), visit_x(29) + cw, "Core Pass 1 · L6–17 (12V · +Msg(Bank₀) → Bank₁)", C_ROSE_DARK, sy + 46)
    draw_bracket(visit_x(30), visit_x(41) + cw, "Core Pass 2 · L6–17 (12V · +Msg(Bank₁))", C_ROSE_DARK, sy + 46)
    draw_bracket(visit_x(42), visit_x(47) + cw, "Coda · L18–23 (6V · L20–23 MXFP8)", C_BLUE_DARK, sy + 46)

    # Dividers for Prelude Snapshot and Loop Resets
    snap_x = (visit_x(5) + cw + visit_x(6)) / 2
    svg.add(
        f'<line x1="{snap_x:.1f}" y1="{sy+36:.1f}" x2="{snap_x:.1f}" y2="{sy+122:.1f}" '
        f'stroke="{C_INDIGO_DARK}" stroke-width="2.0" stroke-dasharray="5,4"/>',
        layer="arrows",
    )
    svg.badge(snap_x, sy + 123, "Snap", fill=C_INDIGO_DARK, w=46, h=19, size=9.8)

    for b_idx, lbl in ((18, "Reset+Bank₀"), (30, "Reset+Bank₁")):
        rx_cut = (visit_x(b_idx - 1) + cw + visit_x(b_idx)) / 2
        svg.add(
            f'<line x1="{rx_cut:.1f}" y1="{sy+36:.1f}" x2="{rx_cut:.1f}" y2="{sy+122:.1f}" '
            f'stroke="{C_ROSE_DARK}" stroke-width="2.2" stroke-dasharray="5,4"/>',
            layer="arrows",
        )
        svg.badge(rx_cut, sy + 123, lbl, fill=C_ROSE_DARK, w=82, h=19, size=9.5)

    coda_x = (visit_x(41) + cw + visit_x(42)) / 2
    svg.add(
        f'<line x1="{coda_x:.1f}" y1="{sy+36:.1f}" x2="{coda_x:.1f}" y2="{sy+122:.1f}" '
        f'stroke="{C_BLUE_DARK}" stroke-width="2.0" stroke-dasharray="5,4"/>',
        layer="arrows",
    )

    for v, (layer_id, pass_idx) in enumerate(visits):
        cx = visit_x(v) + cw / 2
        is_full = layer_id in full_layers
        is_mxfp8 = layer_id in mxfp8_layers
        if is_mxfp8:
            if is_full:
                fill, tc, stroke, mode = C_BLUE_DARK, "#FFFFFF", "#1E3A8A", "Full·FP8"
            else:
                fill, tc, stroke, mode = "#DBEAFE", "#1E40AF", "#3B82F6", "SWA·FP8"
        elif pass_idx > 0:
            if is_full:
                fill, tc, stroke, mode = C_ROSE, "#FFFFFF", C_ROSE_DARK, f"Full·P{pass_idx}"
            else:
                fill, tc, stroke, mode = "#FCE7F3", "#9D174D", C_ROSE, f"SWA·P{pass_idx}"
        elif layer_id in range(6, 18):
            if is_full:
                fill, tc, stroke, mode = C_ORANGE, "#FFFFFF", C_ORANGE_DARK, "Full·P0"
            else:
                fill, tc, stroke, mode = "#FEF3C7", "#92400E", C_ORANGE_DARK, "SWA·P0"
        else:
            if is_full:
                fill, tc, stroke, mode = C_ORANGE, "#FFFFFF", C_ORANGE_DARK, "Full"
            else:
                fill, tc, stroke, mode = "#E2E8F0", "#1E293B", "#64748B", "SWA"

        svg.box(
            cx,
            cy_cell,
            cw,
            ch_cell,
            f"L{layer_id}",
            fill=fill,
            text_color=tc,
            stroke=stroke,
            stroke_width=1.35,
            rx=6,
            size=11.8,
            sublabel=mode,
            sub_size=9.2,
            sub_color=tc,
        )
        if v in dspark_tap_visits:
            svg.badge(cx + cw / 2 - 4, cy_cell - ch_cell / 2 + 2, "T", fill=C_VIOLET, w=18, h=16, size=9.8, rx=8)

    # MTP 0..2
    mtp_x0 = visit_x(47) + cw + mtp_gap
    draw_bracket(mtp_x0, mtp_x0 + 3 * cw + 2 * cg, "DSpark MTP (3L)", C_VIOLET_DARK, sy + 46)
    mtp_modes = ["SWA·Dns", "Full·Dns", "SWA·Dns"]
    for m in range(3):
        cx = mtp_x0 + m * (cw + cg) + cw / 2
        svg.box(
            cx,
            cy_cell,
            cw,
            ch_cell,
            f"MTP{m}",
            fill=C_VIOLET_DARK if m == 1 else C_VIOLET,
            text_color="#FFFFFF",
            stroke="#4C1D95" if m == 1 else C_VIOLET_DARK,
            stroke_width=1.4,
            rx=6,
            size=11.2,
            sublabel=mtp_modes[m],
            sub_size=8.8,
        )

    # Legend strip along bottom
    legend_items = [
        ("#E2E8F0", "#64748B", "Prelude/Coda SWA-1024 (NVFP4)"),
        ("#FEF3C7", C_ORANGE_DARK, "Core Pass 0 SWA (NVFP4 · 独立KV)"),
        (C_ORANGE, C_ORANGE_DARK, "Full Global (L5/11/17 · Log-Tau + DynSConv)"),
        ("#FCE7F3", C_ROSE, "Core Pass 1/2 SWA (+Cross-Pass Msg r=64)"),
        (C_ROSE, C_ROSE_DARK, "Core Pass 1/2 Full (+Msg · 独立KV)"),
        ("#DBEAFE", "#3B82F6", "Coda L20–22 SWA (MXFP8 Experts)"),
        (C_BLUE_DARK, "#1E3A8A", "Coda L23 Full (MXFP8 Experts)"),
        (C_VIOLET, C_VIOLET_DARK, "DSpark MTP0–2 (3L Dense · block=8)"),
        (C_VIOLET, C_VIOLET_DARK, "[T] DSpark Tap (V5, V23, V41 + Final V48)"),
    ]
    lx = sx + 22
    ly = sy + 150
    for fill, stroke, lbl in legend_items:
        svg.rect(lx, ly - 7, 14, 14, fill=fill, stroke=stroke, stroke_width=1.2, rx=3)
        svg.text(lx + 20, ly, lbl, size=11.3, weight="600", fill=C_INK, anchor="start")
        est_w = sum(11.6 if ord(ch) > 127 else 6.4 for ch in lbl)
        lx += 20 + est_w + 15


def draw_left_column(svg: SVGBuilder) -> None:
    # =========================================================================
    # L1a: Router (Gate)  (x=50..600, y=306..846)
    # =========================================================================
    svg.panel(50, 306, 550, 540, "Router (Gate)", color=C_TEAL_DARK, subtitle="K-Group Det. · Sigmoid+Bias · Top-8")

    rx = 415
    lx = 225

    svg.arrow([(rx, 832), (rx, 800)], color_key="blk")
    svg.text(rx + 86, 820, "mlp_in [T,2304] BF16", size=11.0, mono=True, fill=C_INK)

    svg.trap(
        rx,
        774,
        228,
        180,
        46,
        "Linear (gate.weight · BF16)",
        sublabel="[128, 2304] · 1024-K → FP32",
        fill=C_TEAL,
        stroke=C_TEAL_DARK,
        size=12.4,
        sub_size=10.2,
    )
    svg.arrow([(rx, 751), (rx, 706)], color_key="blk")
    svg.text(rx + 88, 732, "logits [T,128] FP32", size=10.8, mono=True, fill=C_INK)

    # Split logits cleanly at y=716 (strictly above bottom-left info box y=728)
    svg.box(rx, 684, 170, 38, "LogSigmoid", fill=C_TEAL, stroke=C_TEAL_DARK, size=13.8)
    svg.arrow([(rx, 665), (rx, 522)], color_key="blk")
    svg.text(rx + 74, 598, "log_probs\n[T,128] FP32", size=10.5, mono=True, fill=C_MUTED)

    # Branch left from logits to Sigmoid (y=716 clears info box top at y=728!)
    svg.arrow([(rx, 716), (lx, 716), (lx, 676)], color_key="blk")
    svg.box(lx, 654, 148, 36, "Sigmoid", fill=C_TEAL, stroke=C_TEAL_DARK, size=13.8)
    svg.arrow([(lx, 636), (lx, 592)], color_key="blk")
    svg.text(lx + 54, 614, "[T,128] FP32", size=10.2, mono=True, fill=C_MUTED)

    # gate.bias box
    svg.box(
        112,
        576,
        96,
        48,
        "gate.bias",
        sublabel="[128] FP32",
        fill="#CCFBF1",
        text_color=C_TEAL_DARK,
        stroke=C_TEAL_DARK,
        stroke_width=1.4,
        size=12.2,
        sub_size=10.5,
        rx=8,
    )
    svg.arrow([(160, 576), (lx - 15, 576)], color_key="teal")

    svg.circle_op(lx, 576, 14, "plus", fill=C_TEAL, stroke=C_TEAL_DARK)
    svg.arrow([(lx, 562), (lx, 522)], color_key="blk")
    svg.text(lx + 56, 542, "sel [T,128] FP32", size=10.0, mono=True, fill=C_MUTED)

    svg.box(lx, 500, 152, 40, "TopK (k = 8)", sublabel="tie → low ID", fill=C_TEAL, stroke=C_TEAL_DARK, size=13.5, sub_size=10.5)
    svg.arrow([(lx, 480), (lx, 366)], color_key="blk")
    svg.text(lx - 58, 412, "topk_ids", size=12.2, mono=True, weight="700", fill=C_INK)
    svg.text(lx + 58, 412, "[T,8] INT32", size=11.0, mono=True, fill=C_INK)
    svg.arrow([(lx + 76, 500), (rx - 74, 500)], color_key="blk")

    svg.box(rx, 500, 144, 38, "Gather", fill=C_TEAL, stroke=C_TEAL_DARK, size=14)
    svg.arrow([(rx, 481), (rx, 456)], color_key="blk")
    svg.text(rx + 60, 468, "[T,8] FP32", size=10.4, mono=True, fill=C_MUTED)

    svg.box(rx, 438, 160, 34, "Softmax (_sum8)", fill=C_TEAL, stroke=C_TEAL_DARK, size=13.0)
    svg.arrow([(rx, 421), (rx, 400)], color_key="blk")

    svg.box(rx, 382, 160, 32, "× 8.0 (route_scale)", fill=C_TEAL_DARK, stroke="#115E59", size=12.6)
    svg.arrow([(rx, 366), (rx, 344)], color_key="blk")
    svg.text(rx + 84, 355, "gammas [T,8] FP32", size=10.8, mono=True, fill=C_INK)

    # Bottom-left info box (y=728..834, safely below y=716 branch arrow!)
    svg.rect(68, 728, 224, 106, fill=C_TEAL_LIGHT, stroke=C_TEAL, stroke_width=1.2, rx=8)
    svg.text_lines(
        78,
        736,
        [
            "• 纯路由 MoE (n_shared = 0)",
            "• 1024 宽 K-Group 按序累加对齐",
            "• Padding Token 置 -1 (跳过计算)",
            "• EP = TP: 仅保留 [lo, hi) 局部行",
            "• 支持按 48 Visits 捕获路由 ID",
        ],
        size=11.0,
        line_h=18.2,
        fill=C_INK,
    )

    # =========================================================================
    # L1b: Expert MLP (Softcapped SwiGLU "SiTU" + Quant)  (x=630..1310, y=306..846)
    # =========================================================================
    svg.panel(630, 306, 680, 540, "Expert MLP (Softcap SwiGLU · SiTU)", color=C_GREEN_DARK, subtitle="gate_cap=4 · up_cap=25 · γ Pre-W2")

    ux = 790
    gx = 1098

    svg.arrow([(944, 830), (944, 796)], color_key="blk", head_end=False)
    svg.text(1092, 818, "act [M_tile,2304] NVFP4/MXFP8", size=11.0, mono=True, fill=C_INK)
    svg.arrow([(944, 796), (ux, 796), (ux, 772)], color_key="blk")
    svg.arrow([(944, 796), (gx, 796), (gx, 772)], color_key="blk")

    svg.trap(ux, 746, 228, 184, 46, "w13_weight (up half)", sublabel="[E,2304,2304] NVFP4/MXFP8", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.6, sub_size=10.0)
    svg.trap(gx, 746, 228, 184, 46, "w13_weight (gate half)", sublabel="interleaved (g,u) → BF16", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.6, sub_size=10.0)

    svg.arrow([(ux, 723), (ux, 694)], color_key="blk")
    svg.arrow([(gx, 723), (gx, 694)], color_key="blk")
    svg.text(ux - 88, 708, "up [M,1152]\nBF16→FP32", size=9.8, mono=True, fill=C_INK)
    svg.text(gx + 92, 708, "gate [M,1152]\nBF16→FP32", size=9.8, mono=True, fill=C_INK)

    svg.box(ux, 672, 206, 38, "25 · tanh(u / 25)", fill="#A3D95B", text_color="#1A2E05", stroke=C_GREEN_DARK, size=12.8)
    svg.box(gx, 672, 206, 38, "4 · tanh(g / 4) ⊙ σ(g)", fill="#A3D95B", text_color="#1A2E05", stroke=C_GREEN_DARK, size=12.5)

    svg.arrow([(ux, 653), (ux, 616)], color_key="blk")
    svg.arrow([(gx, 653), (gx, 600), (ux + 18, 600)], color_key="blk")

    svg.circle_op(ux, 600, 15, "mul", fill=C_GREEN, stroke=C_GREEN_DARK)
    svg.arrow([(ux, 585), (ux, 558)], color_key="blk")

    # Multiply routing weight gamma BEFORE down_proj + online quantize
    svg.box(
        ux + 14,
        526,
        228,
        56,
        "× γ (Routing) + Online Quant",
        sublabel="bf16(act·γ) → NVFP4(U8) / MXFP8(FP8)",
        fill=C_GREEN_DARK,
        stroke="#365314",
        size=11.8,
        sub_size=9.5,
    )
    svg.arrow([(642, 526), (ux + 14 - 116, 526)], color_key="teal")
    svg.text(642, 502, "γ [M]\nFP32", size=9.6, mono=True, weight="700", fill=C_TEAL_DARK, anchor="start")
    svg.arrow([(ux, 498), (ux, 468)], color_key="blk")
    svg.text(ux + 88, 483, "activated [M,1152]\nNVFP4 / MXFP8", size=9.8, mono=True, fill=C_INK)

    svg.trap(ux, 440, 186, 228, 48, "Linear (w2_weight)", sublabel="[E,2304,1152] NVFP4/MXFP8", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.8, sub_size=10.2)
    svg.arrow([(ux, 416), (ux, 352)], color_key="blk")
    svg.text(ux + 84, 378, "down [M_tile,2304]\nBF16", size=10.8, mono=True, fill=C_INK)

    # Specs box on right
    svg.rect(968, 354, 322, 212, fill=C_GREEN_LIGHT, stroke=C_GREEN, stroke_width=1.4, rx=10)
    svg.text_lines(
        982,
        366,
        [
            "hidden_size = 2304 | inter = 1152",
            "单专家参数 = 3 × 2304 × 1152 = 7.96M",
            "γ 提前在 SwiGLU 阶段乘入 (w2 之前)",
            "swiglu_quantize 单 kernel 融合:",
            "  Softcap + SiLU + ×γ + 动态量化",
            "L0–19: NVFP4 (E2M1, per-16 E4M3)",
            "L20–23: MXFP8 (E4M3, per-32 UE8M0)",
            "SM100: TRT-LLM-gen BMM (Tile-Pad)",
            "SM120: Triton/Humming · SM90: Humming",
        ],
        size=11.5,
        line_h=21.2,
        fill=C_INK,
    )

    # =========================================================================
    # L2: MoE Layer (All 24L / 48 Visits)  (x=50..1310, y=876..1216)
    # =========================================================================
    svg.panel(50, 876, 1260, 340, "MoE Layer (All 24L · 48 Visits)", color=C_BLUE_DARK, subtitle="128 Routed (Top-8 · 无共享专家) · L0–19 NVFP4 / L20–23 MXFP8")

    # Input bus
    svg.arrow([(520, 1210), (520, 1170)], color_key="blk")
    svg.text(628, 1196, "mlp_in[0] [T,2304] BF16", size=11.6, mono=True, fill=C_INK)

    svg.box(520, 1146, 280, 44, "Router (Gate) + Route & Quant", sublabel="top-8 active / token · Tile-Pad Layout", fill=C_TEAL, stroke=C_TEAL_DARK, size=13.5, sub_size=10.8)

    # 128 Routed Experts sub-box
    svg.rect(86, 986, 870, 106, fill="#F8FAFC", stroke=C_BLUE, stroke_width=1.6, rx=10, dash="7,4")
    svg.text(102, 1004, "128 Routed Experts (EP = TP · 每 token 激活 8 个 · 无 Shared Expert)", size=12.5, weight="700", fill=C_BLUE_DARK, anchor="start")
    svg.box(176, 1048, 138, 40, "MLP (E0)", fill=C_GREEN, stroke=C_GREEN_DARK, size=13.5)
    svg.box(346, 1048, 138, 40, "MLP (E1)", fill=C_GREEN, stroke=C_GREEN_DARK, size=13.5)
    svg.box(516, 1048, 138, 40, "MLP (E2)", fill=C_GREEN, stroke=C_GREEN_DARK, size=13.5)
    svg.text(650, 1048, "•  •  •", size=18, weight="800", fill=C_INK)
    svg.box(796, 1048, 158, 40, "MLP (E127)", fill=C_GREEN, stroke=C_GREEN_DARK, size=13.5)

    # Distributor bar below experts
    svg.arrow([(520, 1124), (520, 1106)], color_key="blk", dash="5,4", head_end=False, width=1.6)
    svg.text(684, 1114, "act [M_tile,2304] NVFP4/MXFP8", size=10.4, mono=True, fill=C_MUTED)
    svg.arrow([(176, 1106), (796, 1106)], color_key="blk", dash="5,4", head_end=False, width=1.6)
    for tx in (176, 346, 516, 796):
        svg.arrow([(tx, 1106), (tx, 1070)], color_key="blk", dash="5,4", width=1.6)

    # Combine & AllReduce (exit arrow at x=560 clears panel title completely!)
    svg.box(560, 944, 420, 36, "FP32 Top-8 Combine (BF16 round) + TP AllReduce", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.6)
    svg.arrow([(560, 986), (560, 964)], color_key="blk", dash="5,4", width=1.8)
    svg.text(672, 974, "down [M_tile,2304] BF16", size=10.4, mono=True, fill=C_MUTED)
    svg.arrow([(560, 926), (560, 892)], color_key="blk")
    svg.text(676, 906, "moe_out [T,2304] BF16", size=11.6, mono=True, fill=C_INK)

    # Right summary card
    svg.rect(984, 922, 304, 272, fill=C_BLUE_LIGHT, stroke=C_BLUE, stroke_width=1.4, rx=10)
    svg.text(1000, 942, "MoE 关键参数 (Inkling-2-Mini)", size=13.8, weight="700", fill=C_BLUE_DARK, anchor="start")
    svg.text_lines(
        1000,
        962,
        [
            "• 每层 MoE 参数: 1.02B (128×7.96M)",
            "• 24 层 MoE 合计: 24.47B (93.9%)",
            "• 单次 visit 激活: 8 专家 (~63.7M)",
            "• 48 Visits 有效计算: ~4.42B",
            "  (24L 唯一非词表激活 ~2.21B)",
            "• L0–L19: NVFP4 权重 + 激活",
            "• L20–L23: MXFP8 权重 + 激活",
            "• 小 batch 可将 Combine+AllReduce",
            "  直接融合进 mlp_sconv_mix",
        ],
        size=11.8,
        line_h=23.2,
        fill=C_INK,
    )

    # Zoom connectors from MoE up to Router & Expert MLP
    svg.zoom_line(330, 1124, 50, 846, color=C_TEAL_DARK, dash="7,5")
    svg.zoom_line(610, 1124, 600, 846, color=C_TEAL_DARK, dash="7,5")
    svg.zoom_line(717, 1028, 630, 846, color=C_GREEN_DARK, dash="7,5")
    svg.zoom_line(875, 1028, 1310, 846, color=C_GREEN_DARK, dash="7,5")

    # =========================================================================
    # L3: Block Attention Residuals (Block AttnRes)  (x=50..1310, y=1246..1702)
    # =========================================================================
    svg.panel(50, 1246, 1260, 456, "Block Attention Residuals (Block AttnRes · 替代单残差流)", color=C_INDIGO_DARK, subtitle="block_size=6 · normalize_values=True · FP32 Mix")

    # Left half: Block Stack & Softmax Mix (x=72..706, y=1296..1680)
    svg.rect(72, 1296, 634, 384, fill="#FAF9FF", stroke=C_INDIGO, stroke_width=1.4, rx=10, dash="6,4")
    svg.text(88, 1316, "分块残差栈 stack[0..K] 与 Softmax 注意力混合 (每 6 层封存 1 块)", size=13.5, weight="700", fill=C_INDIGO_DARK, anchor="start")

    # Stack blocks row at y=1376
    blk_labels = [
        ("Block 0", "Embed", C_INDIGO),
        ("Block 1", "L0–L5", C_INDIGO),
        ("Block 2", "L6–L11", C_INDIGO),
        ("Block 3", "L12–L17", C_INDIGO),
        ("Partial", "当前累加块", C_ORANGE_DARK),
    ]
    bx = 138
    for title_b, sub_b, bcol in blk_labels:
        svg.box(bx, 1378, 104, 48, title_b, sublabel=sub_b, fill=bcol, stroke="#312E81" if bcol == C_INDIGO else "#9A3412", size=12.2, sub_size=10.2, rx=7)
        bx += 116

    # Bus down from blocks to RMS-norm & scoring (clean non-overlapping label!)
    svg.arrow([(370, 1402), (370, 1442)], color_key="indigo")
    svg.text(382, 1420, "stack[:K] [K,T,2304] BF16 + partial [T,2304]", size=10.2, mono=True, fill=C_INK, anchor="start")

    # Query input on left
    svg.box(164, 1476, 158, 56, "attn/mlp_queries", sublabel="[Q, 2304] FP32 · ×D⁻⁰·⁵", fill="#E0E7FF", text_color="#1E1B4B", stroke=C_INDIGO_DARK, size=11.6, sub_size=10.0)
    svg.arrow([(243, 1476), (274, 1476)], color_key="indigo")

    # Scorer + Mix box
    svg.box(
        482,
        1476,
        412,
        64,
        "Normalized-Value Block Softmax Mix (FP32)",
        sublabel="s_n = ⟨q, x_n⟩·rstd_n  |  mix [Q,T,2304] FP32 = ∑ p_n·(x_n·rstd_n)",
        fill=C_INDIGO_DARK,
        stroke="#312E81",
        size=12.4,
        sub_size=10.0,
    )

    # Clean T-fork into two exit paths (zero dangling arrow stub!)
    svg.arrow([(482, 1508), (482, 1524)], color_key="indigo", head_end=False)
    svg.arrow([(482, 1524), (276, 1524), (276, 1540)], color_key="blue")
    svg.arrow([(482, 1524), (582, 1524), (582, 1540)], color_key="rose")
    svg.box(276, 1564, 356, 44, "Pass 0: 融合 RMSNorm → inputs [Q,T,2304] BF16", sublabel="Local/MLP: Q=1 · Full Attn: Q=3 (x_q, x_k, x_v)", fill=C_BLUE, stroke=C_BLUE_DARK, size=11.4, sub_size=9.8)
    svg.box(582, 1564, 212, 44, "Pass 1/2: dest [Q,T,2304]", sublabel="FP32 → Loop Controller", fill=C_ROSE, stroke=C_ROSE_DARK, size=11.4, sub_size=9.8)

    svg.rect(88, 1600, 602, 66, fill="#EEF2FF", stroke="#C7D2FE", stroke_width=1.2, rx=8)
    svg.text_lines(
        100,
        1608,
        [
            "• first = (i % 6 == 0): MLP 前立即将 partial 封存进 stack，随后 num_blocks += 1 开启新块",
            "• 残差更新融合在 mlp_sconv 中: stack[num_blocks] = (partial + attn_out) + mlp_sconv_out",
            "• 终态聚合: output_query 混合全部已完成块 + 最终 partial，经 self.norm 输出到 LM-Head",
        ],
        size=11.1,
        line_h=18.5,
        fill=C_INK,
    )

    # Right half: Fused ShortConv + AttnRes + TP Communication Paths (x=728..1288, y=1296..1680)
    svg.rect(728, 1296, 560, 384, fill="#FFFFFF", stroke=C_INDIGO, stroke_width=1.4, rx=10)
    svg.text(746, 1316, "隐状态短卷积 + AttnRes + TP 通信融合路径", size=14, weight="700", fill=C_INDIGO_DARK, anchor="start")

    # Top-to-bottom pipeline inside right box
    fx = 1008
    svg.box(fx, 1364, 512, 44, "子层输出: Attention wo_ud / MoE Combine (TP Partial)", fill="#F1F5F9", text_color=C_INK, stroke="#64748B", size=12.4)
    svg.arrow([(fx, 1386), (fx, 1410)], color_key="indigo")

    # 3 execution modes side by side
    svg.box(828, 1450, 164, 72, "① TP = 1 (非融合)", sublabel="short_conv (Triton)\n→ attn_res (Triton)", fill="#E0E7FF", text_color="#1E1B4B", stroke=C_INDIGO_DARK, size=11.8, sub_size=10.2)
    svg.box(1008, 1450, 172, 72, "② TP>1 小/中 Batch", sublabel="≤128 tok · MNNVL\nallreduce_conv_mix", fill=C_INDIGO_DARK, text_color="#FFFFFF", stroke="#312E81", size=11.6, sub_size=10.2)
    svg.box(1188, 1450, 164, 72, "③ TP>1 中大 Batch", sublabel="AllReduce +\nconv_mix (SM90/100)", fill="#E0E7FF", text_color="#1E1B4B", stroke=C_INDIGO_DARK, size=11.6, sub_size=10.2)

    svg.arrow([(fx, 1400), (828, 1400), (828, 1412)], color_key="indigo")
    svg.arrow([(fx, 1400), (1188, 1400), (1188, 1412)], color_key="indigo")

    svg.arrow([(828, 1486), (828, 1506), (fx, 1506), (fx, 1522)], color_key="indigo")
    svg.arrow([(1008, 1486), (1008, 1522)], color_key="indigo")
    svg.arrow([(1188, 1486), (1188, 1506), (fx, 1506)], color_key="indigo", head_end=False)

    svg.box(
        fx,
        1554,
        512,
        60,
        "单 Kernel 融合: 静卷积 (W=4, 1/√5) + 写 ConvState + 残差 + 下一子层 AttnRes",
        sublabel="attn_sconv 产出下步 MLP 输入 · mlp_sconv 更新 stack 并直接产出下层 Attention 输入",
        fill=C_INDIGO,
        stroke=C_INDIGO_DARK,
        size=11.8,
        sub_size=10.2,
    )

    svg.rect(752, 1598, 512, 68, fill="#FFF7ED", stroke=C_ORANGE, stroke_width=1.2, rx=8)
    svg.text_lines(
        766,
        1608,
        [
            "• 1-Shot / 2-Shot Lamport MNNVL: 跨卡严格按 rank 顺序 FP32 求和再 round BF16",
            "• 注: 非 Loop 主模型大 batch (≥2048/1536 tok) 另支持 Sequence Parallel 切分 stack；",
            "  Inkling-2-Mini (Loop 模型) 设 seq_parallel_paths = False，保持完整残差栈。",
        ],
        size=11.0,
        line_h=18.5,
        fill=C_INK,
    )

    # =========================================================================
    # L4: Looped Core Cross-Pass Message Controller  (x=50..1310, y=1732..2312)
    # =========================================================================
    svg.panel(50, 1732, 1260, 580, "Looped Core Cross-Pass Message Controller (L6–L17 × 3 Passes)", color=C_ROSE_DARK, subtitle="gate_rank=64 · 4 Streams (attn, k, v, mlp) · 2-Block Bank")

    # Left half: Cross-Pass Bank Extraction & Query Read (x=74..616)
    ex = 344
    svg.rect(74, 1776, 542, 516, fill=C_ROSE_LIGHT, stroke=C_ROSE, stroke_width=1.5, rx=10, dash="6,4")
    svg.text(90, 1796, "① 跨 Pass 状态回滚与 2-Block Bank 读取", size=13.8, weight="700", fill=C_ROSE_DARK, anchor="start")

    svg.box(ex, 2248, 468, 48, "Pass p−1 结束 (Core L6–L17 = 12 层 = 2 AttnRes Blocks)", sublabel="bank = stack[prelude+1 : prelude+3].clone()  →  [2, T, 2304]", fill="#FFE4E6", text_color=C_ROSE_DARK, stroke=C_ROSE_DARK, size=12.4, sub_size=10.6)
    svg.arrow([(ex, 2224), (ex, 2186)], color_key="rose")

    svg.box(ex, 2158, 468, 52, "重置残差栈回到 Prelude 快照 (L0–L5 状态)", sublabel="num_blocks ← prelude_blocks · stack[num_blocks] ← prelude_partial", fill="#FFFFFF", text_color=C_INDIGO_DARK, stroke=C_INDIGO_DARK, stroke_width=1.6, size=12.5, sub_size=10.6)
    svg.arrow([(ex, 2132), (ex, 2096)], color_key="rose")

    svg.box(ex, 2064, 468, 60, "Cross-Pass AttnRes Read (对 Bank 的 2 个块混合)", sublabel="message_queries[i−6] [4, 2304] (FP32 · 预乘 D⁻⁰·⁵) → attn_res(bank[0], bank[1])", fill=C_ROSE, stroke=C_ROSE_DARK, size=12.5, sub_size=10.4)
    svg.arrow([(ex, 2034), (ex, 1998)], color_key="rose")
    svg.text(ex + 136, 2016, "messages [4, T, 2304] (FP32)", size=11.4, mono=True, fill=C_ROSE_DARK)

    # 4 streams chips
    st_names = [("attn (Q)", 152), ("k", 280), ("v", 408), ("mlp", 536)]
    for s_lbl, sx_c in st_names:
        svg.box(sx_c, 1974, 114, 38, s_lbl, fill=C_ROSE_DARK, stroke="#881337", size=12.5, rx=7)

    # Note card
    svg.rect(96, 1824, 498, 122, fill="#FFFFFF", stroke=C_ROSE, stroke_width=1.3, rx=9)
    svg.text_lines(
        110,
        1834,
        [
            "• 4 路控制器权重堆叠存储 (controller_down & controller_gain_forget):",
            "  slice(0, 3) 一次 BMM 并行调制 (x_q, x_k, x_v)；slice(3, 4) 调制 mlp_in",
            "• Pass 1 & 2 中，Local SWA 层也会将单路 dest 广播为 3 路并与 (attn, k, v)",
            "  消息分别门控融合，因此按 Full 层方式分别投影 q/k/v！",
            "• 12 个 Core 层总控制器参数仅 28.3M (4×4×64×2304×12)",
        ],
        size=11.2,
        line_h=21.0,
        fill=C_INK,
    )

    # Clean arrow from 4 streams to Right Half
    svg.arrow([(593, 1974), (636, 1974)], color_key="rose", width=2.2)

    # Right half: Low-Rank Gated Blending (x=638..1288, y=1776..2292)
    svg.rect(638, 1776, 650, 516, fill="#FFFFFF", stroke=C_ROSE, stroke_width=1.5, rx=10)
    svg.text(656, 1796, "② 低秩门控融合 (Inkling2MessageController · 融合 RMSNorm)", size=13.8, weight="700", fill=C_ROSE_DARK, anchor="start")

    gx_c = 840
    vx_c = 1154

    svg.box(gx_c, 1852, 240, 44, "dest [S, T, 2304] (FP32)", sublabel="本 pass 当前 AttnRes 混合", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.4, sub_size=10.4)
    svg.box(vx_c, 1852, 232, 44, "message [S, T, 2304] (FP32)", sublabel="上 pass Bank 读出消息", fill=C_ROSE, stroke=C_ROSE_DARK, size=12.2, sub_size=10.4)

    # pair_rms_norm
    svg.arrow([(gx_c, 1874), (gx_c, 1906)], color_key="indigo")
    svg.arrow([(vx_c, 1874), (vx_c, 1894), (gx_c + 124, 1894), (gx_c + 124, 1906)], color_key="rose")
    svg.box(942, 1930, 384, 44, "pair_rms_norm(dest, message)", sublabel="各自无权重 RMSNorm 拼接 → [S, T, 4608] (BF16)", fill=C_ROSE, stroke=C_ROSE_DARK, size=12.6, sub_size=10.4)

    svg.arrow([(942, 1952), (942, 1978)], color_key="rose")
    svg.text(1042, 1964, "pair [S,T,4608] BF16", size=10.4, mono=True, fill=C_MUTED)
    svg.trap(942, 2004, 354, 256, 48, "BMM (controller_down · BF16)", sublabel="[S, 64, 4608] → hidden [S,T,64] BF16", fill=C_ROSE_DARK, stroke="#881337", size=12.4, sub_size=10.0)

    svg.arrow([(942, 2028), (942, 2054)], color_key="rose")
    svg.text(1036, 2040, "hidden [S,T,64] BF16", size=10.4, mono=True, fill=C_MUTED)
    svg.trap(942, 2080, 256, 376, 48, "BMM (controller_gain_forget · BF16)", sublabel="[S, 4608, 64] → gain_forget [S,T,4608] FP32", fill=C_ROSE_DARK, stroke="#881337", size=12.0, sub_size=9.8)

    svg.arrow([(942, 2104), (942, 2132)], color_key="rose")
    svg.text(1062, 2117, "gain_forget [S,T,4608] FP32", size=10.2, mono=True, fill=C_MUTED)

    # Residual shortcuts of dest & message into blend_rms_norm
    svg.arrow([(gx_c - 120, 1852), (664, 1852), (664, 2168), (694, 2168)], color_key="indigo", dash="6,4")
    svg.arrow([(vx_c + 60, 1874), (1256, 1874), (1256, 2168), (1228, 2168)], color_key="rose", dash="6,4")

    svg.box(
        961,
        2168,
        530,
        66,
        "blend_rms_norm (单 Triton Kernel · 非 FMA FP32)",
        sublabel="x = (1 − tanh(forget)) ⊙ dest + tanh(gain) ⊙ message  →  RMSNorm(norm_w)",
        fill="#FCE7F3",
        text_color=C_ROSE_DARK,
        stroke=C_ROSE_DARK,
        stroke_width=1.8,
        size=12.5,
        sub_size=10.5,
    )
    svg.arrow([(961, 2201), (961, 2228)], color_key="rose")
    svg.box(
        961,
        2254,
        530,
        44,
        "输出 BF16 [S, T, 2304] → 送入 Attention (x_q, x_k, x_v) 或 MoE (mlp_in)",
        sublabel="小 M (SM120) 自动走 sm12x_bf16_ll_gemm；其余走 torch.bmm",
        fill=C_ROSE_LIGHT,
        text_color=C_ROSE_DARK,
        stroke=C_ROSE_DARK,
        size=12.2,
        sub_size=10.5,
    )

    # =========================================================================
    # L5: Vision Encoder + 2x2 Merge Adapter (0.32B)  (x=50..1310, y=2342..2922)
    # =========================================================================
    svg.panel(50, 2342, 1260, 580, "Vision Encoder + 2×2 Merge Adapter (0.32B · 原生多模态)", color=C_SKY_DARK, subtitle="23L PE-Lang ViT + 2×2 Merge → 2304 · Encoder CUDA Graph")

    vx1 = 212
    svg.box(vx1, 2852, 246, 48, "Image Input [H,W,3] UINT8", sublabel="透明通道 8×8 棋盘格(204/153)合成", fill=C_SKY_LIGHT, text_color=C_SKY_DARK, stroke=C_SKY, size=12.2, sub_size=10.0)
    svg.arrow([(vx1, 2828), (vx1, 2796)], color_key="sky")
    svg.text(vx1 + 78, 2812, "vision_pixels\n[h·w,40,40,3] BF16", size=9.2, mono=True, fill=C_SKY_DARK)
    svg.box(vx1, 2766, 246, 52, "Pad 40px + gather_patches", sublabel="patches [4·h·w, 1200] BF16 · [-1,1]", fill=C_SKY, stroke=C_SKY_DARK, size=12.2, sub_size=10.0)
    svg.arrow([(vx1, 2740), (vx1, 2704)], color_key="sky")
    svg.trap(vx1, 2672, 200, 248, 56, "patch_embedding + Pos + CLS", sublabel="[1024,1200] BF16 + 双线性Pos + ln_pre", fill=C_SKY_DARK, stroke="#0C4A6E", size=12.0, sub_size=9.8)

    svg.arrow([(vx1, 2644), (vx1, 2588), (376, 2588), (376, 2864), (618, 2864), (618, 2849)], color_key="sky")
    svg.text(294, 2566, "hidden, normed\n[1+4·h·w, 1024] BF16", size=10.2, mono=True, fill=C_INK)

    # Vision specs card
    svg.rect(74, 2400, 286, 146, fill=C_SKY_LIGHT, stroke=C_SKY, stroke_width=1.2, rx=8)
    svg.text_lines(
        88,
        2410,
        [
            "• 23 层 PE-Lang ViT · dim = 1024",
            "• 16 注意力头 (d = 64) · 2D RoPE",
            "• native_patch=20 · merge=2 (40px)",
            "• GELU MLP (ratio=4 → 4096)",
            "• LayerScale (ls_1/ls_2) + LayerNorm",
            "• TP 全复制 · 支持 Encoder CUDA Graph",
            "• 视觉 Token 替换 IMAGE_PAD (200054)",
        ],
        size=11.2,
        line_h=19.2,
        fill=C_INK,
    )

    # Middle: 23x ViT Block (x=402..834, y=2398..2892)
    svg.rect(402, 2398, 430, 494, fill="#F8FDFF", stroke=C_SKY_DARK, stroke_width=1.8, rx=12, dash="8,5")
    svg.text(420, 2420, "23× ViT Block (全双向注意力 + LayerScale)", size=14.4, weight="700", fill=C_SKY_DARK, anchor="start")

    vcx = 618
    svg.box(vcx, 2828, 290, 38, "LayerNorm (ln_1 · 1024)", fill=C_SKY, stroke=C_SKY_DARK, size=12.8)
    svg.arrow([(vcx, 2809), (vcx, 2782)], color_key="sky")
    svg.box(vcx, 2750, 344, 56, "Bidirectional MHA (qkv + out_proj)", sublabel="16h × 64 · 2D-RoPE(跳CLS) · FA4/FA3/FA2", fill=C_SKY_DARK, stroke="#0C4A6E", size=13.0, sub_size=10.6)
    svg.arrow([(vcx, 2722), (vcx, 2696)], color_key="sky")
    svg.box(vcx, 2678, 260, 32, "× ls_1.gamma + Residual", fill="#BAE6FD", text_color="#0C4A6E", stroke=C_SKY_DARK, size=12.2)
    svg.arrow([(432, 2864), (432, 2678), (vcx - 132, 2678)], color_key="sky", dash="5,4")
    svg.arrow([(vcx, 2662), (vcx, 2634)], color_key="sky")

    svg.box(vcx, 2612, 290, 38, "LayerNorm (ln_2 · 1024)", fill=C_SKY, stroke=C_SKY_DARK, size=12.8)
    svg.arrow([(vcx, 2593), (vcx, 2566)], color_key="sky")
    svg.box(vcx, 2536, 344, 52, "GELU MLP (c_fc, c_proj)", sublabel="1024 → 4096 (GELU) → 1024", fill=C_GREEN, stroke=C_GREEN_DARK, size=13.2, sub_size=11.0)
    svg.arrow([(vcx, 2510), (vcx, 2484)], color_key="sky")
    svg.box(vcx, 2466, 260, 32, "× ls_2.gamma + Residual", fill="#BAE6FD", text_color="#0C4A6E", stroke=C_SKY_DARK, size=12.2)
    svg.arrow([(432, 2650), (432, 2466), (vcx - 132, 2466)], color_key="sky", dash="5,4")

    # Exit from ViT top -> Right Merge Adapter
    svg.arrow([(vcx, 2450), (vcx, 2434), (860, 2434), (860, 2844), (924, 2844)], color_key="sky")

    # Right: Drop CLS + 2x2 Merge + Adapter MLP
    ax = 1098
    svg.box(ax, 2844, 344, 48, "Drop CLS + 2×2 Merge (pool_rows)", sublabel="pooled [h·w, 4096] BF16", fill="#E0F2FE", text_color=C_SKY_DARK, stroke=C_SKY_DARK, size=12.4, sub_size=10.4)
    svg.arrow([(ax, 2820), (ax, 2776)], color_key="sky")
    svg.text(ax + 94, 2798, "pooled [h·w,4096] BF16", size=9.8, mono=True, fill=C_MUTED)

    svg.trap(ax, 2746, 310, 310, 50, "proj_in (Linear · BF16, no bias)", sublabel="[4096, 4096] → [h·w, 4096] BF16", fill=C_SKY_DARK, stroke="#0C4A6E", size=12.2, sub_size=10.2)
    svg.arrow([(ax, 2721), (ax, 2684)], color_key="sky")
    svg.box(ax, 2662, 180, 38, "GELU", fill=C_SKY, stroke=C_SKY_DARK, size=13.5)
    svg.arrow([(ax, 2643), (ax, 2604)], color_key="sky")
    svg.trap(ax, 2576, 310, 246, 50, "proj_out (Linear · BF16, no bias)", sublabel="[2304, 4096] → embeds [h·w, 2304] BF16", fill=C_SKY_DARK, stroke="#0C4A6E", size=12.0, sub_size=10.0)
    svg.arrow([(ax, 2551), (ax, 2498)], color_key="sky")
    svg.text(ax + 94, 2524, "embeds [h·w,2304] BF16", size=9.8, mono=True, fill=C_SKY_DARK)

    svg.box(
        ax,
        2456,
        362,
        74,
        "Multimodal Span Replace",
        sublabel="保留 <|content_image|>(200005)，用视觉向量覆写\n后续 h×w 个 IMAGE_PAD_ID (200054) 位置",
        fill="#BAE6FD",
        text_color="#0C4A6E",
        stroke=C_SKY_DARK,
        size=13.0,
        sub_size=10.2,
    )


def draw_center_backbone(svg: SVGBuilder) -> None:
    cx = 1740

    # =========================================================================
    # Top: DSpark MTP summary + Logits + LM-Head + Final Norm + Final AttnRes
    # =========================================================================
    svg.box(
        cx,
        362,
        374,
        92,
        "DSpark Speculative Draft (mtp.0–2)",
        sublabel="3L Dense (SWA/Full/SWA) · block=8 · Markov(r=256)",
        fill=C_VIOLET_LIGHT,
        text_color=C_VIOLET_DARK,
        stroke=C_VIOLET_DARK,
        stroke_width=2.0,
        dash="8,5",
        size=14.6,
        sub_size=11.6,
        rx=12,
    )
    svg.arrow([(cx, 452), (cx, 410)], color_key="violet")

    svg.box(cx, 474, 344, 42, "Softcap(30.0) → Logits [T, 200058]", fill="#F1F5F9", text_color=C_INK, stroke="#64748B", size=13.2, rx=10)
    svg.arrow([(cx, 526), (cx, 497)], color_key="blk")
    svg.text(cx + 102, 511, "[T, 201024] FP32", size=10.6, mono=True, fill=C_MUTED)

    svg.box(cx, 552, 344, 48, "ParallelLMHead (unembed.weight)", sublabel="2304 → 201,024 (BF16 W → FP32 out · untied)", fill=C_BLUE, stroke=C_BLUE_DARK, size=13.8, sub_size=10.8)
    svg.arrow([(cx, 608), (cx, 578)], color_key="blk")
    svg.text(cx + 96, 593, "[T, 2304] BF16", size=10.6, mono=True, fill=C_MUTED)

    svg.box(cx, 632, 316, 44, "Final RMSNorm (self.norm)", sublabel="eps = 1e-6 · [T] DSpark Tap @ V48", fill=C_BLUE, stroke=C_BLUE_DARK, size=13.5, sub_size=10.8)
    svg.arrow([(cx, 686), (cx, 656)], color_key="blk")
    svg.text(cx + 96, 671, "[T, 2304] FP32", size=10.6, mono=True, fill=C_MUTED)

    svg.box(
        cx,
        712,
        356,
        48,
        "Final Block AttnRes (output_query)",
        sublabel="FP32 混合 stack[:num_blocks] + 最终 partial",
        fill=C_INDIGO_DARK,
        stroke="#312E81",
        size=13.5,
        sub_size=10.8,
    )
    svg.arrow([(cx, 774), (cx, 738)], color_key="indigo")
    svg.text(cx + 114, 756, "stack[0..4] [5,T,2304]", size=10.5, mono=True, fill=C_INDIGO_DARK)

    # =========================================================================
    # Coda Block: 6x (L18..L23, Pass 0, continues from Pass 2)  y=774..1216
    # =========================================================================
    svg.rect(1445, 774, 590, 442, fill="#FAFCFF", stroke=C_BLUE_DARK, stroke_width=2.2, rx=14, dash="10,6", layer="panels")
    svg.text(1465, 798, "Coda · 6× (L18–L23 · Pass 0)", size=16.5, weight="800", fill=C_BLUE_DARK, anchor="start")
    svg.text(2015, 798, "延续 Pass 2 残差栈", size=12.8, weight="700", fill=C_BLUE_DARK, anchor="end")

    svg.box(cx, 844, 336, 36, "mlp_sconv (W=4) + Residual → stack", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.4)
    svg.arrow([(cx, 892), (cx, 864)], color_key="blk")
    svg.text(cx + 12, 878, "moe_out [T,2304] BF16", size=9.6, mono=True, fill=C_MUTED, anchor="start")
    svg.box(
        cx,
        926,
        344,
        62,
        "MoE (128 Routed · Top-8)",
        sublabel="L18–19: NVFP4 · L20–23: MXFP8 · SiTU",
        fill="#FFFFFF",
        text_color=C_BLUE_DARK,
        stroke=C_BLUE_DARK,
        stroke_width=2.0,
        dash="7,4",
        size=14.4,
        sub_size=11.0,
    )
    svg.arrow([(cx, 984), (cx, 959)], color_key="blk")
    svg.text(cx + 12, 972, "mlp_in [T,2304] BF16", size=9.6, mono=True, fill=C_MUTED, anchor="start")
    svg.box(cx, 1006, 356, 38, "attn_sconv (W=4) + AttnRes → mlp_norm", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.2)
    svg.arrow([(cx, 1054), (cx, 1027)], color_key="blk")
    svg.text(cx + 12, 1041, "attn_partial [T,2304] BF16", size=9.6, mono=True, fill=C_MUTED, anchor="start")
    svg.box(
        cx,
        1088,
        372,
        62,
        "Rel-Bias GQA Attention (24Q:8KV)",
        sublabel="L18–22: SWA-1024 · L23: Full Global + Log-Tau",
        fill=C_ORANGE_LIGHT,
        text_color=C_ORANGE_DARK,
        stroke=C_ORANGE_DARK,
        stroke_width=1.9,
        dash="7,4",
        size=14.0,
        sub_size=11.0,
    )
    svg.arrow([(cx, 1146), (cx, 1121)], color_key="blk")
    svg.text(cx + 12, 1134, "inputs [1|3,T,2304] BF16", size=9.6, mono=True, fill=C_MUTED, anchor="start")
    svg.box(cx, 1168, 326, 38, "Block AttnRes Mix → attn_norm", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.6)

    # =========================================================================
    # Looped Core Block: 12L x 3 Passes = 36 Visits (L6..L17)  y=1246..2112
    # =========================================================================
    svg.arrow([(cx, 1246), (cx, 1189)], color_key="rose", width=2.2)
    svg.text(cx + 12, 1228, "stack[0..3] [4,T,2304] BF16", size=9.6, mono=True, fill=C_ROSE_DARK, anchor="start")
    svg.rect(1445, 1246, 590, 866, fill="#FFF9FB", stroke=C_ROSE_DARK, stroke_width=2.4, rx=14, dash="10,6", layer="panels")
    svg.text(1465, 1272, "Looped Core · 12L × 3 Passes = 36 Visits", size=16.5, weight="800", fill=C_ROSE_DARK, anchor="start")
    svg.text(2015, 1272, "L6–L17 (2 Blocks)", size=13.0, weight="700", fill=C_ROSE_DARK, anchor="end")

    # DSpark Target Tap inside Core
    svg.box(
        cx,
        1318,
        460,
        42,
        "DSpark Target Taps @ V23 (L11·P1) & V41 (L17·P2)",
        sublabel="捕获该 visit 输入 partial block [T, 2304] (+ V5, Final V48)",
        fill=C_VIOLET_LIGHT,
        text_color=C_VIOLET_DARK,
        stroke=C_VIOLET,
        stroke_width=1.6,
        size=12.4,
        sub_size=10.5,
    )

    # Loop Pass end state & Bank extraction
    svg.box(
        cx - 18,
        1386,
        414,
        48,
        "Pass End: 产出 2 个 Core Block → Bank [2, T, 2304]",
        sublabel="Pass 0/1 结束后更新 Bank 并回滚残差栈；Pass 2 结束进入 Coda",
        fill="#FCE7F3",
        text_color=C_ROSE_DARK,
        stroke=C_ROSE_DARK,
        stroke_width=1.6,
        size=12.0,
        sub_size=10.2,
    )
    svg.arrow([(cx - 18, 1362), (cx - 18, 1341)], color_key="violet", head_end=False)
    svg.arrow([(cx - 18, 1440), (cx - 18, 1412)], color_key="indigo")

    # Inner single Core Layer box (shifted slightly left so loop-back rail fits cleanly on right!)
    lx_c = cx - 22
    svg.rect(1468, 1440, 480, 560, fill="#FFFFFF", stroke=C_ROSE, stroke_width=1.8, rx=12, dash="7,4")
    svg.text(1484, 1460, "Inkling2LoopDecoderLayer (每 pass 独立 KV & ConvState)", size=12.5, weight="700", fill=C_ROSE_DARK, anchor="start")

    svg.box(lx_c, 1502, 344, 36, "mlp_sconv (pass_p) + Residual → stack", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.2)
    svg.arrow([(lx_c, 1546), (lx_c, 1522)], color_key="blk")
    svg.text(lx_c + 12, 1534, "moe_out [T,2304] BF16", size=9.4, mono=True, fill=C_MUTED, anchor="start")

    svg.box(
        lx_c,
        1580,
        344,
        62,
        "MoE (128 Routed · Top-8 · NVFP4)",
        sublabel="Softcap SwiGLU (4/25) · γ Pre-W2 · 路由按 pass 捕获",
        fill="#FFFFFF",
        text_color=C_BLUE_DARK,
        stroke=C_BLUE_DARK,
        stroke_width=1.9,
        dash="6,4",
        size=13.5,
        sub_size=10.5,
    )
    svg.arrow([(lx_c, 1638), (lx_c, 1613)], color_key="blk")
    svg.text(lx_c + 12, 1626, "mlp_in [T,2304] BF16", size=9.4, mono=True, fill=C_MUTED, anchor="start")

    svg.box(
        lx_c,
        1666,
        396,
        48,
        "attn_sconv (pass_p) + AttnRes Mix",
        sublabel="[Pass 1/2] + MLP Message Controller (r=64) → mlp_norm",
        fill=C_ROSE,
        stroke=C_ROSE_DARK,
        size=12.4,
        sub_size=10.4,
    )
    svg.arrow([(lx_c, 1718), (lx_c, 1692)], color_key="blk")
    svg.text(lx_c + 12, 1705, "attn_partial [T,2304] BF16", size=9.4, mono=True, fill=C_MUTED, anchor="start")

    svg.rect(lx_c - 204, 1720, 408, 108, fill=C_ORANGE_LIGHT, stroke=C_ORANGE_DARK, stroke_width=2.0, rx=10, dash="7,4")
    svg.text(lx_c, 1746, "Rel-Bias GQA Attention (Pass 0 / 1 / 2)", size=14.6, weight="700", fill=C_ORANGE_DARK)
    svg.text(lx_c, 1774, "L6–10, L12–16: SWA-1024 · L11, L17: Full Global", size=11.2, weight="600", fill=C_ORANGE_DARK)
    svg.text(lx_c, 1802, "每 pass 独立 KV Cache & ConvState · P1/2 Local 也拆 Q/K/V", size=10.8, weight="700", fill="#9A3412")

    svg.arrow([(lx_c, 1854), (lx_c, 1830)], color_key="blk")
    svg.text(lx_c + 12, 1842, "attn_inputs [3,T,2304] BF16", size=9.4, mono=True, fill=C_MUTED, anchor="start")

    svg.box(
        lx_c,
        1884,
        396,
        52,
        "Loop Message Blend (slice 0..3: attn, k, v)",
        sublabel="Pass 1/2: (1−tanh(f))·dest + tanh(g)·msg(Bank) → attn_norm",
        fill=C_ROSE_DARK,
        stroke="#881337",
        size=12.2,
        sub_size=10.2,
    )
    svg.arrow([(lx_c, 1938), (lx_c, 1912)], color_key="indigo")
    svg.text(lx_c + 12, 1925, "dest [1|3,T,2304] FP32", size=9.4, mono=True, fill=C_INDIGO_DARK, anchor="start")

    svg.box(lx_c, 1962, 344, 38, "Block AttnRes Mix (FP32 dest)", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.4)

    # Loop-back feedback rail on RIGHT side inside Core panel (x=1992)
    svg.arrow(
        [(1925, 1386), (1992, 1386), (1992, 2058), (lx_c + 188, 2058)],
        color_key="rose",
        width=2.4,
        dash="7,4",
    )
    svg.badge(1992, 1720, "×3 Pass", fill=C_ROSE_DARK, w=58, h=22, size=10.2)

    # Bottom pass restart bar inside Core panel
    svg.box(
        lx_c,
        2058,
        372,
        54,
        "Pass 1 & 2 入口: 恢复 Prelude 快照 + 注入 Bank",
        sublabel="重用 prelude_dests (FP32) · 不叠加前 pass 残差流，仅借 Bank 通信",
        fill="#EEF2FF",
        text_color=C_INDIGO_DARK,
        stroke=C_INDIGO_DARK,
        stroke_width=1.6,
        size=12.0,
        sub_size=10.0,
    )
    svg.arrow([(lx_c, 2031), (lx_c, 1983)], color_key="indigo")

    # =========================================================================
    # Prelude Snapshot Divider (y=2134..2192)
    # =========================================================================
    svg.arrow([(lx_c, 2136), (lx_c, 2087)], color_key="indigo", width=2.2)
    svg.box(
        cx,
        2164,
        590,
        56,
        "Prelude 状态快照点 (L5 → L6 · 保存 prelude_blocks & prelude_partial)",
        sublabel="Core 的 Pass 0 / Pass 1 / Pass 2 均从此处同一 AttnRes 状态起步 · [T] DSpark Tap @ V5 (L5)",
        fill="#EEF2FF",
        text_color=C_INDIGO_DARK,
        stroke=C_INDIGO_DARK,
        stroke_width=2.0,
        dash="6,4",
        size=13.0,
        sub_size=10.5,
        rx=10,
    )
    svg.arrow([(cx, 2224), (cx, 2194)], color_key="indigo", width=2.2)

    # =========================================================================
    # Prelude Block: 6x (L0..L5, Pass 0, Block 1)  y=2224..2634
    # =========================================================================
    svg.rect(1445, 2224, 590, 410, fill="#FFFDF7", stroke=C_ORANGE_DARK, stroke_width=2.2, rx=14, dash="10,6", layer="panels")
    svg.text(1465, 2248, "Prelude · 6× (L0–L5 · Pass 0 · Block 1)", size=16.5, weight="800", fill=C_ORANGE_DARK, anchor="start")
    svg.text(2015, 2248, "5 SWA + 1 Full", size=12.8, weight="700", fill=C_ORANGE_DARK, anchor="end")

    svg.box(cx, 2292, 336, 36, "mlp_sconv (W=4) + Residual → stack[1]", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.4)
    svg.arrow([(cx, 2338), (cx, 2312)], color_key="blk")
    svg.text(cx + 12, 2325, "moe_out [T,2304] BF16", size=9.6, mono=True, fill=C_MUTED, anchor="start")
    svg.box(cx, 2366, 336, 52, "MoE (128 Routed · Top-8 · NVFP4)", sublabel="Softcap SwiGLU (4/25) · γ Pre-W2", fill="#FFFFFF", text_color=C_BLUE_DARK, stroke=C_BLUE_DARK, stroke_width=1.8, dash="6,4", size=13.8, sub_size=10.8)
    svg.arrow([(cx, 2418), (cx, 2394)], color_key="blk")
    svg.text(cx + 12, 2406, "mlp_in [T,2304] BF16", size=9.6, mono=True, fill=C_MUTED, anchor="start")
    svg.box(cx, 2440, 356, 36, "attn_sconv (W=4) + AttnRes → mlp_norm", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.2)
    svg.arrow([(cx, 2486), (cx, 2460)], color_key="blk")
    svg.text(cx + 12, 2473, "attn_partial [T,2304] BF16", size=9.6, mono=True, fill=C_MUTED, anchor="start")
    svg.box(
        cx,
        2516,
        372,
        54,
        "Rel-Bias GQA Attention (24Q:8KV)",
        sublabel="L0–4: SWA-1024 (Static SConv) · L5: Full Global (Dyn SConv)",
        fill=C_ORANGE_LIGHT,
        text_color=C_ORANGE_DARK,
        stroke=C_ORANGE_DARK,
        stroke_width=1.8,
        dash="6,4",
        size=13.5,
        sub_size=10.6,
    )
    svg.arrow([(cx, 2568), (cx, 2545)], color_key="blk")
    svg.text(cx + 12, 2557, "inputs [1|3,T,2304] BF16", size=9.6, mono=True, fill=C_MUTED, anchor="start")
    svg.box(cx, 2590, 344, 38, "L0: attn_norm(stack[0]) / L1–5: AttnRes → norm", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.0)

    # =========================================================================
    # Bottom Inputs (y=2656..2922)
    # =========================================================================
    svg.arrow([(cx, 2668), (cx, 2611)], color_key="indigo")
    svg.text(cx + 12, 2650, "stack[0] [T,2304] BF16", size=9.6, mono=True, fill=C_INDIGO_DARK, anchor="start")
    svg.box(cx, 2690, 344, 42, "embed_norm (RMSNorm) → stack[0]", sublabel="Block 0 初始残差块 [T, 2304] (BF16)", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=13.0, sub_size=10.6)
    svg.arrow([(cx, 2738), (cx, 2713)], color_key="blk")

    svg.box(cx, 2764, 344, 48, "VocabParallelEmbedding (embed_tokens)", sublabel="vocab 201,024 × 2304 (+ 视觉 Span 覆写)", fill=C_BLUE, stroke=C_BLUE_DARK, size=13.4, sub_size=10.6)
    svg.arrow([(cx, 2818), (cx, 2790)], color_key="blk")

    svg.box(cx, 2844, 290, 44, "Inkling2 Renderer & Tokenizer", fill=C_BLUE, stroke=C_BLUE_DARK, size=13.8)
    svg.text(cx + 98, 2804, "input_ids [T] INT64", size=10.2, mono=True, fill=C_MUTED)
    svg.text(cx + 108, 2726, "embeds [T,2304] BF16", size=10.2, mono=True, fill=C_MUTED)
    svg.arrow([(cx, 2892), (cx, 2868)], color_key="blk")
    svg.text(cx, 2908, "Text + Image Input (max_length = 1M · Vocab 200,058)", size=13.8, weight="700", fill=C_INK)

    # Vision -> Embedding connector cleanly routed in center gutter
    svg.arrow([(1279, 2456), (1356, 2456), (1356, 2764), (1566, 2764)], color_key="sky", width=2.2)
    svg.text(1460, 2744, "embeds [N_img,2304]\nBF16", size=10.4, mono=True, weight="700", fill=C_SKY_DARK)

    # =========================================================================
    # Clean Dashed Zoom-out Connectors (Center Spine -> Left & Right Panels)
    # =========================================================================
    # MoE (Coda) -> Left L2 MoE Layer
    svg.zoom_line(1568, 895, 1310, 876, color=C_BLUE_DARK)
    svg.zoom_line(1568, 957, 1310, 1216, color=C_BLUE_DARK)

    # AttnRes (Coda/Core) -> Left L3 Block AttnRes
    svg.zoom_line(1562, 1168, 1310, 1246, color=C_INDIGO_DARK)
    svg.zoom_line(1546, 1502, 1310, 1702, color=C_INDIGO_DARK)

    # Loop Controller (Core) -> Left L4 Loop Controller
    svg.zoom_line(1520, 1884, 1310, 1732, color=C_ROSE_DARK)
    svg.zoom_line(1532, 2058, 1310, 2312, color=C_ROSE_DARK)

    # DSpark top box -> Right R1 DSpark
    svg.zoom_line(1927, 316, 2170, 306, color=C_VIOLET_DARK)
    svg.zoom_line(1927, 408, 2170, 886, color=C_VIOLET_DARK)
    # DSpark Tap arrow from V48 Final Norm + Core Taps -> Right R1
    svg.arrow([(1898, 632), (2130, 632), (2130, 766), (2214, 766)], color_key="violet", width=2.0)
    svg.arrow([(1970, 1318), (2130, 1318), (2130, 766)], color_key="violet", width=2.0, head_end=False)

    # Attention (Core / Prelude) -> Right R3 Attention
    svg.zoom_line(1922, 1720, 2170, 1506, color=C_ORANGE_DARK)
    svg.zoom_line(1926, 2516, 2170, 2266, color=C_ORANGE_DARK)


def draw_right_column(svg: SVGBuilder) -> None:
    # =========================================================================
    # R1: DSpark Speculative Decoding (mtp.0-2, 0.32B, block_size=8)  (x=2170..3550, y=306..886)
    # =========================================================================
    svg.panel(2170, 306, 1380, 580, "DSpark Speculative Decoding (mtp.0–2 · 0.32B)", color=C_VIOLET_DARK, subtitle="3L Dense (SWA/Full/SWA) · block=8 (n_spec=7) · Recurrent Markov")

    # Left sub-column (x=2196..2566): Target Feature Mixing (DFlare) & Context KV
    svg.rect(2196, 354, 368, 510, fill=C_VIOLET_LIGHT, stroke=C_VIOLET, stroke_width=1.4, rx=10, dash="6,4")
    svg.text(2212, 374, "① 目标特征混合 (DFlare) & 上下文 KV", size=13.2, weight="700", fill=C_VIOLET_DARK, anchor="start")

    tx = 2380
    svg.box(tx, 766, 326, 56, "hidden_states [T, 4×2304] BF16", sublabel="V5(L5·P0), V23(L11·P1), V41(L17·P2), V48(Final)", fill="#EDE9FE", text_color=C_VIOLET_DARK, stroke=C_VIOLET_DARK, size=12.0, sub_size=9.8)
    svg.arrow([(tx, 738), (tx, 704)], color_key="violet")

    svg.box(tx, 672, 326, 56, "mix_rmsnorm (fuse_alpha [4,4] FP32)", sublabel="softmax(fuse_weight) + dflare_norm → ctx [T,2304] BF16", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=11.8, sub_size=9.8)
    svg.arrow([(tx, 644), (tx, 610)], color_key="violet")
    svg.text(tx + 88, 626, "ctx [T,2304] BF16", size=10.0, mono=True, fill=C_MUTED)

    svg.trap(tx, 582, 294, 232, 48, "kv_proj_ctx + k_norm_ctx (BF16)", sublabel="[2048,2304] + NeoX RoPE (FP32 table)", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=12.0, sub_size=10.0)
    svg.arrow([(tx, 558), (tx, 526)], color_key="violet")
    svg.text(tx + 96, 541, "k,v [T,8,128] BF16", size=10.0, mono=True, fill=C_MUTED)

    svg.rect(tx - 162, 424, 324, 96, fill="#FFFFFF", stroke=C_VIOLET_DARK, stroke_width=1.6, rx=10)
    svg.text(tx, 446, "Store Context KV → mtp.0 / 1 / 2", size=13.0, weight="700", fill=C_VIOLET_DARK)
    svg.text(tx, 472, "MTP0/2: SWA-1024 · MTP1: Full Global", size=11.0, weight="600", fill=C_INK)
    svg.text(tx, 498, "草稿 KV 强制保持 BF16 (非目标 FP8 尺度)", size=11.0, weight="700", fill=C_RED_DARK)

    # Arrow from Context KV into Draft Attention
    svg.arrow([(2542, 472), (2588, 472), (2588, 598), (2632, 598)], color_key="violet", width=2.2)

    # Also route f_rnn (row -1) cleanly along bottom of R1 to Markov Head!
    svg.text_lines(
        2210,
        808,
        [
            "• fuse_alpha[-1] + markov.dflare_norm",
            "  对末尾已接受 token 产出 f_rnn [B, 2304]",
        ],
        size=11.0,
        line_h=18.5,
        mono=True,
        fill=C_MUTED,
    )

    # Middle sub-column (x=2612..3008): 3x DSpark Draft Backbone
    dx = 2810
    svg.box(dx, 832, 372, 46, "Draft Block: [anchor, mask×7] (8 tokens)", sublabel="anchor 共享 embed_norm(embed) + 7 个 mask_embed", fill="#EDE9FE", text_color=C_VIOLET_DARK, stroke=C_VIOLET_DARK, size=12.4, sub_size=10.2)
    svg.arrow([(dx, 809), (dx, 782)], color_key="blk")

    svg.box(dx, 758, 344, 40, "Shared Embedding + embed_norm", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.8)
    svg.arrow([(dx, 738), (dx, 712)], color_key="indigo")

    svg.rect(2612, 422, 396, 288, fill="#FFFFFF", stroke=C_VIOLET_DARK, stroke_width=2.0, rx=12, dash="8,5")
    svg.text(2628, 444, "3× Inkling2DraftLayer (Dense · FlashInfer RMS)", size=13.5, weight="700", fill=C_VIOLET_DARK, anchor="start")

    svg.box(dx, 666, 348, 38, "input_layernorm (FlashInfer RMSNorm)", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.2)
    svg.arrow([(dx, 647), (dx, 626)], color_key="blk")
    svg.box(dx, 598, 356, 50, "Bidirectional Block Attn (24Q:8KV)", sublabel="qk_norm_rope_ · Context KV + Block-8 双向注意力", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=12.6, sub_size=10.2)
    svg.arrow([(dx, 573), (dx, 552)], color_key="blk")
    svg.box(dx, 524, 356, 48, "Dense SwiGLU MLP (2304→9216→2304)", sublabel="MNNVL 融合 all_reduce_add_rmsnorm", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.4, sub_size=10.4)
    svg.arrow([(dx, 500), (dx, 478)], color_key="blk")
    svg.box(dx, 466, 260, 24, "residual += AllReduce(mlp)", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=11.0)

    svg.arrow([(dx, 422), (dx, 400)], color_key="indigo")
    svg.box(dx, 376, 360, 42, "all_reduce_add_rmsnorm (final norm)", sublabel="h_draft [7, 2304] (取 7 个 mask 位置)", fill=C_VIOLET_DARK, stroke="#4C1D95", size=12.4, sub_size=10.6)

    # Right sub-column (x=3056..3528): Shared LM-Head + Recurrent Markov Head
    svg.arrow([(2990, 376), (3056, 376)], color_key="violet")
    svg.arrow([(3030, 376), (3030, 514), (3083, 514)], color_key="violet")

    svg.box(3292, 376, 444, 48, "Shared LM-Head (2304 → 201,024 · BF16 GEMM)", sublabel="并行输出 TP-local base_logits [7, V/TP]", fill=C_BLUE, stroke=C_BLUE_DARK, size=13.0, sub_size=10.8)

    # Recurrent Markov Head box (y=446..864)
    svg.rect(3066, 446, 458, 418, fill="#ECFDF5", stroke="#059669", stroke_width=1.8, rx=10)
    svg.text(3082, 466, "② Recurrent Markov Head (rnn_hidden · rank = 256)", size=13.0, weight="700", fill="#065F46", anchor="start")

    svg.box(3295, 514, 420, 46, "预计算静态 RNN 上下文 (rnn_proj · BF16→FP32)", sublabel="context [7, B, 768] FP32 = rnn_bias + [h_draft, f_rnn]·W_ctxᵀ", fill="#D1FAE5", text_color="#065F46", stroke="#059669", size=11.6, sub_size=9.8)
    svg.arrow([(3295, 537), (3295, 566)], color_key="emerald")

    # Step loop box (y=568..848)
    svg.rect(3084, 568, 422, 280, fill="#FFFFFF", stroke="#047857", stroke_width=1.5, rx=9, dash="6,4")
    svg.text(3100, 588, "串行采样循环 step i = 0..6 (state [B,256] BF16, prev [B] I64)", size=11.4, weight="700", fill="#065F46", anchor="start")

    svg.box(3188, 634, 184, 44, "prev → markov_w1", sublabel="[201024,256] → [B,256] BF16", fill=C_EMERALD, stroke="#047857", size=11.4, sub_size=9.6)
    svg.box(3394, 634, 184, 44, "Concat [state, emb]", sublabel="[B,512] BF16 → raw [B,768] FP32", fill="#059669", stroke="#065F46", size=11.2, sub_size=9.4)
    svg.arrow([(3280, 634), (3300, 634)], color_key="emerald")

    svg.arrow([(3394, 656), (3394, 680)], color_key="emerald")
    svg.box(3295, 706, 392, 46, "markov_gate (类 GRU 门控 · BF16 对齐)", sublabel="state [B,256] BF16  |  latent [B,256] BF16 = tanh(o)", fill="#059669", stroke="#065F46", size=11.8, sub_size=10.0)

    svg.arrow([(3204, 729), (3204, 764)], color_key="emerald")
    svg.box(3204, 790, 214, 46, "fold_weight [V/TP,256] BF16", sublabel="FP64 预折叠 → bias [B,V/TP] BF16", fill=C_TEAL_DARK, stroke="#115E59", size=11.0, sub_size=9.4)

    # Clean non-crossing merge: Folded Head -> (+) <- Base Logits (from top at x=3362) -> Softcap30!
    svg.arrow([(3311, 790), (3346, 790)], color_key="emerald")
    svg.circle_op(3362, 790, 14, "plus", fill="#059669", stroke="#065F46")
    # Route base_logits cleanly along far-right gutter x=3515 -> left at y=748 -> straight into top of (+)
    svg.arrow([(3514, 400), (3514, 748), (3362, 748), (3362, 774)], color_key="blue", width=1.8)
    svg.arrow([(3376, 790), (3398, 790)], color_key="emerald")
    svg.box(3448, 790, 96, 44, "Softcap30", sublabel="AllGather BF16", fill=C_BLUE_DARK, stroke="#1E3A8A", size=11.0, sub_size=9.2)

    svg.text(3295, 833, "logits [B,200058] BF16 → Sample → draft_tokens[:,i] INT64", size=9.8, mono=True, weight="700", fill="#065F46")

    # =========================================================================
    # R2: Attention Prologue (Q/R Clip, Sheared Rel-Bias, K/V ShortConv)  (x=2170..3550, y=916..1476)
    # =========================================================================
    svg.panel(2170, 916, 1380, 560, "Attention Prologue (attention_prologue · Q/R Clip + Rel-Bias + K/V ShortConv)", color=C_GREEN_DARK, subtitle="1~2 个 Triton Launch · 无常规 RoPE · 写 KV & ConvState")

    # Left half: Q & R Clip + Sheared Relative Logits (x=2194..2844, y=962..1456)
    svg.rect(2194, 962, 650, 494, fill=C_GREEN_LIGHT, stroke=C_GREEN_DARK, stroke_width=1.5, rx=10)
    svg.text(2210, 982, "① Q / R L2-Clip + Log-Scaling τ + 剪切相对位置偏置 (qr_clip_rel_tokens)", size=13.0, weight="700", fill=C_GREEN_DARK, anchor="start")

    qx = 2350
    rx_p = 2666

    svg.text(qx, 1438, "q [T,24,128] BF16", size=11.4, mono=True, fill=C_INK)
    svg.arrow([(qx, 1424), (qx, 1396)], color_key="green")
    svg.box(qx, 1372, 240, 42, "q × q_scale [24,128] BF16", sublabel="FP32 L2-Clip ≤ 16√2 (22.627)", fill=C_GREEN, stroke=C_GREEN_DARK, size=11.8, sub_size=10.0)
    svg.arrow([(qx, 1351), (qx, 1312)], color_key="green")
    svg.box(qx, 1286, 240, 46, "[Full] × tau [T] FP32", sublabel="1 + 0.1·ln(max((pos+1)/8192, 1))", fill=C_GREEN_DARK, stroke="#365314", size=11.8, sub_size=9.8)
    svg.arrow([(qx, 1263), (qx, 1134)], color_key="green")
    svg.box(qx, 1106, 240, 48, "clipped_q [T,24,128] BF16", sublabel="送入 FA4 / tcgen05 / Triton Attn", fill="#FFFFFF", text_color=C_GREEN_DARK, stroke=C_GREEN_DARK, stroke_width=1.8, size=12.0, sub_size=10.0)

    svg.text(rx_p, 1438, "r [T,24,16] BF16", size=11.4, mono=True, fill=C_INK)
    svg.arrow([(rx_p, 1424), (rx_p, 1396)], color_key="green")
    svg.box(rx_p, 1372, 252, 42, "r × r_scale [24,16] BF16", sublabel="FP32 L2-Clip ≤ 8.0", fill=C_GREEN, stroke=C_GREEN_DARK, size=11.8, sub_size=10.0)
    svg.arrow([(rx_p, 1351), (rx_p, 1312)], color_key="green")
    svg.box(rx_p, 1286, 252, 46, "[Full] × tau [T] FP32", sublabel="与 Q 共享同一 FP32 tau [T]", fill=C_GREEN_DARK, stroke="#365314", size=11.8, sub_size=9.8)
    svg.arrow([(rx_p, 1263), (rx_p, 1226)], color_key="green")

    svg.trap(rx_p, 1198, 260, 304, 52, "r @ rel_proj_shifted + mask", sublabel="[8,17,1536] BF16 · 内置因果/窗口 -inf", fill=C_TEAL_DARK, stroke="#115E59", size=11.8, sub_size=9.8)
    svg.arrow([(rx_p, 1172), (rx_p, 1134)], color_key="teal")
    svg.box(rx_p, 1106, 304, 48, "rel_logits [T+128,24,1280] BF16", sublabel="128-row 剪切偏置 (sheared_bias) · extent=1024", fill="#FFFFFF", text_color=C_TEAL_DARK, stroke=C_TEAL_DARK, stroke_width=1.8, size=11.6, sub_size=9.6)

    svg.rect(2214, 1006, 610, 62, fill="#FFFFFF", stroke=C_GREEN, stroke_width=1.2, rx=8)
    svg.text_lines(
        2228,
        1014,
        [
            "• 当 T < 2048 时，Q/R 与 K/V ShortConv 融合在单个 _attn_prologue_kernel 中启动；",
            "• 当 T ≥ 2048 (Prefill) 时拆出独立 _qr_rel_kernel (8 tok/CTA) 与 K/V 卷积 PDL 并行！",
        ],
        size=11.3,
        line_h=22,
        fill=C_INK,
    )

    # Right half: K & V ShortConv + Clip/Norm + KV Write (x=2868..3528, y=962..1456)
    svg.rect(2868, 962, 660, 494, fill="#FFF8EB", stroke=C_ORANGE_DARK, stroke_width=1.5, rx=10)
    svg.text(2884, 982, "② K / V 短卷积 (W=4) + 后归一化 + 写入 KV Cache (_kv_conv_tile)", size=13.0, weight="700", fill=C_ORANGE_DARK, anchor="start")

    kx = 3044
    vx_kv = 3354

    svg.box(3198, 1424, 540, 40, "k, v [T,1024] BF16 → 写入 conv_state.kv_cache [blk,8,4,1024] BF16", fill="#FFE4E6", text_color=C_RED_DARK, stroke=C_RED, size=11.2)
    svg.arrow([(3198, 1404), (3198, 1384)], color_key="orange", head_end=False)
    svg.arrow([(3198, 1384), (kx, 1384), (kx, 1368)], color_key="orange")
    svg.arrow([(3198, 1384), (vx_kv, 1384), (vx_kv, 1368)], color_key="orange")

    # Local vs Full SConv boxes
    svg.box(kx, 1330, 294, 72, "Local (20L): Static SConv (BF16 W)", sublabel="w [1024,4] · y = (∑ w_k·x_{t−3+k}+x_t)/√5\nFP32 累加 → BF16 [T,8,128]", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=11.6, sub_size=9.6)
    svg.box(vx_kv, 1330, 302, 72, "Full (4L): Dynamic SConv (BF16 W)", sublabel="static_w [4,1024] + dyn [T,8,4] BF16\nFP32 累加 / √9 → BF16 [T,8,128]", fill=C_ORANGE_DARK, stroke="#9A3412", size=11.6, sub_size=9.6)

    svg.arrow([(kx, 1294), (kx, 1252)], color_key="orange")
    svg.arrow([(vx_kv, 1294), (vx_kv, 1252)], color_key="orange")

    # Post-conv K clip & V RMSNorm
    svg.box(kx, 1222, 272, 54, "K: Per-Head L2-Clip (FP32)", sublabel="‖k‖₂ ≤ 22.627 → [T,8,128] BF16/FP8", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.0, sub_size=10.0)
    svg.box(vx_kv, 1222, 272, 54, "V: Weightless RMSNorm (FP32)", sublabel="v/√(mean(v²)+1e-6) → [T,8,128] BF16/FP8", fill=C_BLUE, stroke=C_BLUE_DARK, size=11.8, sub_size=9.8)

    svg.arrow([(kx, 1195), (kx, 1156)], color_key="red")
    svg.arrow([(vx_kv, 1195), (vx_kv, 1156)], color_key="red")

    # Write Paged KV Cache
    svg.box(3198, 1126, 574, 56, "写入 key_cache / value_cache [num_blk, blk_sz, 8, 128]", sublabel="BF16 (全平台) · Unit-Scale FP8 E4M3 (SM120/SM8x, 裁剪后天然有界) · FP16 (SM120)", fill=C_RED, stroke=C_RED_DARK, size=11.8, sub_size=9.8)
    svg.kv_slots(3198, 1068, bar_w=14, bar_h=30, left_n=4, right_n=4)
    svg.text(3198, 1032, "每层每个 loop pass 各自拥有独立的 KV Cache 与 ConvState (48 份独立状态)", size=11.4, weight="700", fill=C_RED_DARK)

    # =========================================================================
    # R3: Relative-Bias GQA Attention (Inkling2Attention)  (x=2170..3550, y=1506..2266)
    # =========================================================================
    svg.panel(2170, 1506, 1380, 760, "Relative-Bias GQA Attention (Inkling2Attention)", color=C_ORANGE_DARK, subtitle="24Q : 8KV (3:1) · 单层仅用 Local SWA 或 Full Global 其一 · 混合分流")

    # Left specs card (y=1544..1696, cleanly 18px above Attention Core at y=1714!)
    svg.rect(2192, 1544, 342, 152, fill=C_ORANGE_LIGHT, stroke=C_ORANGE, stroke_width=1.3, rx=9)
    svg.text_lines(
        2202,
        1551,
        [
            "hidden=2304 | head_dim=128 | 24Q:8KV",
            "d_rel=16 | rel_extent=1024 | W_conv=4",
            "qk_clip=22.63 | rel_clip=8.0 | τ_floor=8192",
            "Local (40V): S_kv ≤ 1024 (Static SConv)",
            "Full  (8V) : S_kv ≤ 1M   (Dyn SConv + τ)",
            "KV Cache: BF16 (32KiB/tok) | FP8 (16KiB)",
            "scale=1/√128 · SM100:FA4/tcgen05",
            "SM90/120/8x: Triton rel_attention",
        ],
        size=10.4,
        line_h=17.4,
        mono=True,
        fill=C_INK,
    )

    # Top output path (wo_ud + output[T, 3072] merge + Prefill-only gate_sink)
    ox = 2900
    svg.arrow([(ox, 1540), (ox, 1512)], color_key="blk")
    svg.text(ox - 12, 1525, "attn_partial [T,2304] BF16 (TP)", size=10.6, mono=True, fill=C_INK, anchor="end")

    svg.trap(ox, 1562, 324, 256, 42, "RowParallelLinear (wo_ud.weight)", sublabel="[2304,3072] BF16 (reduce=False · +LoRA)", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=12.2, sub_size=9.8)

    # Clean merge bus into wo_ud: output[:T_dec] (from Decode) + output[T_dec:] (from Prefill gate_sink) -> [T, 3072]
    svg.arrow([(ox, 1602), (ox, 1585)], color_key="blk")
    svg.text(ox + 12, 1592, "output [T, 3072] BF16", size=10.6, mono=True, weight="700", fill=C_INK, anchor="start")
    # Horizontal merge bus at y=1602 connecting x=2676 (Decode direct) and x=3164 (Prefill gate_sink)
    svg.arrow([(2676, 1602), (3164, 1602)], color_key="blk", head_end=False)

    # Left Decode direct output (bypasses gate_sink because gate/sink is fused inside rel_decode_attention!)
    svg.arrow([(2676, 1714), (2676, 1680)], color_key="orange", width=2.0)
    svg.arrow([(2676, 1634), (2676, 1602)], color_key="orange", width=2.0, head_end=False)
    svg.box(2676, 1656, 232, 44, "output[:T_dec] (已融合 Gate/Sink)", sublabel="[T_dec, 3072] BF16 · 直连 wo_ud", fill="#FFF8EB", text_color="#9A3412", stroke=C_ORANGE_DARK, size=11.0, sub_size=9.8)

    # Right Prefill gate_sink (only runs on trailing T_pre tokens!)
    px_gs = 3164
    svg.box(
        px_gs,
        1656,
        372,
        52,
        "Fused Gate & Sink (gate_sink · 仅 Prefill)",
        sublabel="Y = out ⊙ σ(gate) ⊙ σ(LSE − sink) → [T_pre, 3072] BF16",
        fill=C_ORANGE_DARK,
        stroke="#9A3412",
        size=11.8,
        sub_size=9.8,
    )
    svg.arrow([(px_gs, 1630), (px_gs, 1602)], color_key="blk", head_end=False)
    svg.arrow([(px_gs, 1714), (px_gs, 1684)], color_key="blk")
    svg.text(px_gs - 12, 1699, "out [T_pre,24,128] FP32 + lse [24,T_pre] FP32", size=9.8, mono=True, fill=C_INK, anchor="end")

    # Attention Core bar (Split Decode/Verify [0:T_dec] vs Prefill [T_dec:T])
    svg.rect(2204, 1714, 1320, 84, fill=C_ORANGE, stroke=C_ORANGE_DARK, stroke_width=2.0, rx=10)
    svg.text(2864, 1736, "Relative-Bias Paged GQA Attention Core  ·  softmax((Q·Kᵀ)/√128 + sheared_bias) · V", size=14.2, weight="800", fill="#FFFFFF")
    svg.box(2540, 1770, 628, 36, "Leading Decode/Verify [0 : T_dec] → rel_decode_attention (Split-KV + 融合 Gate/Sink)", fill="#FFF8EB", text_color="#9A3412", stroke="#9A3412", size=11.2)
    svg.box(3196, 1770, 620, 36, "Trailing Prefill [T_dec : T] → tml_fa4 (SM100) / Triton rel_attention (SM90/120)", fill="#FFF8EB", text_color="#9A3412", stroke="#9A3412", size=11.2)

    # =========================================================================
    # Bottom Inputs + qkvr + 5 Exact Tensor Channels (K, V, Q, R, Gate/Sink)
    # =========================================================================
    # Input arrow into qkvr bottom (y=2262 -> 2236)
    svg.arrow([(2864, 2262), (2864, 2237)], color_key="blk", width=2.0)
    svg.text(2878, 2251, "输入: Local P0 为 x_q [T,2304] | Full/Loop P1–2 为 (x_q,x_k,x_v): 3×[T,2304] BF16", size=10.2, mono=True, weight="700", fill=C_INK, anchor="start")

    # Full-layer dynamic taps side feed from x_k, x_v into K/V ShortConv (line at y=2258, label cleanly above at y=2246!)
    svg.arrow([(2864, 2258), (2188, 2258), (2188, 2096), (2214, 2096)], color_key="green", dash="5,4", width=1.6)
    svg.text(2216, 2246, "[Full] x_k,x_v [T,2304] → k/v_dynamic [T,8,4] BF16", size=9.4, mono=True, weight="600", fill=C_GREEN_DARK, anchor="start")

    # qkvr box
    svg.box(
        2864,
        2212,
        1252,
        46,
        "qkvr MergedColumnParallelLinear  (Local P0: 单 GEMM · Full / Loop P1–2: 3 GEMM / SM120 qkv_bmm · +LoRA)",
        sublabel="切片输出 6 路 BF16:  k [T,1024]  |  v [T,1024]  |  q [T,3072]  |  r [T,384]  |  gate [T,3072]  |  sinks [T,24]",
        fill=C_ORANGE,
        stroke=C_ORANGE_DARK,
        size=12.0,
        sub_size=10.4,
    )

    # 5 clean column x-positions
    cx_k = 2334
    cx_v = 2612
    cx_q = 2906
    cx_r = 3172
    cx_gs = 3428

    # ---- Channel 1 (K) & Channel 2 (V): Separate K and V transforms + Paged Key/Value Cache ----
    svg.arrow([(cx_k, 2189), (cx_k, 2124)], color_key="blk")
    svg.text(cx_k + 54, 2158, "k [T,1024]\nBF16", size=9.8, mono=True, fill=C_INK)

    svg.arrow([(cx_v, 2189), (cx_v, 2124)], color_key="blk")
    svg.text(cx_v + 54, 2158, "v [T,1024]\nBF16", size=9.8, mono=True, fill=C_INK)

    svg.box(cx_k, 2096, 236, 52, "K ShortConv (W=4) + L2-Clip", sublabel="Static(Local)/Dyn(Full) · ‖k‖₂≤22.63", fill=C_GREEN, stroke=C_GREEN_DARK, size=11.6, sub_size=9.8)
    svg.box(cx_v, 2096, 236, 52, "V ShortConv (W=4) + RMSNorm", sublabel="Static(Local)/Dyn(Full) · 无 γ 归一化", fill=C_BLUE, stroke=C_BLUE_DARK, size=11.4, sub_size=9.8)

    svg.arrow([(cx_k, 2070), (cx_k, 2022)], color_key="red")
    svg.text(cx_k + 66, 2046, "k_new [T,8,128]\nBF16 / FP8", size=9.6, mono=True, fill=C_RED_DARK)

    svg.arrow([(cx_v, 2070), (cx_v, 2022)], color_key="red")
    svg.text(cx_v + 66, 2046, "v_new [T,8,128]\nBF16 / FP8", size=9.6, mono=True, fill=C_RED_DARK)

    # Paged Key Cache & Value Cache (EXPLICITLY same layer's K & V, NOT dual Local+Full!)
    svg.box(cx_k, 1990, 232, 58, "key_cache (Paged)", sublabel="[blk,B_kv,8,128] BF16/FP8\n写当前 slot · 读历史全/窗 Key", fill=C_RED, stroke=C_RED_DARK, size=12.0, sub_size=9.6)
    svg.kv_slots(cx_k, 1932, bar_w=11, bar_h=26, left_n=2, right_n=2)
    svg.arrow([(cx_k, 1961), (cx_k, 1947)], color_key="red", head_end=False)
    svg.arrow([(cx_k, 1918), (cx_k, 1800)], color_key="red", width=2.0)
    svg.text(cx_k - 60, 1844, "K [S_kv,8,128]\nBF16 / FP8", size=9.4, mono=True, weight="700", fill=C_RED_DARK)

    svg.box(cx_v, 1990, 232, 58, "value_cache (Paged)", sublabel="[blk,B_kv,8,128] BF16/FP8\n写当前 slot · 读历史全/窗 Value", fill=C_RED_DARK, stroke="#7F1D1D", size=12.0, sub_size=9.6)
    svg.kv_slots(cx_v, 1932, bar_w=11, bar_h=26, left_n=2, right_n=2)
    svg.arrow([(cx_v, 1961), (cx_v, 1947)], color_key="red", head_end=False)
    svg.arrow([(cx_v, 1918), (cx_v, 1800)], color_key="red", width=2.0)
    svg.text(cx_v + 64, 1844, "V [S_kv,8,128]\nBF16 / FP8", size=9.4, mono=True, weight="700", fill=C_RED_DARK)

    # Explicit single-layer S_kv mode badge seated cleanly IN THE GAP between cx_k=2334 and cx_v=2612 (ZERO arrow crossing!)
    svg.box(
        (cx_k + cx_v) / 2,
        1876,
        246,
        42,
        "单层二选一 (Local OR Full)",
        sublabel="SWA ≤1024 (40V) | Global ≤1M (8V)",
        fill="#FEF2F2",
        text_color=C_RED_DARK,
        stroke=C_RED,
        stroke_width=1.4,
        size=10.2,
        sub_size=9.2,
        rx=7,
    )

    # ---- Channel 3 (Q) & Channel 4 (R): Prologue Box (title centered cleanly between cx_q & cx_r!) ----
    svg.rect(2772, 1964, 534, 166, fill=C_GREEN_LIGHT, stroke=C_GREEN_DARK, stroke_width=1.6, rx=10, dash="6,4")
    svg.text((cx_q + cx_r) / 2, 1982, "Prologue (qr_clip_rel_tokens)", size=11.4, weight="700", fill=C_GREEN_DARK)

    svg.arrow([(cx_q, 2189), (cx_q, 2106)], color_key="blk")
    svg.text(cx_q + 56, 2158, "q [T,3072]\nBF16", size=9.8, mono=True, fill=C_INK)
    svg.box(cx_q, 2056, 232, 92, "Q Scale + L2-Clip", sublabel="view [T,24,128] BF16\n× q_scale → clip(22.63)\n[Full] × tau [T] FP32", fill="#FFFFFF", text_color=C_GREEN_DARK, stroke=C_GREEN_DARK, size=11.6, sub_size=9.6)
    svg.arrow([(cx_q, 2010), (cx_q, 1800)], color_key="green", width=2.0)
    svg.text(cx_q - 58, 1894, "clipped_q\n[T,24,128]\nBF16", size=9.4, mono=True, weight="700", fill=C_GREEN_DARK)

    svg.arrow([(cx_r, 2189), (cx_r, 2106)], color_key="blk")
    svg.text(cx_r + 52, 2158, "r [T,384]\nBF16", size=9.8, mono=True, fill=C_INK)
    svg.box(cx_r, 2056, 242, 92, "R Clip + Rel-Bias Proj", sublabel="view [T,24,16] · clip(8.0) [×τ]\n@ rel_proj_shifted [8,17,1536]\n→ 128-row 剪切布局 + 掩码", fill="#FFFFFF", text_color=C_TEAL_DARK, stroke=C_TEAL_DARK, size=11.4, sub_size=9.4)
    svg.arrow([(cx_r, 2010), (cx_r, 1800)], color_key="teal", width=2.0)
    svg.text(cx_r + 74, 1894, "rel_logits\n[T+128,24,1280]\nBF16", size=9.4, mono=True, weight="700", fill=C_TEAL_DARK)

    # ---- Channel 5 (Gate & Sink): Explicitly forks to Decode kernel [:T_dec] AND Prefill gate_sink [T_dec:]! ----
    svg.arrow([(cx_gs, 2189), (cx_gs, 2068)], color_key="orange")
    svg.text(cx_gs - 64, 2158, "gate [T,3072]\nsinks [T,24] BF16", size=9.2, mono=True, fill=C_ORANGE_DARK)
    svg.box(cx_gs, 2036, 184, 60, "gate [T,3072] BF16\nsinks [T,24] BF16", fill="#FEF3C7", text_color="#92400E", stroke=C_ORANGE_DARK, size=10.8)

    # Fork 1: [:T_dec] -> into Decode/Verify Attention Core
    svg.arrow([(cx_gs, 2006), (cx_gs, 1938)], color_key="orange", head_end=False)
    svg.arrow([(cx_gs, 1938), (3344, 1938), (3344, 1834), (2754, 1834), (2754, 1800)], color_key="orange", width=1.8, dash="5,4")
    svg.text((cx_q + cx_r) / 2, 1821, "gate/sinks [:T_dec] → 融合进 Decode", size=9.4, mono=True, weight="700", fill=C_ORANGE_DARK)

    # Fork 2: [T_dec:] -> up right rail into Prefill gate_sink
    svg.arrow([(cx_gs, 1938), (3536, 1938), (3536, 1656), (3352, 1656)], color_key="orange", width=2.0)
    svg.text(3452, 1924, "[T_dec:] → Prefill", size=9.6, mono=True, weight="700", fill=C_ORANGE_DARK)

    # Zoom lines from Prologue box up to R2 Prologue panel (strictly on right)
    svg.zoom_line(2772, 1964, 2170, 1476, color=C_GREEN_DARK, opacity=0.45)
    svg.zoom_line(3306, 1964, 3550, 1476, color=C_GREEN_DARK, opacity=0.65)

    # Zoom lines from K/V SConv down to R4 Cache/Hardware panel
    svg.zoom_line(2216, 2122, 2170, 2296, color=C_PERI_DARK, opacity=0.55)
    svg.zoom_line(2730, 2122, 3550, 2296, color=C_PERI_DARK, opacity=0.55)

    # =========================================================================
    # R4: 4-Stream ConvState, Hardware Kernel Dispatch & Exact Memory Accounting  (x=2170..3550, y=2296..2922)
    # =========================================================================
    svg.panel(2170, 2296, 1380, 626, "Paged ConvState Layout · GPU Kernel Dispatch · 显存精确核算", color=C_PERI_DARK, subtitle="48 Visits · 8 Global KV + 40 SWA KV + 48 ConvState")

    # ---- Zone 1 (Left): InklingConvState 4-Stream Layout (x=2194..2620, y=2348..2898) ----
    svg.rect(2194, 2348, 426, 550, fill=C_PERI_LIGHT, stroke=C_PERI, stroke_width=1.5, rx=10, dash="6,4")
    svg.text(2210, 2368, "InklingConvState 4 流打包滑窗缓存 (W = 4)", size=13.2, weight="700", fill=C_PERI_DARK, anchor="start")

    svg.text(2407, 2402, "单 Head 行布局 (head_size = 1024, pow2 对齐 · TP=1)", size=11.6, weight="700", fill=C_INK)
    # Packed row visual
    rx0, ry0, rh = 2212, 2420, 44
    segs = [
        ("K\n128", 56, C_ORANGE, "#FFFFFF"),
        ("V\n128", 56, C_ORANGE_DARK, "#FFFFFF"),
        ("Attn-Out\n288", 112, C_INDIGO, "#FFFFFF"),
        ("MLP-Out\n288", 112, C_BLUE_DARK, "#FFFFFF"),
        ("Pad\n192", 54, "#CBD5E1", C_INK),
    ]
    cur_x = rx0
    for slbl, sw_s, sfill, stc in segs:
        l1, l2 = slbl.split("\n")
        svg.box(cur_x + sw_s / 2, ry0 + rh / 2, sw_s - 2, rh, l1, sublabel=l2, fill=sfill, text_color=stc, stroke="#334155", stroke_width=1.0, rx=4, size=10.8, sub_size=9.5)
        cur_x += sw_s

    svg.rect(2212, 2480, 390, 152, fill="#FFFFFF", stroke=C_PERI, stroke_width=1.2, rx=8)
    svg.text_lines(
        2224,
        2490,
        [
            "• 缓存形状: [num_blocks, H_kv, block_size, D]",
            "• 4 路复用同一分页滑窗管理器 (SlidingWindow)",
            "• replicate_hidden=True: Attn/MLP 全宽 2304",
            "  均摊到本卡 H_kv = 8/TP 个头上，TP 间完整复制",
            "• Core 12 层 × 3 pass 各持独立 ConvState",
            "• 固定开销: 48×4×8×1024×2B = 3.0 MiB / req",
        ],
        size=11.2,
        line_h=22.4,
        fill=C_INK,
    )

    # Checkpoint & Weight Layout card
    svg.rect(2212, 2650, 390, 232, fill="#FFFFFF", stroke=C_BLUE, stroke_width=1.3, rx=8)
    svg.text(2226, 2670, "Checkpoint 参数与精度分布 (19.53 GB)", size=13.0, weight="700", fill=C_BLUE_DARK, anchor="start")
    svg.text_lines(
        2226,
        2692,
        [
            "• 24L Backbone:   26.07B (MoE 24.47B · 93.9%)",
            "  - Embed+Unembed: 0.93B (BF16 · Unembed→FP32)",
            "  - Attn+SConv+LN: 0.65B (BF16)",
            "  - Loop Ctrl×12:  28.3M (BF16 · rank 64)",
            "  - AttnRes+Bias:  FP32 (74 tensors)",
            "• 23L Vision+Adp:  0.32B (BF16 · 422 tensors)",
            "• 3L DSpark MTP:   0.32B (mtp.safetensors BF16)",
            "• 专家量化: L0–19 NVFP4 (40t) · L20–23 MXFP8 (8t)",
        ],
        size=11.1,
        line_h=22.0,
        mono=True,
        fill=C_INK,
    )

    # ---- Zone 2 (Middle): Hardware Kernel Dispatch Matrix (x=2642..3038, y=2348..2898) ----
    svg.rect(2642, 2348, 396, 550, fill="#FFFFFF", stroke=C_TEAL_DARK, stroke_width=1.5, rx=10)
    svg.text(2658, 2368, "NVIDIA GPU 架构算子分派矩阵", size=13.5, weight="700", fill=C_TEAL_DARK, anchor="start")

    arch_cards = [
        (
            "SM100 / SM107 (Blackwell / Rubin)",
            C_GREEN_LIGHT,
            C_GREEN_DARK,
            [
                "• Attn: tml_fa4 (Prefill) + Gluon tcgen05 (Decode)",
                "• MoE: FlashInfer TRT-LLM-gen BMM (Row-Shuffle)",
                "• Low-M Linear (≤32): FlashInfer CuTe DSL mm_bf16",
                "• Conv+Mix: 原生 CUDA + MNNVL Lamport AllReduce",
            ],
        ),
        (
            "SM120 / SM121 (RTX 5090 / DGX Spark)",
            C_SKY_LIGHT,
            C_SKY_DARK,
            [
                "• Attn: Triton rel_attention (支持 BF16/FP16/FP8 KV)",
                "• MoE: Triton moe_sm120 / 可选 Humming NVFP4",
                "• Low-M (≤16): sm12x_bf16_ll_gemm + qkv_bmm",
                "• 单卡 32GB VRAM 即可本地流畅部署 19.5GB 权重",
            ],
        ),
        (
            "SM90 (Hopper · H100 / H200)",
            C_ORANGE_LIGHT,
            C_ORANGE_DARK,
            [
                "• Attn: Triton rel_attention (BF16 KV)",
                "• MoE: HummingExperts (BF16 Act × NVFP4/MXFP8 W)",
                "• Conv+Mix: 原生 CUDA + MNNVL Lamport AllReduce",
            ],
        ),
        (
            "SM80 / SM86 / SM89 (Ampere / Ada)",
            "#F1F5F9",
            C_MUTED,
            [
                "• Attn: Triton rel_attention + 软件/原生 E4M3 FP8 KV",
                "• MoE: HummingExperts · Conv+Mix: Triton Fallback",
            ],
        ),
    ]
    ay = 2394
    for title_a, bg_a, col_a, lines_a in arch_cards:
        ah = 30 + len(lines_a) * 20.5 + 10
        svg.rect(2658, ay, 364, ah, fill=bg_a, stroke=col_a, stroke_width=1.3, rx=8)
        svg.text(2670, ay + 16, title_a, size=12.0, weight="700", fill=col_a, anchor="start")
        svg.text_lines(2670, ay + 30, lines_a, size=10.8, line_h=20.0, fill=C_INK)
        ay += ah + 12

    # ---- Zone 3 (Right): KV Cache Flow & Exact Memory Accounting (x=3058..3528, y=2348..2898) ----
    svg.rect(3058, 2348, 470, 550, fill="#FFFFFF", stroke=C_RED_DARK, stroke_width=1.6, rx=10)
    svg.text(3074, 2368, "长上下文 KV Cache 分类与显存核算", size=13.5, weight="700", fill=C_RED_DARK, anchor="start")

    # Full KV Box
    svg.rect(3076, 2394, 434, 128, fill="#FFF5F5", stroke=C_RED, stroke_width=1.3, rx=8)
    svg.text(3090, 2412, "Global Full KV Cache (仅 8 个 Full Visits 随上下文增长)", size=11.8, weight="700", fill=C_RED_DARK, anchor="start")
    svg.text_lines(
        3090,
        2430,
        [
            "• 构成: L5(×1) + L11(×3) + L17(×3) + L23(×1) = 8 层",
            "• 单层槽位: 2(K,V) × 8 heads × 128 dim = 2,048 elems",
            "• BF16: 8 × 4,096 B = 32 KiB / token",
            "• FP8 E4M3 (SM120/SM8x): 8 × 2,048 B = 16 KiB / token",
        ],
        size=11.0,
        line_h=21.2,
        mono=True,
        fill=C_INK,
    )

    # Bounded Constant Caches Box
    svg.rect(3076, 2536, 434, 134, fill=C_GREEN_LIGHT, stroke=C_GREEN_DARK, stroke_width=1.3, rx=8)
    svg.text(3090, 2554, "固定上限滑窗缓存 (常数显存 · 不随 1M 长度增长)", size=11.8, weight="700", fill=C_GREEN_DARK, anchor="start")
    svg.text_lines(
        3090,
        2572,
        [
            "• Local SWA KV (40 Visits, win = 1024):",
            "  BF16: 160 MiB / req   |  FP8: 80 MiB / req",
            "• 4-Stream ConvState (48 Visits, win = 4, TP=1):",
            "  BF16: 3.0 MiB / req (含 K, V, AttnOut, MLPOut)",
            "• DSpark Draft KV (BF16): +4 KiB/tok (MTP1) + 8 MiB",
        ],
        size=10.8,
        line_h=19.2,
        mono=True,
        fill=C_INK,
    )

    # Dark Slate Summary Card (signature element from DeepSeek diagram!)
    svg.rect(3076, 2686, 434, 196, fill="#1E293B", stroke="#0F172A", stroke_width=1.5, rx=10)
    svg.text(3094, 2708, "Inkling-2-Mini 推理核心收益速览", size=13.2, weight="700", fill="#FDE68A", anchor="start")
    svg.text_lines(
        3094,
        2730,
        [
            "1. 权重复用 (Looped Core ×3):",
            "   24 层物理权重(19.5GB) → 48 层有效深度计算",
            "2. 稀疏全局 KV (5:1 Local:Full):",
            "   仅 8/48 visits 存全局 KV → 16~32 KiB/tok",
            "3. 短卷积 + 块残差替代深层堆叠:",
            "   W=4 局部混合 + 每 6 层 AttnRes 全局路由",
            "4. DSpark 7-Token 并行草稿 + RNN Markov:",
            "   0.32B 小草稿 + FP64 预折叠头大幅加速 Decode",
        ],
        size=11.0,
        line_h=18.8,
        fill="#F8FAFC",
    )


def draw_footer(svg: SVGBuilder) -> None:
    svg.text(
        W / 2,
        2954,
        "Verified against thinkingmachines/Inkling-2-Mini config.json, hf_quant_config.json, model.safetensors.index.json (1,244 tensors / 19.53 GB) & vLLM vllm/models/inkling2 implementation",
        size=13,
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


def render_outputs(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "inkling2_mini_architecture.svg"
    png_path = out_dir / "inkling2_mini_architecture.png"
    jpg_path = out_dir / "inkling2_mini_architecture.jpg"

    svg_content = build_svg()
    svg_path.write_text(svg_content, encoding="utf-8")
    print(f"Wrote SVG: {svg_path} ({svg_path.stat().st_size:,} bytes)")

    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        f"--window-size={W},{H}",
        f"--screenshot={png_path}",
        f"file://{svg_path.resolve()}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not png_path.exists():
        raise RuntimeError(f"Chrome screenshot failed:\n{res.stderr}")
    print(f"Wrote PNG: {png_path} ({png_path.stat().st_size:,} bytes)")

    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(png_path).convert("RGB")
    im.save(jpg_path, "JPEG", quality=95, subsampling=0)
    print(f"Wrote JPG: {jpg_path} ({jpg_path.stat().st_size:,} bytes, {im.size[0]}x{im.size[1]})")


if __name__ == "__main__":
    render_outputs(Path(__file__).resolve().parent)

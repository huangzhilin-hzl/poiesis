#!/usr/bin/env python3
"""Generate publication-grade EAGLE-3 speculative decoding inference diagram (SVG + high-res PNG/JPG).

Style modeled after the Inkling-2-Mini / DeepSeek-V4.1-Flash architecture diagrams:
- Clean white background, vibrant semantic color-coded modules, trapezoid projections,
  red KV cache blocks with pink token-slot bars, dashed zoom-out connectors, and exact
  tensor shapes, formulas, and cache/latency accounting grounded in:
  - Li et al., "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test" (arXiv:2503.01840)
  - SpecPilot (arXiv:2611.02501) & public vLLM / SGLang EAGLE-3 speculator implementations
"""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

W, H = 3600, 2560

FONT_SANS = '"PingFang SC", "SF Pro Display", "Helvetica Neue", Arial, sans-serif'
FONT_MONO = '"SF Mono", Menlo, Consolas, "PingFang SC", monospace'

# Semantic color palette (matching Inkling-2-Mini & DeepSeek-V4.1-Flash diagrams)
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
C_RED_LIGHT = "#FEF2F2"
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
C_EMERALD_DARK = "#059669"
C_EMERALD_LIGHT = "#ECFDF5"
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
    "emerald": C_EMERALD_DARK,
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
        line_h: float = 20.0,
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
            s_gap = sub_size * 1.32
            block_gap = max(4.0, (size + sub_size) * 0.22)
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
        elif op == "concat":
            self.text(cx, cy, "⊕", size=r * 1.25, weight="800", fill=sym_color, layer="labels")

    def arrow(
        self,
        pts: Sequence[Tuple[float, float]],
        *,
        color_key: str = "blk",
        width: float = 2.0,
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
        bar_h: float = 30,
        left_n: int = 3,
        right_n: int = 2,
        fill: str = C_PINK_BAR,
        stroke: str = "#7F1D1D",
        gap: float = 2,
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
            self.rect(cur, y0, bar_w, bar_h, fill=fill, stroke=stroke, stroke_width=1.2, rx=2)
            cur += bar_w + gap
        if right_n > 0:
            self.text(cur + dots_w / 2, cy, "•••", size=10.5, weight="700", fill=C_INK)
            cur += dots_w
            for _ in range(right_n):
                self.rect(cur, y0, bar_w, bar_h, fill=fill, stroke=stroke, stroke_width=1.2, rx=2)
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
        size: float = 11.2,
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

    def draw_bracket(self, bx1: float, bx2: float, label: str, color: str, y_b: float) -> None:
        self.add(
            f'<path d="M {bx1:.1f} {y_b+7:.1f} L {bx1:.1f} {y_b:.1f} L {bx2:.1f} {y_b:.1f} L {bx2:.1f} {y_b+7:.1f}" '
            f'fill="none" stroke="{color}" stroke-width="1.6"/>',
            layer="arrows",
        )
        self.text((bx1 + bx2) / 2, y_b - 9, label, size=11.6, weight="700", fill=color)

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
# Section Builders
# =============================================================================


def draw_header_and_timeline(svg: SVGBuilder) -> None:
    svg.text(
        W / 2,
        44,
        "EAGLE-3 投机解码推理原理全景图 (Multi-Layer Feature Fusion · Feature+Token Autoregressive Draft · Dynamic Tree)",
        size=32.5,
        weight="800",
        fill="#0F172A",
    )

    pills = [
        ("Paradigm: Feature + Shifted-Token AR Drafter (T_draft ∝ K)", "#DBEAFE", "#1D4ED8"),
        ("Target Tap: 3-Depth Fusion [l, m, h] (3d → d via fc_fuse)", "#FEF3C7", "#B45309"),
        ("Draft Core: 1× Llama Decoder + Draft KV (<5% Params)", "#E0E7FF", "#3730A3"),
        ("Vocab Compression: Draft LM-Head (e.g. 32K) + d2t Offset Map", "#DCFCE7", "#166534"),
        ("Tree & Verify: Dynamic Top-N Tree + 1-Pass Target Tree Attn", "#FCE7F3", "#9D174D"),
    ]
    pill_ws = [468, 456, 434, 464, 462]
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

    # Full-width 1-Round Decoding Timeline Strip (y=118..284, h=166)
    sx, sy, sw, sh = 50, 118, 3500, 166
    svg.rect(sx, sy, sw, sh, fill="#F8FAFC", stroke="#CBD5E1", stroke_width=1.6, rx=12, layer="panels")
    svg.text(
        sx + 18,
        sy + 19,
        '单轮 EAGLE-3 推理时间轴 (示例前缀 "How can" → 目标产出锚点 "I" → 串行 K 步动态建树 → 目标 1 次 Tree Attention 无损并行验证)',
        size=13.8,
        weight="700",
        fill=C_INK,
        anchor="start",
    )

    cy = sy + 86
    bh = 52

    # Stage 1: Target Pass r-1
    b1 = svg.box(
        260, cy, 360, bh,
        'Target Pass r−1 ("How can")',
        sublabel='提取 [l, m, h] → fc_fuse 得 g · 产出锚点 "I"',
        fill=C_BLUE, stroke=C_BLUE_DARK, size=12.8, sub_size=10.2,
    )
    svg.draw_bracket(80, 440, "Stage 0 · Target Context & Anchor", C_BLUE_DARK, sy + 48)

    # Divider 1
    svg.arrow([(440, cy), (496, cy)], color_key="blue", width=2.2)

    # Stage 2: Autoregressive Draft Loop K steps
    draft_steps = [
        (650, "Draft Step 1 (g ⊕ e_I)", '2d→QKV · 1L Dec → a_I → Top-k ("do"...)', C_ORANGE, C_ORANGE_DARK),
        (995, "Draft Step 2 (a_I ⊕ e_do)", '自反馈 pre-norm a_I → a_do → ("it"...)', C_ORANGE, C_ORANGE_DARK),
        (1340, "Draft Step 3..K (a_{s−1} ⊕ e)", "串行展开 Beam 树 · 维护 Draft KV Cache", C_ORANGE_DARK, "#92400E"),
    ]
    for idx, (cx_s, lbl, sub, fl, st) in enumerate(draft_steps):
        svg.box(cx_s, cy, 300, bh, lbl, sublabel=sub, fill=fl, stroke=st, size=12.2, sub_size=9.8)
        if idx < 2:
            svg.arrow([(cx_s + 150, cy), (cx_s + 193, cy)], color_key="orange", width=2.0)
    svg.draw_bracket(500, 1490, "Stage 1 · Autoregressive Feature+Token Drafting (K Serial Steps · T_draft ∝ K)", C_ORANGE_DARK, sy + 48)
    svg.badge(995, sy + 128, "TTT 训练对齐: 单层同时处理目标特征 g 与自生成特征 a", fill=C_ORANGE_LIGHT, text_color="#92400E", stroke=C_ORANGE_DARK, w=390, h=20, size=10.4)

    svg.arrow([(1490, cy), (1548, cy)], color_key="orange", width=2.2)

    # Stage 3: Vocab d2t + Dynamic Tree Reranking
    svg.box(
        1730, cy, 360, bh,
        "Global Tree Rerank & d2t Map",
        sublabel="按累计 log P̂ 截留 Top-N 前缀闭合树 + Tree Mask",
        fill=C_VIOLET, stroke=C_VIOLET_DARK, size=12.5, sub_size=10.0,
    )
    svg.draw_bracket(1550, 1910, "Stage 2 · Dynamic Tree Pruning", C_VIOLET_DARK, sy + 48)
    svg.badge(1730, sy + 128, "draft_id + d2t → target_id", fill=C_VIOLET_LIGHT, text_color=C_VIOLET_DARK, stroke=C_VIOLET_DARK, w=206, h=20, size=10.4)

    svg.arrow([(1910, cy), (1968, cy)], color_key="violet", width=2.2)

    # Stage 4: Target 1-Pass Parallel Tree Verification
    svg.box(
        2260, cy, 580, bh,
        "Target Pass r · 1-Pass Parallel Tree Verify (N Rows)",
        sublabel="单次前向并行验证整棵树 · Tree Attention Mask (节点仅见祖先) · 读取 1 遍权重",
        fill=C_TEAL, stroke=C_TEAL_DARK, size=12.8, sub_size=10.0,
    )
    svg.draw_bracket(1970, 2550, "Stage 3 · Exact Target Parallel Verification", C_TEAL_DARK, sy + 48)
    svg.badge(2260, sy + 128, "Lossless: Greedy Argmax 或 确定性树精确逐子验真 (保 p_target)", fill=C_TEAL_LIGHT, text_color=C_TEAL_DARK, stroke=C_TEAL_DARK, w=416, h=20, size=10.2)

    svg.arrow([(2550, cy), (2608, cy)], color_key="teal", width=2.2)

    # Stage 5: Accept + Commit + Next Tap
    svg.box(
        2865, cy, 510, bh,
        "Emit τ = m+1 ∈ [1, K+1] Tokens (含 1 Bonus)",
        sublabel="提交锚点+m 匹配槽 KV & [l,m,h]；新 Bonus 词作下轮锚点",
        fill=C_EMERALD_DARK, stroke="#065F46", size=12.4, sub_size=10.0,
    )
    svg.draw_bracket(2610, 3120, "Stage 4 · Commit & Loop Back", "#065F46", sy + 48)

    # Loop-back indicator chip
    svg.arrow([(3120, cy), (3185, cy)], color_key="emerald", width=2.2)
    svg.box(
        3350, cy, 326, bh,
        "Next Round r+1",
        sublabel="新锚点 x_τ + 新特征 g_acc → Step 1",
        fill=C_ROSE, stroke=C_ROSE_DARK, size=12.6, sub_size=10.2,
    )

    # Bottom Legend Strip inside top bar
    legend_items = [
        (C_BLUE, C_BLUE_DARK, "冻结 Target LLM 权重 / 隐藏特征"),
        (C_ORANGE, C_ORANGE_DARK, "串行自回归 Draft 步 (1L Decoder · T_draft ∝ K)"),
        (C_VIOLET, C_VIOLET_DARK, "动态草稿树剪枝 + d2t 词表映射"),
        (C_TEAL, C_TEAL_DARK, "单次并行 Tree Attention 精确验证"),
        (C_EMERALD_DARK, "#065F46", "无损接受 τ 词 + Bonus 词 + KV 提交"),
        (C_RED, C_RED_DARK, "Target / Draft KV Cache 槽位"),
    ]
    lx = sx + 22
    ly = sy + 152
    for fill, stroke, lbl in legend_items:
        svg.rect(lx, ly - 7, 14, 14, fill=fill, stroke=stroke, stroke_width=1.2, rx=3)
        svg.text(lx + 20, ly, lbl, size=11.4, weight="600", fill=C_INK, anchor="start")
        est_w = sum(11.6 if ord(ch) > 127 else 6.4 for ch in lbl)
        lx += 20 + est_w + 26


def draw_left_column(svg: SVGBuilder) -> None:
    # =========================================================================
    # L1: Tri-Layer Feature Fusion vs. EAGLE-1/2 (x=50..1230, y=304..1000)
    # =========================================================================
    svg.panel(
        50, 304, 1180, 696,
        "① 多层特征融合 vs. EAGLE-1/2 (Tri-Layer Fusion & TTT)",
        color=C_INDIGO_DARK,
        subtitle="放弃顶层特征回归约束 · 解锁大数据 Scaling",
    )

    # Left half: EAGLE-1/2 Bottleneck (x=76..608, y=354..660)
    svg.rect(76, 354, 532, 306, fill="#FEF2F2", stroke=C_RED_DARK, stroke_width=1.5, rx=10, dash="6,4")
    svg.text(94, 376, "EAGLE-1 / EAGLE-2 局限 (顶层单一特征 + L1 回归)", size=13.6, weight="700", fill=C_RED_DARK, anchor="start")

    svg.box(342, 434, 464, 48, "仅取目标模型顶层特征 f_{L−1} [T, d]", sublabel="顶层特征高度坍缩至单步下一词预测，丢失底层句法与全局语义", fill="#FEE2E2", text_color=C_RED_DARK, stroke=C_RED_DARK, size=12.4, sub_size=10.2)
    svg.arrow([(342, 458), (342, 492)], color_key="red")
    svg.box(342, 520, 464, 50, "强约束特征回归损失: L = L_cls + w · SmoothL1(f̂, f_{L−1})", sublabel="强迫草稿层复现目标顶层特征 → 容量瓶颈，训练数据增大收益停滞", fill=C_RED, stroke=C_RED_DARK, size=11.6, sub_size=10.0)
    svg.text_lines(
        96, 574,
        [
            "• 信息饥渴: 单一顶层特征难以同时支撑多步前瞻 (Step 2..K)",
            "• 训练-推理失配: 训练只用真目标特征 f，推理多步却用草稿自回归输出",
            "• 扩数据回报递减: 难以随 60B–200B+ 训练 token 持续提升接受率",
        ],
        size=11.6, line_h=23.0, fill=C_INK,
    )

    # Right half: EAGLE-3 Multi-Layer Fusion + TTT (x=634..1204, y=354..660)
    svg.rect(634, 354, 570, 306, fill=C_INDIGO_LIGHT, stroke=C_INDIGO_DARK, stroke_width=1.6, rx=10)
    svg.text(652, 376, "EAGLE-3 突破: 三层深度融合 + 移除特征回归 + TTT", size=13.6, weight="700", fill=C_INDIGO_DARK, anchor="start")

    # 3 source feature boxes
    svg.box(742, 436, 158, 52, "Low Layer l", sublabel="浅层句法/词法\n[T, d]", fill=C_SKY, stroke=C_SKY_DARK, size=12.0, sub_size=9.4)
    svg.box(918, 436, 158, 52, "Mid Layer m", sublabel="中层结构/局部语境\n[T, d]", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.0, sub_size=9.4)
    svg.box(1094, 436, 158, 52, "High Layer h", sublabel="深层全局语义/意图\n[T, d]", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.0, sub_size=9.4)

    svg.arrow([(742, 462), (742, 488), (918, 488), (918, 504)], color_key="sky", width=1.8)
    svg.arrow([(918, 462), (918, 504)], color_key="blue", width=1.8)
    svg.arrow([(1094, 462), (1094, 488), (918, 488), (918, 504)], color_key="indigo", width=1.8)

    svg.trap(
        918, 534, 470, 330, 50,
        "Concat [l, m, h] → fc_fuse (3d → d)",
        sublabel="融合特征 g [T, d] = fc_fuse([l; m; h]) (纯语言建模 KL 监督)",
        fill=C_INDIGO_DARK, stroke="#312E81", size=12.4, sub_size=10.2,
    )
    svg.text_lines(
        654, 578,
        [
            "• 取消 L_reg 特征回归损失: 草稿层不再被迫逼近 f_{L−1}，专注预测 token 分布",
            "• 裁剪词表 KL 蒸馏: Target logits 投影至 V_draft 并重归一化后算 ∑_s KL",
            "• 强数据可扩展性: 接受率随训练语料规模单调上升 (α ≈ 0.88–0.92)",
        ],
        size=11.5, line_h=23.0, fill=C_INK,
    )

    # Bottom sub-panel: Training-Time Test (TTT) Simulated Multi-Step Alignment (y=680..980)
    svg.rect(76, 680, 1128, 300, fill="#F8FAFC", stroke=C_PERI_DARK, stroke_width=1.5, rx=10)
    svg.text(96, 704, "Training-Time Test (TTT): 训练期显式模拟推理期的多步自反馈 (消除 Train-Test Mismatch)", size=13.8, weight="700", fill=C_PERI_DARK, anchor="start")

    # 3 simulated TTT rounds
    ttt_boxes = [
        (256, "TTT Step 0 (原生步)", "输入真目标融合特征 g_{1..t}\n+ 移位真实词嵌入 e_{2..t+1}", "标准下三角 Causal Mask\n产出草稿隐状态 a^{(1)} & 词预测", C_BLUE, C_BLUE_DARK),
        (640, "TTT Step 1 (1步模拟)", "用上步自生成特征 a^{(1)} 替换 g\n+ 拼接真/预测词嵌入 e", "树状对角 Mask (仅看前序真前缀\n+ 自身上步状态 a^{(1)})", C_VIOLET, C_VIOLET_DARK),
        (1024, "TTT Step 2..S (多步模拟)", "递归喂回 a^{(s−1)} ⊕ e\n在单次前向中展开多轮损失", "迫使同一套 1L Decoder 权重\n同时精通 g 输入与 a 自反馈输入", C_ROSE, C_ROSE_DARK),
    ]
    for i, (cx_t, t_title, t_in, t_mask, fl, st) in enumerate(ttt_boxes):
        svg.rect(cx_t - 160, 728, 320, 232, fill="#FFFFFF", stroke=st, stroke_width=1.6, rx=10)
        svg.box(cx_t, 756, 294, 38, t_title, fill=fl, stroke=st, size=12.4)
        svg.box(cx_t, 822, 294, 62, t_in, fill="#F8FAFC", text_color=C_INK, stroke="#CBD5E1", size=11.0, weight="600")
        svg.box(cx_t, 906, 294, 64, t_mask, fill="#EEF2FF" if i == 0 else ("#F5F3FF" if i == 1 else "#FFF1F6"), text_color=st, stroke=st, stroke_width=1.2, size=10.8, weight="600")
        if i < 2:
            svg.arrow([(cx_t + 160, 844), (cx_t + 222, 844)], color_key="violet", width=2.2)
            svg.text(cx_t + 191, 824, f"a^({i+1})", size=11.4, mono=True, weight="700", fill=C_VIOLET_DARK)

    # =========================================================================
    # L2: 3-Step Shifted Input Trace (x=50..1230, y=1024..1760)
    # =========================================================================
    svg.panel(
        50, 1024, 1180, 736,
        '② 移位特征-词嵌入对齐与多步自反馈追踪 (EAGLE-3 §3.1 示例)',
        color=C_ORANGE_DARK,
        subtitle='前缀 "How can" → Target 产出 "I" → 连续草稿 "do", "it", "?"',
    )

    # Row 1: Step 1 (y=1076..1294)
    svg.rect(76, 1074, 1128, 210, fill=C_ORANGE_LIGHT, stroke=C_ORANGE_DARK, stroke_width=1.5, rx=10)
    svg.text(94, 1096, 'Step 1 (复用目标融合特征 g_how, g_can + 引入已采样锚点 "I" 的词嵌入 e_I)', size=13.2, weight="700", fill="#92400E", anchor="start")

    # Two parallel prefix positions in Step 1
    svg.box(224, 1166, 250, 56, "Pos 0: g_how ⊕ e_can", sublabel="目标特征 g_how [d] + 移位词 e_can [d]", fill="#FFFFFF", text_color=C_INK, stroke=C_BLUE_DARK, size=11.8, sub_size=9.6)
    svg.box(224, 1238, 250, 56, "Pos 1: g_can ⊕ e_I", sublabel='目标特征 g_can [d] + 锚点词 e_I [d]', fill="#FEF3C7", text_color="#92400E", stroke=C_ORANGE_DARK, stroke_width=2.0, size=11.8, sub_size=9.6)

    svg.arrow([(349, 1166), (416, 1192)], color_key="blue")
    svg.arrow([(349, 1238), (416, 1212)], color_key="orange")

    svg.trap(534, 1202, 224, 184, 62, "Norm + Concat 2d", sublabel="实际代码 2d 直入 QKV\n(论文图5示意 fc 降维)", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=11.8, sub_size=9.5)
    svg.arrow([(646, 1202), (688, 1202)], color_key="orange")

    svg.box(804, 1202, 226, 74, "1L Draft Decoder", sublabel="写入 Draft KV (Pos 0, 1)\n输出 pre-norm a_I [d]", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.6, sub_size=9.8)
    svg.arrow([(917, 1202), (958, 1202)], color_key="indigo")

    svg.box(1072, 1202, 220, 74, 'final_norm + LM-Head', sublabel='norm(a_I) → Top-k\n产出草稿词 "do"', fill=C_EMERALD_DARK, stroke="#065F46", size=12.0, sub_size=10.0)

    # Row 2: Step 2 (y=1306..1516)
    svg.rect(76, 1306, 1128, 206, fill="#FFF1F6", stroke=C_ROSE_DARK, stroke_width=1.5, rx=10)
    svg.text(112, 1328, 'Step 2 (关键转折: "I" 尚未经目标模型校验 → 无 g_I! 改用 Step 1 pre-norm 输出 a_I 替代)', size=13.0, weight="700", fill=C_ROSE_DARK, anchor="start")

    svg.box(244, 1418, 236, 74, "Pos 2: a_I ⊕ e_do", sublabel='用 pre-norm a_I [d] 替代 g_I\n+ 拼接新草稿词嵌入 e_do [d]', fill="#FCE7F3", text_color=C_ROSE_DARK, stroke=C_ROSE_DARK, stroke_width=2.0, size=12.0, sub_size=9.6)
    svg.arrow([(362, 1418), (416, 1418)], color_key="rose")
    svg.trap(534, 1418, 224, 184, 62, "Norm + Concat 2d", sublabel="同一套 2d→QKV 权重", fill=C_ROSE, stroke=C_ROSE_DARK, size=11.8, sub_size=9.8)
    svg.arrow([(646, 1418), (688, 1418)], color_key="rose")
    svg.box(804, 1418, 226, 74, "1L Draft Decoder", sublabel="注意力读取 Draft KV (0..1)\n追加 Pos 2 KV → pre-norm a_do", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.4, sub_size=9.6)
    svg.arrow([(917, 1418), (958, 1418)], color_key="indigo")
    svg.box(1072, 1418, 220, 74, 'final_norm + LM-Head', sublabel='norm(a_do) → Top-k\n产出草稿词 "it"', fill=C_EMERALD_DARK, stroke="#065F46", size=12.0, sub_size=10.0)

    # Clean feedback arrow routed along left gutter x=92 -> straight into left edge of Pos 2 (zero text overlap!)
    svg.arrow([(804, 1239), (804, 1295), (92, 1295), (92, 1418), (124, 1418)], color_key="rose", width=2.0, dash="6,4")
    svg.badge(486, 1295, '自反馈 pre-norm a_I & "do"', fill=C_ROSE_DARK, w=204, h=20, size=9.8)

    # Row 3: Step 3..K (y=1534..1738)
    svg.rect(76, 1534, 1128, 204, fill=C_VIOLET_LIGHT, stroke=C_VIOLET_DARK, stroke_width=1.5, rx=10)
    svg.text(112, 1556, 'Step 3 .. K (继续自回归展开树分支: a_do ⊕ e_it → a_it → "?", 每步串行 1 次 1L Decoder 前向)', size=13.2, weight="700", fill=C_VIOLET_DARK, anchor="start")

    svg.box(244, 1646, 236, 72, "Pos 3: a_do ⊕ e_it", sublabel="每个活跃 Beam 节点各占一行\n[B_beam, 2d]", fill="#EDE9FE", text_color=C_VIOLET_DARK, stroke=C_VIOLET_DARK, stroke_width=1.8, size=12.0, sub_size=9.8)
    svg.arrow([(362, 1646), (416, 1646)], color_key="violet")
    svg.trap(534, 1646, 224, 184, 60, "Norm + Concat 2d", sublabel="与 Step 1/2 共享 2d→QKV", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=11.8, sub_size=9.8)
    svg.arrow([(646, 1646), (688, 1646)], color_key="violet")
    svg.box(804, 1646, 226, 72, "1L Draft Decoder", sublabel="Tree Mask 注意力 (仅见祖先)\n输出 a_it → 续展至深度 K", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.4, sub_size=9.8)
    svg.arrow([(917, 1646), (958, 1646)], color_key="indigo")
    svg.box(1072, 1646, 220, 72, "Beam Tree Expansion", sublabel='收集全部 K 层候选\n移交右侧 Global Rerank', fill=C_VIOLET_DARK, stroke="#4C1D95", size=12.2, sub_size=10.0)

    svg.arrow([(804, 1455), (804, 1523), (92, 1523), (92, 1646), (124, 1646)], color_key="violet", width=2.0, dash="6,4")
    svg.badge(486, 1523, '自反馈 pre-norm a_do & "it"', fill=C_VIOLET_DARK, w=204, h=20, size=9.8)

    # =========================================================================
    # L3: Draft Vocabulary Compression & d2t Mapping (x=50..1230, y=1784..2496)
    # =========================================================================
    svg.panel(
        50, 1784, 1180, 712,
        "③ 草稿词表压缩与 d2t 无损映射 (Draft Vocab & d2t Offset Table)",
        color=C_GREEN_DARK,
        subtitle="将串行 LM-Head GEMV 开销砍掉 4×–6×",
    )

    # Why shrink draft vocab?
    svg.rect(76, 1834, 1128, 140, fill=C_GREEN_LIGHT, stroke=C_GREEN_DARK, stroke_width=1.4, rx=10)
    svg.text(96, 1858, "为什么草稿 LM-Head 是串行瓶颈？", size=13.8, weight="700", fill=C_GREEN_DARK, anchor="start")
    svg.text_lines(
        96, 1882,
        [
            "• 现代大模型词表极大 (V_target = 128,256 ~ 200,000+)，单次全词表 LM-Head 权重达 1–2 GB，远超 1 层 Draft Decoder 本身！",
            "• EAGLE-3 每轮要串行跑 K 步草稿 (如 K = 5~7)：若每步都乘全词表 LM-Head，读取 LM-Head 权重将吃掉 60%+ 的草稿时间。",
            "• 观察: 训练语料中高频 32,000 词已覆盖 >99% 的高置信度草稿预测 → 裁剪冷门词，仅保留 V_draft (e.g. 8K / 32K)！",
        ],
        size=11.8, line_h=24.0, fill=C_INK,
    )

    # Visual pipeline of Draft LM-Head -> Top-k -> d2t lookup -> Target Token IDs
    py = 2076
    svg.box(196, py, 224, 72, "Draft Hidden a_s", sublabel="[B_beam, d] BF16\n(来自 1L Decoder)", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.6, sub_size=10.0)
    svg.arrow([(308, py), (354, py)], color_key="indigo")

    svg.trap(482, py, 240, 174, 80, "Draft LM-Head", sublabel="[d → V_draft (32K)]\n权重缩小 4×–6×", fill=C_GREEN, stroke=C_GREEN_DARK, size=13.0, sub_size=10.4)
    svg.arrow([(602, py), (648, py)], color_key="green")

    svg.box(768, py, 232, 74, "LogSoftmax + Top-k", sublabel="在 V_draft 空间选 Top-k\ndraft_id ∈ [0, 32000)", fill=C_TEAL, stroke=C_TEAL_DARK, size=12.4, sub_size=10.2)
    svg.arrow([(884, py), (930, py)], color_key="teal")

    svg.box(1068, py, 266, 80, "d2t 偏移查表映射", sublabel="target_id = draft_id + d2t[draft_id]\nd2t: [32000] INT64 (~256 KB · INT32 128 KB)", fill=C_GREEN_DARK, stroke="#365314", size=12.4, sub_size=9.8)

    # Concrete d2t mapping table visualization (y=2150..2470)
    svg.rect(76, 2152, 540, 318, fill="#FFFFFF", stroke=C_GREEN_DARK, stroke_width=1.5, rx=10)
    svg.text(94, 2174, "d2t (Draft-to-Target) 映射机制示意", size=13.4, weight="700", fill=C_GREEN_DARK, anchor="start")

    rows = [
        ("draft_id", "d2t[i] offset", "target_id", "Token"),
        ("0", "+0", "0", '"<bos>"'),
        ("14", "+206", "220", '" "'),
        ("825", "+1,092", "1,917", '"do"'),
        ("1,042", "+4,831", "5,873", '"it"'),
        ("31,999", "+96,200", "128,199", '"..."'),
    ]
    ry = 2206
    col_xs = [148, 276, 404, 532]
    for r_idx, row in enumerate(rows):
        bg = C_GREEN_LIGHT if r_idx == 0 else ("#F8FAFC" if r_idx % 2 == 1 else "#FFFFFF")
        svg.rect(92, ry - 15, 508, 32, fill=bg, stroke="#E2E8F0", stroke_width=1.0, rx=4)
        for c_idx, val in enumerate(row):
            svg.text(
                col_xs[c_idx], ry + 1, val,
                size=11.4, weight="700" if r_idx == 0 else "500",
                fill=C_GREEN_DARK if r_idx == 0 else C_INK,
                mono=(r_idx > 0 and c_idx < 3),
            )
        ry += 35
    svg.text(346, 2446, "共享 Target Embedding 时: 直接用映射后的 target_id 查 embed_tokens", size=11.4, weight="600", fill=C_MUTED)

    # Right sub-box inside L3: Weight & Bandwidth Savings Breakdown
    svg.rect(638, 2152, 566, 318, fill="#F8FAFC", stroke=C_TEAL_DARK, stroke_width=1.5, rx=10)
    svg.text(656, 2174, "单步草稿显存读取对比 (以 d=4096, BF16, V_target=128K 为例)", size=13.2, weight="700", fill=C_TEAL_DARK, anchor="start")

    # Bar 1: Full target LM-Head
    svg.text(658, 2218, "无词表压缩 (Full V=128K):", size=11.8, weight="700", fill=C_RED_DARK, anchor="start")
    svg.rect(658, 2236, 520, 32, fill="#FEE2E2", stroke=C_RED_DARK, stroke_width=1.3, rx=6)
    svg.rect(658, 2236, 420, 32, fill=C_RED, stroke="none", rx=6)
    svg.text(868, 2252, "LM-Head: 1,050 MB (81%)", size=11.4, weight="700", fill="#FFFFFF")
    svg.text(1128, 2252, "1L: 240MB", size=10.4, weight="700", fill=C_RED_DARK)

    # Bar 2: EAGLE-3 Draft Vocab 32K
    svg.text(658, 2292, "EAGLE-3 压缩词表 (V_draft=32K):", size=11.8, weight="700", fill=C_GREEN_DARK, anchor="start")
    svg.rect(658, 2310, 520, 32, fill="#F1F5F9", stroke="#CBD5E1", stroke_width=1.2, rx=6)
    svg.rect(658, 2310, 106, 32, fill=C_GREEN_DARK, stroke="none", rx=6)
    svg.rect(766, 2310, 96, 32, fill=C_INDIGO, stroke="none", rx=6)
    svg.text(711, 2326, "262 MB", size=10.8, weight="700", fill="#FFFFFF")
    svg.text(814, 2326, "240 MB", size=10.8, weight="700", fill="#FFFFFF")
    svg.text(986, 2326, "502 MB (权重字节比 2.6×)", size=11.0, weight="700", fill=C_GREEN_DARK)

    svg.text_lines(
        658, 2362,
        [
            "• 对无损性零影响: 若目标真实下一词恰好不在 V_draft 内，",
            "  目标验证阶段会自动拒绝草稿并用 Target 全词表产出正确 bonus 词！",
            "• 词表共享: Draft 复用冻结的 Target embed_tokens，免存额外词嵌入。",
            "• 训练映射: 统计训练语料词频生成静态 d2t 表，随 checkpoint 一起保存。",
        ],
        size=11.3, line_h=23.5, fill=C_INK,
    )


def draw_center_spine(svg: SVGBuilder) -> None:
    # Center Spine Frame (x=1270..2330, y=304..2496, cx=1800)
    cx = 1800
    svg.panel(
        1270, 304, 1060, 2192,
        "EAGLE-3 端到端单轮推理主干数据流 (Bottom → Top)",
        color=C_BLUE_DARK,
        fill="#FFFFFF",
        subtitle="Frozen Target LLM + 1-Layer Autoregressive Speculator",
    )

    # =========================================================================
    # Top Block: Target 1-Pass Parallel Tree Verification (y=350..690)
    # =========================================================================
    svg.rect(1306, 350, 988, 336, fill=C_TEAL_LIGHT, stroke=C_TEAL_DARK, stroke_width=2.0, rx=12)
    svg.text(1326, 374, "STAGE 3 · 目标大模型单次并行树验证 (1-Pass Exact Target Verification)", size=14.4, weight="700", fill=C_TEAL_DARK, anchor="start")

    svg.box(
        cx, 434, 880, 60,
        "Lossless Verification & Emit (产出 τ = m+1 ∈ [1, K+1] 词: m 个匹配草稿 + 1 个目标词)",
        sublabel="Greedy: 命中目标 argmax 的最长根路径 + Bonus  |  Sampling: 确定性树精确逐子验真 (保目标分布 p)",
        fill=C_EMERALD_DARK, stroke="#065F46", size=12.8, sub_size=10.4,
    )
    svg.arrow([(cx, 496), (cx, 466)], color_key="emerald", width=2.2)

    svg.box(
        cx, 536, 880, 74,
        "Frozen Target LLM (L Layers · 1 Forward Pass over N Tree Rows)",
        sublabel="输入 tree_ids [N] + Tree Attention Mask [N, L_ctx+N] + Depth pos_ids [N] → logits [N, V_target]",
        fill=C_TEAL, stroke=C_TEAL_DARK, size=13.6, sub_size=10.8,
    )

    # Target KV Cache + New [l,m,h] feedback strip
    svg.rect(1344, 622, 420, 48, fill="#FFFFFF", stroke=C_RED_DARK, stroke_width=1.4, rx=8)
    svg.text(1432, 646, "Target KV Cache", size=11.6, weight="700", fill=C_RED_DARK)
    svg.kv_slots(1624, 646, bar_w=12, bar_h=24, left_n=4, right_n=2, dots_w=24)

    svg.box(
        2014, 646, 456, 48,
        "提交锚点+m匹配槽 KV & [l,m,h] → Round r+1",
        sublabel="丢弃被拒分支；新采出的 Bonus 词作下轮新锚点 (尚无 KV)",
        fill="#ECFDF5", text_color="#065F46", stroke="#059669", size=11.0, sub_size=9.2,
    )

    # Arrow from Dynamic Tree to Target Verify
    svg.arrow([(cx, 742), (cx, 688)], color_key="teal", width=2.4)
    svg.text(cx + 18, 715, "tree_ids [N] INT64 · tree_mask [N, L_ctx+N] · pos_ids [N]", size=10.8, mono=True, fill=C_TEAL_DARK, anchor="start")

    # =========================================================================
    # Dynamic Tree Reranking & Pruning Block (y=744..882)
    # =========================================================================
    svg.box(
        cx, 812, 880, 128,
        "STAGE 2 · 上下文感知动态草稿树剪枝 (Global Top-N Reranking)",
        sublabel=(
            "汇总全部 K 步展开节点，按累计路径对数概率 ∑ log p̂(child | anc) 排序取 Top-N (如 N = 32 / 60)\n"
            "• 构造 Prefix-Closed 前缀闭合树 (父节点分数 ≥ 子节点，无断头节点)\n"
            "• 打包成扁平 N 行序列 + 祖先注意力掩码 (Tree Attention Mask) + 深度位置编码"
        ),
        fill=C_VIOLET, stroke=C_VIOLET_DARK, size=13.6, sub_size=10.8,
    )

    svg.arrow([(cx, 944), (cx, 878)], color_key="violet", width=2.4)
    svg.text(cx + 18, 912, "K-depth candidate tree + log_probs [∑ B_beam, k]", size=10.8, mono=True, fill=C_VIOLET_DARK, anchor="start")

    # =========================================================================
    # STAGE 1: Autoregressive Draft Loop Box (y=946..1836)
    # =========================================================================
    svg.rect(1306, 946, 988, 888, fill="#FFFBF5", stroke=C_ORANGE_DARK, stroke_width=2.2, rx=12, dash="10,6")
    svg.text(1326, 972, "STAGE 1 · EAGLE-3 串行自回归草稿循环 (step s = 1 .. K, 每次展开一层树)", size=14.6, weight="700", fill="#92400E", anchor="start")
    svg.badge(2168, 972, "循环 K 次 (T_draft ∝ K)", fill=C_ORANGE_DARK, w=178, h=24, size=11.0)

    # Top of draft loop: d2t map + Draft LM-Head
    svg.box(
        cx, 1044, 720, 60,
        "Draft Token Selection & d2t Offset Map (draft_id + d2t → target_id)",
        sublabel="每条活跃分支选 Top-k 子节点，累计路径分数 score(v) = score(parent) + log p̂(v)",
        fill=C_GREEN_DARK, stroke="#365314", size=12.8, sub_size=10.4,
    )
    svg.arrow([(cx, 1110), (cx, 1076)], color_key="green", width=2.2)
    svg.text(cx + 16, 1093, "draft_logits [B_beam, V_draft] BF16/FP32", size=10.6, mono=True, fill=C_GREEN_DARK, anchor="start")

    svg.trap(
        cx, 1140, 560, 440, 62,
        "Reduced Draft LM-Head (d → V_draft)",
        sublabel="输入 final_norm(a_s) · 压缩词表 (如 V_draft=32K ≪ 128K)",
        fill=C_GREEN, stroke=C_GREEN_DARK, size=13.0, sub_size=10.2,
    )
    svg.arrow([(cx, 1200), (cx, 1173)], color_key="indigo", width=2.2)
    svg.box(cx, 1212, 300, 26, "final_norm (RMSNorm · 仅送 LM-Head)", fill=C_INDIGO_LIGHT, text_color=C_INDIGO_DARK, stroke=C_INDIGO_DARK, stroke_width=1.3, size=10.2, rx=6)
    svg.arrow([(cx, 1252), (cx, 1226)], color_key="indigo", width=2.2)
    svg.text(cx + 16, 1239, "pre-norm a_s [B_beam, d] (反馈点在 norm 前!)", size=10.2, mono=True, weight="700", fill=C_ROSE_DARK, anchor="start")

    # Single-Layer Llama-style Draft Transformer Block (y=1254..1574)
    svg.rect(1366, 1254, 868, 320, fill="#FFFFFF", stroke=C_INDIGO_DARK, stroke_width=2.0, rx=12)
    svg.text(1386, 1276, "1× Lightweight Draft Transformer Decoder Layer (占 Target 参数 <5%)", size=13.6, weight="700", fill=C_INDIGO_DARK, anchor="start")

    # SwiGLU MLP + Residual (second residual starts AFTER first adder y=1412 -> 1396!)
    svg.circle_op(cx, 1304, 14, "plus", fill=C_INDIGO_DARK, stroke="#312E81")
    svg.arrow([(cx, 1336), (cx, 1319)], color_key="indigo", width=2.0)
    svg.box(cx, 1362, 520, 48, "SwiGLU Feed-Forward (gate_proj, up_proj, down_proj)", sublabel="d → d_ff → d · post_attention_layernorm", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.4, sub_size=10.0)
    svg.arrow([(cx, 1412), (cx, 1388)], color_key="blk", width=2.0)

    # Attention + Draft KV Cache
    svg.circle_op(cx, 1428, 14, "plus", fill=C_INDIGO_DARK, stroke="#312E81")
    svg.arrow([(cx, 1460), (cx, 1443)], color_key="orange", width=2.0)

    svg.box(1646, 1494, 468, 64, "Tree / Causal GQA Self-Attention (2d → Q, K, V, O)", sublabel="实际 Llama EAGLE-3: Q/K/V 直接接收 2d 拼接向量 + RoPE\nStep 1: Causal Mask  |  Step 2..K: 祖先 Tree Mask", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=12.2, sub_size=9.6)
    svg.rect(1930, 1460, 280, 68, fill=C_RED_LIGHT, stroke=C_RED_DARK, stroke_width=1.5, rx=8)
    svg.text(2070, 1478, "Draft KV Cache (1 Layer)", size=11.4, weight="700", fill=C_RED_DARK)
    svg.kv_slots(2070, 1508, bar_w=11, bar_h=24, left_n=4, right_n=2, dots_w=22)
    svg.arrow([(1880, 1494), (1928, 1494)], color_key="red", width=1.8, head_start=True)

    # First residual: hidden_states (d-dim branch) routed cleanly along x=1396 (left of orange 2d box x=1480) into Attention (+) at y=1428
    svg.arrow([(1556, 1750), (1396, 1750), (1396, 1428), (1785, 1428)], color_key="indigo", width=1.6, dash="5,4")
    svg.text(1404, 1554, "hidden res [d]", size=9.4, mono=True, fill=C_INDIGO_DARK, anchor="start")
    # Second residual: strictly from POST-ATTENTION output y = x + Attn (y=1402) into MLP (+) at y=1304!
    svg.arrow([(cx, 1402), (1412, 1402), (1412, 1304), (1785, 1304)], color_key="indigo", width=1.6, dash="5,4")

    # Separate Norms + Concat [2d] feeding Attention Q/K/V directly (with conceptual fc_in note)
    svg.arrow([(cx, 1606), (cx, 1528)], color_key="orange", width=2.2)
    svg.text(cx + 16, 1590, "attn_in [B_beam, 2d] BF16", size=10.4, mono=True, fill=C_MUTED, anchor="start")

    svg.box(
        cx, 1642, 640, 66,
        "Separate RMSNorm + Concat [B_beam, 2d] → Direct Q/K/V Proj",
        sublabel="SafeAILab/vLLM 实际权重无独立 fc_in，直接以 2d 输入 QKV (论文图5概念示意为 fc 降维)",
        fill=C_ORANGE, stroke=C_ORANGE_DARK, size=12.6, sub_size=10.0,
    )

    # Concat operator feeding Norm+Concat
    svg.arrow([(cx, 1706), (cx, 1677)], color_key="orange", width=2.2)
    svg.circle_op(cx, 1724, 18, "concat", fill=C_ORANGE_DARK, stroke="#92400E")

    # Left branch into Concat: Feature source selector (g_t at Step 1 vs pre-norm a_{s-1} at Step 2..K)
    svg.box(
        1556, 1784, 412, 66,
        "Step 1: g_t  |  Step 2..K: pre-norm a_{s−1}",
        sublabel="首步取目标融合特征 g；后续步反馈 final_norm 前的 a_{s−1}",
        fill=C_ROSE_LIGHT, text_color=C_ROSE_DARK, stroke=C_ROSE_DARK, stroke_width=1.8, size=11.8, sub_size=9.8,
    )
    svg.arrow([(1556, 1750), (1556, 1724), (1780, 1724)], color_key="rose", width=2.2)

    # Right branch into Concat: Frozen Target Embedding lookup
    svg.box(
        2044, 1784, 412, 66,
        "Frozen embed_tokens(x_{s−1})",
        sublabel="Step 1 查锚点 x_0；Step 2..K 查上步采样词 x̂_{s−1}",
        fill=C_BLUE_LIGHT, text_color=C_BLUE_DARK, stroke=C_BLUE_DARK, stroke_width=1.8, size=12.0, sub_size=9.8,
    )
    svg.arrow([(2044, 1750), (2044, 1724), (1820, 1724)], color_key="blue", width=2.2)

    # Clean autoregressive feedback loop arrows tapped strictly BEFORE final_norm (y=1240)!
    svg.arrow([(cx, 1240), (1326, 1240), (1326, 1784), (1348, 1784)], color_key="rose", width=2.2, dash="7,4")
    svg.badge(1326, 1480, "a_s", fill=C_ROSE_DARK, w=40, h=22, size=10.5)

    # Right gutter (x=2274): target_id -> Frozen embed_tokens
    svg.arrow([(2162, 1044), (2274, 1044), (2274, 1784), (2252, 1784)], color_key="blue", width=2.2, dash="7,4")
    svg.badge(2274, 1480, "x̂_s", fill=C_BLUE_DARK, w=40, h=22, size=10.5)

    # =========================================================================
    # STAGE 0: Target Multi-Layer Feature Extraction & Fusion (y=1872..2472)
    # =========================================================================
    svg.rect(1306, 1872, 988, 600, fill=C_BLUE_LIGHT, stroke=C_BLUE_DARK, stroke_width=2.0, rx=12)
    # Place Stage 0 heading cleanly at bottom-inside or centered right between the two vertical arrows!
    svg.text(1800, 1894, "STAGE 0 · 目标多层特征抽取与融合", size=13.8, weight="700", fill=C_BLUE_DARK, anchor="middle")

    # Arrow from fc_fuse up into Step 1 g_t (x=1556 clears centered heading x=1650..1950!)
    svg.arrow([(1556, 1940), (1556, 1819)], color_key="indigo", width=2.4)
    svg.text(1570, 1852, "g [T_acc, d] BF16", size=10.6, mono=True, weight="700", fill=C_INDIGO_DARK, anchor="start")

    # Arrow from Target LM-Head anchor up into Step 1 embed_tokens (x=2044 clears heading!)
    svg.arrow([(2044, 2046), (2044, 1819)], color_key="blue", width=2.4)
    svg.text(2058, 1852, "anchor token x_0", size=10.6, mono=True, weight="700", fill=C_BLUE_DARK, anchor="start")

    # Left side of Stage 0: fc_fuse
    svg.trap(
        1556, 1974, 420, 320, 68,
        "fc_fuse Linear (3d → d)",
        sublabel="Concat [l, m, h] [T, 3d] → g [T, d]",
        fill=C_INDIGO_DARK, stroke="#312E81", size=13.0, sub_size=10.4,
    )

    # Right side of Stage 0: Target LM-Head -> Anchor token x_0
    svg.box(
        2044, 2080, 390, 64,
        "Target LM-Head → Anchor x_0",
        sublabel="最后已接受位置 logits → 采样/Argmax 锚点词",
        fill=C_BLUE_DARK, stroke="#1E3A8A", size=12.6, sub_size=10.0,
    )

    # Target LLM stack with 3 taps
    svg.box(cx, 2196, 860, 56, "High Layers (e.g. L_high = L−3)  →  Tap h [T, d]", sublabel="深层语义表示 · 同步流向 Target Final Norm & LM-Head", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.8, sub_size=10.2)
    svg.box(cx, 2274, 860, 56, "Middle Layers (e.g. L_mid = L/2)  →  Tap m [T, d]", sublabel="中层句法结构与长程上下文特征", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.8, sub_size=10.2)
    svg.box(cx, 2352, 860, 56, "Low Layers (e.g. L_low = 2)  →  Tap l [T, d]", sublabel="浅层词法、局部模式与低阶语义特征", fill=C_SKY, stroke=C_SKY_DARK, size=12.8, sub_size=10.2)

    svg.arrow([(cx, 2324), (cx, 2302)], color_key="blk", width=1.8)
    svg.arrow([(cx, 2246), (cx, 2224)], color_key="blk", width=1.8)
    svg.arrow([(2044, 2168), (2044, 2114)], color_key="blue", width=2.0)

    # Tap routing lines from Low/Mid/High left edges into fc_fuse
    svg.arrow([(1370, 2352), (1332, 2352), (1332, 2036), (1460, 2036), (1460, 2010)], color_key="sky", width=2.0)
    svg.arrow([(1370, 2274), (1346, 2274), (1346, 2050), (1556, 2050), (1556, 2010)], color_key="blue", width=2.0)
    svg.arrow([(1370, 2196), (1360, 2196), (1360, 2064), (1652, 2064), (1652, 2010)], color_key="indigo", width=2.0)

    svg.box(cx, 2434, 620, 44, "Verified Prefix Input: x_{<t} (Prompt Prefill / Accepted Tokens)", fill="#FFFFFF", text_color=C_BLUE_DARK, stroke=C_BLUE_DARK, stroke_width=1.6, size=12.6)
    svg.arrow([(cx, 2412), (cx, 2382)], color_key="blk", width=2.0)

    # =========================================================================
    # Clean Dashed Zoom-out Connectors (Center -> Left & Right Panels)
    # =========================================================================
    # Center Stage 0 fc_fuse -> Left L1 Tri-Layer Fusion
    svg.zoom_line(1306, 1974, 1230, 560, color=C_INDIGO_DARK)
    svg.zoom_line(1306, 2352, 1230, 960, color=C_INDIGO_DARK)

    # Center Stage 1 Draft Loop -> Left L2 3-Step Trace
    svg.zoom_line(1306, 1340, 1230, 1080, color=C_ORANGE_DARK)
    svg.zoom_line(1306, 1784, 1230, 1720, color=C_ORANGE_DARK)

    # Center Draft LM-Head / d2t -> Left L3 Vocab Compression
    svg.zoom_line(1306, 1148, 1230, 1840, color=C_GREEN_DARK)
    svg.zoom_line(1306, 1044, 1230, 2440, color=C_GREEN_DARK)

    # Center Stage 2 Dynamic Tree -> Right R1
    svg.zoom_line(2294, 750, 2370, 340, color=C_VIOLET_DARK)
    svg.zoom_line(2294, 876, 2370, 1020, color=C_VIOLET_DARK)

    # Center Stage 3 Target Verify -> Right R2
    svg.zoom_line(2294, 434, 2370, 1120, color=C_TEAL_DARK)
    svg.zoom_line(2294, 650, 2370, 1780, color=C_TEAL_DARK)


def draw_right_column(svg: SVGBuilder) -> None:
    # =========================================================================
    # R1: Context-Aware Dynamic Draft Tree & Reranking (x=2370..3550, y=304..1060)
    # =========================================================================
    svg.panel(
        2370, 304, 1180, 756,
        "④ 上下文感知动态草稿树展开与全局重排 (Dynamic Draft Tree)",
        color=C_VIOLET_DARK,
        subtitle="Beam 展开 + 累计置信度剪枝 Top-N → Tree Attention Mask",
    )

    # Left half: Tree Expansion Diagram (x=2396..2980, y=354..814)
    svg.rect(2396, 354, 584, 462, fill=C_VIOLET_LIGHT, stroke=C_VIOLET_DARK, stroke_width=1.5, rx=10)
    svg.text(2414, 376, "A. 动态展开与全局 Top-N 剪枝 (绿色=选中前 N 节点, 灰色=剪除)", size=12.6, weight="700", fill=C_VIOLET_DARK, anchor="start")

    # Root node (Depth 0) — normalized valid sibling probabilities (every sibling group sums <= 1.0!)
    # Top-7 kept nodes: I(0.00), do(-0.51), it(-1.11), help(-1.27), ?(-1.62), this(-1.71), you(-1.87)
    # Pruned nodes: ?<-this(-2.63), see(-2.66), now(-2.72), today(-2.92), him(-2.99)
    svg.box(2688, 430, 148, 42, 'Root: "I" (x_0)', sublabel="log P̂ = 0.00", fill=C_BLUE_DARK, stroke="#1E3A8A", size=11.6, sub_size=9.4)

    # Depth 1 nodes (0.60 + 0.28 + 0.07 = 0.95 <= 1.0)
    d1 = [
        (2524, '"do" (-0.51)', True),
        (2688, '"help" (-1.27)', True),
        (2852, '"see" (-2.66)', False),
    ]
    for nx, lbl, keep in d1:
        svg.arrow([(2688, 452), (nx, 502)], color_key="violet" if keep else "gray", width=1.9 if keep else 1.3, dash=None if keep else "4,3")
        svg.box(
            nx, 524, 144, 40, lbl,
            fill=C_EMERALD_DARK if keep else "#E2E8F0",
            text_color="#FFFFFF" if keep else C_SUBTLE,
            stroke="#065F46" if keep else "#94A3B8",
            size=11.0,
        )

    # Depth 2 nodes (under do: 0.55+0.30=0.85; under help: 0.55+0.18=0.73)
    d2 = [
        (2464, '"it" (-1.11)', 2524, True),
        (2606, '"this" (-1.71)', 2524, True),
        (2748, '"you" (-1.87)', 2688, True),
        (2890, '"him" (-2.99)', 2688, False),
    ]
    for nx, lbl, px, keep in d2:
        svg.arrow([(px, 544), (nx, 602)], color_key="violet" if keep else "gray", width=1.9 if keep else 1.3, dash=None if keep else "4,3")
        svg.box(
            nx, 624, 132, 40, lbl,
            fill=C_EMERALD_DARK if keep else "#E2E8F0",
            text_color="#FFFFFF" if keep else C_SUBTLE,
            stroke="#065F46" if keep else "#94A3B8",
            size=10.6,
        )

    # Depth 3 nodes (under it: 0.60+0.20=0.80 -> ? kept, now pruned; under this: 0.40; under you: 0.35)
    d3 = [
        (2464, '"?" (-1.62)', 2464, True),
        (2606, '"now" (-2.72)', 2464, False),
        (2748, '"?" (-2.63)', 2606, False),
        (2890, '"today" (-2.92)', 2748, False),
    ]
    for nx, lbl, px, keep in d3:
        svg.arrow([(px, 644), (nx, 702)], color_key="violet" if keep else "gray", width=1.9 if keep else 1.3, dash=None if keep else "4,3")
        svg.box(
            nx, 724, 132, 40, lbl,
            fill=C_EMERALD_DARK if keep else "#E2E8F0",
            text_color="#FFFFFF" if keep else C_SUBTLE,
            stroke="#065F46" if keep else "#94A3B8",
            size=10.6,
        )

    svg.text(2688, 788, "保留 Top-7 节点: ∑ exp(log p̂_sibling) ≤ 1，且父分 ≥ 子分 (前缀闭合)", size=11.2, weight="700", fill=C_VIOLET_DARK)

    # Right half: Exact 7x8 Tree Attention Mask matching ALL 7 retained nodes in Panel A!
    svg.rect(3002, 354, 522, 462, fill="#FFFFFF", stroke=C_VIOLET_DARK, stroke_width=1.5, rx=10)
    svg.text(3020, 376, "B. 扁平化 N=7 行 + 精确 Tree Attention Mask", size=12.6, weight="700", fill=C_VIOLET_DARK, anchor="start")

    nodes_short = ["Ctx", "I(0)", "do(1)", "hlp(2)", "it(3)", "ths(4)", "you(5)", "?(6)"]
    # Exact ancestor matrix for ALL 7 retained nodes: [0=I, 1=do->I, 2=help->I, 3=it->do, 4=this->do, 5=you->help, 6=?->it]
    mask_rows = [
        [1, 1, 0, 0, 0, 0, 0, 0],  # I(0)
        [1, 1, 1, 0, 0, 0, 0, 0],  # do(1)
        [1, 1, 0, 1, 0, 0, 0, 0],  # help(2)
        [1, 1, 1, 0, 1, 0, 0, 0],  # it(3)
        [1, 1, 1, 0, 0, 1, 0, 0],  # this(4)
        [1, 1, 0, 1, 0, 0, 1, 0],  # you(5) -> sees I, help, you!
        [1, 1, 1, 0, 1, 0, 0, 1],  # ?(6)   -> sees I, do, it, ?
    ]
    gx0, gy0 = 3098, 430
    cell = 40
    for c, hdr in enumerate(nodes_short):
        svg.text(gx0 + c * cell + cell / 2, gy0 - 15, hdr, size=9.4, weight="700", fill=C_MUTED, mono=True)
    row_lbls = ["I(0)", "do(1)", "hlp(2)", "it(3)", "ths(4)", "you(5)", "?(6)"]
    depths = ["p+0", "p+1", "p+1", "p+2", "p+2", "p+2", "p+3"]
    for r, (rl, dp) in enumerate(zip(row_lbls, depths)):
        svg.text(gx0 - 8, gy0 + r * cell + cell / 2, rl, size=9.8, weight="700", fill=C_INK, anchor="end", mono=True)
        for c, val in enumerate(mask_rows[r]):
            fl = C_BLUE if (c == 0) else (C_VIOLET if val else "#F1F5F9")
            svg.rect(gx0 + c * cell + 2, gy0 + r * cell + 2, cell - 4, cell - 4, fill=fl, stroke="#CBD5E1", stroke_width=1.0, rx=4)
            svg.text(gx0 + c * cell + cell / 2, gy0 + r * cell + cell / 2, "1" if val else "0", size=10.4, weight="700", fill="#FFFFFF" if val else "#94A3B8", mono=True)
        svg.text(gx0 + 8 * cell + 24, gy0 + r * cell + cell / 2, dp, size=10.0, weight="700", fill=C_ORANGE_DARK, mono=True)
    svg.text(gx0 + 8 * cell + 24, gy0 - 15, "pos", size=9.8, weight="700", fill=C_ORANGE_DARK, mono=True)

    svg.text_lines(
        3020, 728,
        [
            "• 7×8 掩码与左图 7 个绿色保留节点 1-to-1 完全对齐",
            "• 每节点仅见 Prefix KV + 自身祖先链，旁支兄弟互不可见",
            "• 同层不同分支共享同一深度 RoPE 位置 (pos = p + depth)",
        ],
        size=11.2, line_h=24.0, fill=C_INK,
    )

    # Bottom explanation strip of R1 (y=834..1038)
    svg.rect(2396, 834, 1128, 206, fill="#F8FAFC", stroke=C_PERI_DARK, stroke_width=1.4, rx=10)
    svg.text(2416, 856, "为什么动态树优于静态树 (EAGLE-1 / Medusa)？", size=13.4, weight="700", fill=C_PERI_DARK, anchor="start")
    svg.text_lines(
        2416, 882,
        [
            "1. 上下文自适应拓扑: 高确定性片段 (如代码/固定短语) 自动拉深为“瘦高树”，低确定性发散处自动摊宽为“矮胖树”。",
            "2. 置信度代理接受率: 沿用 EAGLE-2 发现——草稿路径概率与目标接受率高度正相关，用 ∑ log p̂ 排序可最大化期望接受长度 E[τ]。",
            "3. 固定验证预算 N (如 N = 32 / 60): 无论上下文难易，每次送入目标模型的行数固定，易于 CUDA Graph 捕获与批处理调度。",
            "4. 局限性: 树宽受限于串行展开步数 K，且每加深 1 层必须额外多串行调用 1 次 Draft Decoder + LM-Head。",
        ],
        size=11.8, line_h=26.0, fill=C_INK,
    )

    # =========================================================================
    # R2: Target 1-Pass Parallel Tree Verification & Lossless Acceptance (y=1084..1816)
    # =========================================================================
    svg.panel(
        2370, 1084, 1180, 732,
        "⑤ 目标并行验证与严格无损接受 (Exact Tree Verify & Commit)",
        color=C_TEAL_DARK,
        subtitle="Greedy Argmax & Stochastic Rejection Sampling 均严格保分布",
    )

    # Top: Greedy Verification Box (x=2396..2954, y=1134..1474)
    svg.rect(2396, 1134, 558, 340, fill=C_TEAL_LIGHT, stroke=C_TEAL_DARK, stroke_width=1.5, rx=10)
    svg.text(2414, 1156, "A. 贪婪解码验证 (Greedy · T = 0)", size=13.4, weight="700", fill=C_TEAL_DARK, anchor="start")

    svg.box(2675, 1214, 512, 54, "匹配条件: x̂_i == argmax p_target(· | x_{<t}, anc(i))", sublabel="从树根向下核对全部保留子节点: 命中唯一 argmax 即下潜", fill=C_TEAL, stroke=C_TEAL_DARK, size=11.8, sub_size=9.8)
    svg.text_lines(
        2414, 1258,
        [
            "• 步 0 (Root I): Target argmax = 'do' → 命中保留子节点 do(1) ✅",
            "• 步 1 (do):    Target argmax = 'it' → 命中保留子节点 it(3) ✅",
            "• 步 2 (it):    Target argmax = 'now' (仅保留 '?'，'now' 已被剪枝) → 终止!",
            "• Bonus 词: 直接收下 it(3) 行已算好的目标 argmax = 'now'!",
            "• 本轮产出: [do, it, now] 共 τ = m+1 = 3 词 (m=2 匹配草稿 + 1 目标词)",
            "• 无损性: 输出与纯 AR 贪婪一致 (仅浮点归约序 near-tie 抖动)。",
        ],
        size=11.2, line_h=25.0, fill=C_INK, mono=False,
    )

    # Top-Right: Exact Stochastic Verification for Deterministic Top-k Trees!
    svg.rect(2974, 1134, 550, 340, fill=C_EMERALD_LIGHT, stroke=C_EMERALD_DARK, stroke_width=1.5, rx=10)
    svg.text(2992, 1156, "B. 随机采样验证 (Stochastic · T > 0 · 确定性树精确验真)", size=13.0, weight="700", fill="#065F46", anchor="start")

    svg.box(3249, 1214, 504, 54, "确定性 Top-k 树精确法则 (SafeAILab 参考实现 · 无偏!)", sublabel="逐枚举子节点 x: 以 p(x) 接受; 拒绝则置 p(x)=0 并重归一化 p", fill=C_EMERALD_DARK, stroke="#065F46", size=11.4, sub_size=9.6)
    svg.text_lines(
        2992, 1258,
        [
            "• 关键区别: Top-k 树节点是确定性枚举而非从 p̂ 随机采样，不能用 min(1, p/p̂)!",
            "• 精确逐子验真 (等价于从 p 采样: 命中子节点则下潜，否则直接输出并停):",
            "  1) 抽 u ~ U(0,1)，若 u ≤ p(x) → 接受该子节点并下潜",
            "  2) 否则令 p(x) ← 0 并重归一化 p ← p / ∑ p，继续核对下个兄弟",
            "• 若所有保留子节点均被拒，则从剩余归一化 p 采样 1 词并终止",
            "• 严格保分布 (数学等价于 Target 原生采样 p)，且保底产出 ≥ 1 词。",
        ],
        size=11.1, line_h=25.0, fill=C_INK,
    )

    # Bottom: KV Cache Commit & Feature Extraction Step (y=1496..1794)
    svg.rect(2396, 1496, 1128, 298, fill="#FFFFFF", stroke=C_BLUE_DARK, stroke_width=1.6, rx=10)
    svg.text(2416, 1518, "C. 验证后状态提交 (区分产出序列 τ = m+1 与提交的 KV 输入行: 锚点 + m 个匹配草稿)", size=13.2, weight="700", fill=C_BLUE_DARK, anchor="start")

    steps_c = [
        (2582, "1. 紧致提交 Target KV", "提交本轮输入中的 (锚点 + m 匹配草稿)\n共 m+1 个已计算 KV 槽至逻辑尾部\n新 Bonus 词作下轮锚点 (尚无 KV 行)", C_RED_LIGHT, C_RED_DARK),
        (2960, "2. 抽取新 [l, m, h] 特征", "提取上述 m+1 个已验证位置的 3 层态\n经 fc_fuse → 得到新 g 序列\n供下轮 Step 1 与新锚点拼接", C_INDIGO_LIGHT, C_INDIGO_DARK),
        (3338, "3. 同步 Draft KV 状态", "将 Draft KV 截断至上次已确认尾部\n下轮 Step 1 补齐新确认前缀的 KV\n再进入新一轮 K 步串行展开", C_ORANGE_LIGHT, "#92400E"),
    ]
    for i, (cx_c, ttl, body, bg, fg) in enumerate(steps_c):
        svg.rect(cx_c - 166, 1546, 332, 224, fill=bg, stroke=fg, stroke_width=1.5, rx=10)
        svg.box(cx_c, 1574, 304, 36, ttl, fill=fg, stroke="none", size=12.0)
        svg.text(cx_c, 1676, body, size=11.6, weight="600", fill=C_INK)
        if i < 2:
            svg.arrow([(cx_c + 166, 1658), (cx_c + 210, 1658)], color_key="blue", width=2.2)

    # =========================================================================
    # R3: Latency Model & Dark-Slate Summary Card (x=2370..3550, y=1840..2496)
    # =========================================================================
    svg.panel(
        2370, 1840, 1180, 656,
        "⑥ 延迟模型、性能边界与核心定位 (Latency & Positioning)",
        color=C_INK,
        subtitle="高单步接受率 vs. 串行草稿深度上限",
    )

    # Top latency formula & comparison box (y=1890..2150)
    svg.rect(2396, 1890, 1128, 250, fill="#F8FAFC", stroke="#94A3B8", stroke_width=1.5, rx=10)
    svg.box(
        2960, 1934, 1080, 50,
        "单 Token 有效延迟:  L = ( K · T_draft_step + T_verify(N) ) / τ(K, N)",
        sublabel="加速比 S = T_AR / L = τ / (c_verify(N) + K · T_draft_step / T_AR)",
        fill=C_BLUE_DARK, stroke="#1E3A8A", size=13.6, sub_size=10.8,
    )

    svg.text_lines(
        2416, 1978,
        [
            "• 强项 (高接受率 + 通用性强): 依托三层特征融合 [l, m, h] 与 TTT，草稿每步接受率极高 (α ≈ 0.88–0.92)，",
            "  无需改动目标模型结构，广泛适配稠密/MoE/推理模型，典型端到端加速比达 3.5×–6.5× (Batch=1)。",
            "• 瓶颈 1 (串行草稿延迟 T_draft ∝ K): 展开深度 K 越大，1L Decoder + Draft LM-Head 必须串行跑 K 次 Kernel Launch，",
            "  当 K > 6~8 时草稿耗时不可忽略——这正是 DFlash2 / DSpark 转向“1 次并行块草稿”的直接动因！",
            "• 瓶颈 2 (高并发 Batching): 树节点数 N 随 Batch 线性放大，Verify 转为计算/Attention 受限，需动态收缩树宽与深度。",
        ],
        size=11.8, line_h=27.5, fill=C_INK,
    )

    # Signature Dark-Slate Summary Card (y=2164..2472)
    svg.rect(2396, 2164, 1128, 308, fill="#1E293B", stroke="#0F172A", stroke_width=1.6, rx=12)
    svg.text(2420, 2192, "EAGLE-3 推理核心要点速览 (Key Takeaways)", size=15.0, weight="700", fill="#FDE68A", anchor="start")

    left_notes = [
        "1. 多层特征融合 (fc_fuse: 3d → d):",
        "   抽目标模型浅/中/深三层 [l, m, h] 融合为 g，取代单一顶层特征。",
        "2. 2d→QKV + pre-norm 自反馈 + TTT:",
        "   Step 1 用 g ⊕ e_anchor；后续用 final_norm 前的 a_{s−1} ⊕ e_{x̂}。",
        "3. 去掉特征回归损失 (No L_reg):",
        "   将 Target logits 投至 V_draft 重归一化后算多步 KL，持续 Scaling。",
    ]
    right_notes = [
        "4. 词表裁剪 + d2t 偏移表 (INT64 ~256 KB):",
        "   V_draft (32K) 替代全词表 LM-Head，单步权重字节比缩小 ~2.6×。",
        "5. 上下文感知动态树 (确定性树精确验真):",
        "   Greedy 沿 argmax 走，Sampling 以 p(x) 逐子验真并重归一化。",
        "6. 与并行草稿器 (DFlash2 / DSpark) 对比:",
        "   EAGLE-3 胜在串行精准条件建模；DFlash2/DSpark 胜在 1-Pass 骨干。",
    ]
    svg.text_lines(2420, 2224, left_notes, size=12.0, line_h=34.0, fill="#F8FAFC")
    svg.text_lines(2978, 2224, right_notes, size=12.0, line_h=34.0, fill="#F8FAFC")


def draw_footer(svg: SVGBuilder) -> None:
    svg.text(
        W / 2,
        2532,
        "References: Li et al., EAGLE-3: Scaling up Inference Acceleration of LLMs via Training-Time Test (arXiv:2503.01840) · SpecPilot (arXiv:2611.02501) · vLLM / SGLang EAGLE-3 Speculator",
        size=13.0,
        weight="500",
        fill=C_SUBTLE,
    )


def build_svg() -> str:
    svg = SVGBuilder(W, H)
    draw_header_and_timeline(svg)
    draw_left_column(svg)
    draw_center_spine(svg)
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
    svg_path = out_dir / "eagle3_inference_architecture.svg"
    png_path = out_dir / "eagle3_inference_architecture.png"
    jpg_path = out_dir / "eagle3_inference_architecture.jpg"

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

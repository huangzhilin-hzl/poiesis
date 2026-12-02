#!/usr/bin/env python3
"""Generate publication-grade DFlash2 speculative decoding inference diagram (SVG + high-res PNG/JPG).

Style modeled after the Inkling-2-Mini / DeepSeek-V4.1-Flash architecture diagrams:
- Clean white background, vibrant semantic color-coded modules, trapezoid projections,
  red KV cache blocks with pink token-slot bars, dashed zoom-out connectors, and exact
  tensor shapes, equations, and Stock-chain vs. SpecPilot-tree accounting grounded in:
  - Chen et al., "DFlash: Block Diffusion for Flash Speculative Decoding" (ICML 2026)
  - Inco AI, "DFlash 2: Keep Drafting Parallel" (2026)
  - SpecPilot (arXiv:2611.02501 §2.2, §3.1, §4.2, §6.4)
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
            x, y, w, h, fill=fill, stroke=color, stroke_width=2.2, rx=14, dash=dash, layer="panels"
        )
        self.text(x + 18, y + 24, title, size=title_size, weight="700", fill=color, anchor="start", layer="labels")
        if subtitle:
            self.text(x + w - 18, y + 24, subtitle, size=12.6, weight="600", fill=C_MUTED, anchor="end", layer="labels")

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
        self.rect(x, y, w, h, fill=fill, stroke=stroke, stroke_width=stroke_width, rx=rx, dash=dash, layer=layer)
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
                self.text(cx, cur_y, sn, size=sub_size, weight="500", fill=sub_color or text_color, layer="labels")
                cur_y += s_gap
        elif len(label_lines) > 1:
            l_gap = size * 1.32
            start_y = cy - (len(label_lines) - 1) * l_gap / 2
            for idx_l, ln in enumerate(label_lines):
                self.text(cx, start_y + idx_l * l_gap, ln, size=size, weight=weight, fill=text_color, layer="labels")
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
            self.text(cx, cy, "⊙", size=r * 1.28, weight="800", fill=sym_color, layer="labels")
        elif op == "dot":
            self.text(cx, cy, "⟨·⟩", size=r * 0.9, weight="800", fill=sym_color, layer="labels")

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
        bar_h: float = 28,
        left_n: int = 3,
        right_n: int = 2,
        fill: str = C_PINK_BAR,
        stroke: str = "#7F1D1D",
        gap: float = 2,
        dots_w: float = 24,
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
            cx, cy, bw, h, text, fill=fill, text_color=text_color, stroke=stroke,
            stroke_width=1.2 if stroke != "none" else 0, rx=rx, size=size, weight="700",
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
        "DFlash2 投机解码推理原理全景图 (Block-Diffusion Parallel Drafter · Two-Tap Dynamic Conv · Low-Rank Selector Lattice)",
        size=31.5,
        weight="800",
        fill="#0F172A",
    )

    pills = [
        ("Paradigm: 1-Pass Block-Diffusion Backbone (B Slots → B−1 Drafts)", "#DBEAFE", "#1D4ED8"),
        ("Target Tap: target_layer_ids → Per-Layer Context KV Injection", "#FEF3C7", "#B45309"),
        ("Anti-Decay Backbone: Bidirectional Block Attn + 4× Two-Tap Conv", "#E0E7FF", "#3730A3"),
        ("Pairwise Lattice: Anchor x_0 (1×16) + (B−2)×(16×16) Selector", "#DCFCE7", "#166534"),
        ("Stock Chain vs. SpecPilot Tree: τ 4.25 → 6.25 (+47.1%, Oracle 8.20)", "#FCE7F3", "#9D174D"),
    ]
    pill_ws = [480, 462, 470, 466, 474]
    gap = 14
    total_w = sum(pill_ws) + gap * (len(pills) - 1)
    x = (W - total_w) / 2
    for (txt, bg, fg), pw in zip(pills, pill_ws):
        svg.box(
            x + pw / 2, 88, pw, 30, txt,
            fill=bg, text_color=fg, stroke=fg, stroke_width=1.0, rx=15, size=12.4, weight="700",
        )
        x += pw + gap

    # Full-width 1-Round Timeline Strip (y=118..284)
    sx, sy, sw, sh = 50, 118, 3500, 166
    svg.rect(sx, sy, sw, sh, fill="#F8FAFC", stroke="#CBD5E1", stroke_width=1.6, rx=12, layer="panels")
    svg.text(
        sx + 18,
        sy + 19,
        "单轮 DFlash2 推理时间轴 (Keep Drafting Parallel: 1 次并行块前向产出 B−1 草稿位 + 1 次并行词格打分 → 原版单链 / SpecPilot 条件宽树 → 目标 1 次精确验证)",
        size=13.5,
        weight="700",
        fill=C_INK,
        anchor="start",
    )

    cy = sy + 86
    bh = 52

    svg.box(
        260, cy, 360, bh,
        "Target Pass r−1 (Context Tap)",
        sublabel="抽 target_layer_ids → 写每层 Context KV · 锚点 x_0",
        fill=C_BLUE, stroke=C_BLUE_DARK, size=12.6, sub_size=10.0,
    )
    svg.draw_bracket(80, 440, "Stage 0 · Target Context KV", C_BLUE_DARK, sy + 48)
    svg.arrow([(440, cy), (496, cy)], color_key="blue", width=2.2)

    svg.box(
        816, cy, 636, bh,
        "1-Pass Parallel Block Backbone ([x_0, MASK_1..MASK_{B−1}])",
        sublabel="L_draft 层双向块注意力 + 4× Two-Tap 动态卷积 → 后 B−1 槽经 LM-Head 出 Top-16 C_t, U_t",
        fill=C_ORANGE, stroke=C_ORANGE_DARK, size=12.6, sub_size=9.9,
    )
    svg.draw_bracket(498, 1134, "Stage 1 · 1-Pass Parallel Backbone (Constant Pass Count)", C_ORANGE_DARK, sy + 48)
    svg.badge(816, sy + 128, "骨干仅 1 次前向 (无 K 次串行 Launch；LM-Head 仍随 B 线性计算)", fill=C_ORANGE_LIGHT, text_color="#92400E", stroke=C_ORANGE_DARK, w=416, h=20, size=10.0)
    svg.arrow([(1134, cy), (1192, cy)], color_key="orange", width=2.2)

    svg.box(
        1456, cy, 524, bh,
        "1-Pass Parallel Low-Rank Selector (r = 256)",
        sublabel="t=1 锚点行 [1,16] + t=2..B−1 并行 [B−2, 16, 16] → 完整词格",
        fill=C_VIOLET, stroke=C_VIOLET_DARK, size=12.4, sub_size=9.9,
    )
    svg.draw_bracket(1194, 1718, "Stage 2 · Pairwise Lattice Scoring", C_VIOLET_DARK, sy + 48)
    svg.badge(1456, sy + 128, "Top-16 索引访存仅占 ~1% · 消除“of problem”拼词冲突", fill=C_VIOLET_LIGHT, text_color=C_VIOLET_DARK, stroke=C_VIOLET_DARK, w=346, h=20, size=10.0)
    svg.arrow([(1718, cy), (1774, cy)], color_key="violet", width=2.2)

    svg.box(
        2042, cy, 532, bh,
        "Stock Single Chain  vs.  Best-First Wide Tree",
        sublabel="Stock: 贪心/采样 1 条链 (B−1 草稿)  |  SpecPilot: 条件 log_softmax 宽树 (N=32/63)",
        fill=C_ROSE, stroke=C_ROSE_DARK, size=12.4, sub_size=9.8,
    )
    svg.draw_bracket(1776, 2308, "Stage 3 · Chain / Tree Extraction", C_ROSE_DARK, sy + 48)
    svg.badge(2042, sy + 128, "回放单链 τ=4.25 → 宽树 τ=6.25 (+47.1% · Oracle 8.20)", fill=C_ROSE_LIGHT, text_color=C_ROSE_DARK, stroke=C_ROSE_DARK, w=352, h=20, size=10.0)
    svg.arrow([(2308, cy), (2364, cy)], color_key="rose", width=2.2)

    svg.box(
        2704, cy, 676, bh,
        "Target Pass r · 1-Pass Exact Verify (KV Tree Attn / Hybrid GDN TreeWY)",
        sublabel="单请求读权重占 >80% (1→64 行 GEMM 仅 +0.7ms) → 产出 τ = m+1 ∈ [1, B] 词 (含 1 目标词)",
        fill=C_TEAL, stroke=C_TEAL_DARK, size=12.5, sub_size=9.8,
    )
    svg.draw_bracket(2366, 3042, "Stage 4 · Exact Target Verification (Lossless)", C_TEAL_DARK, sy + 48)
    svg.arrow([(3042, cy), (3100, cy)], color_key="teal", width=2.2)

    svg.box(
        3308, cy, 412, bh,
        "Commit (Anchor + m) KV & Context KV",
        sublabel="提交 m+1 输入行隐藏态；新 Bonus 词作下轮锚点",
        fill=C_EMERALD_DARK, stroke="#065F46", size=12.2, sub_size=9.8,
    )
    svg.draw_bracket(3102, 3514, "Stage 5 · Commit & Loop", "#065F46", sy + 48)

    legend_items = [
        (C_BLUE, C_BLUE_DARK, "Target 多层隐藏特征 + 每层 Context KV 注入"),
        (C_ORANGE, C_ORANGE_DARK, "1-Pass 双向块扩散骨干 + Two-Tap 动态卷积"),
        (C_VIOLET, C_VIOLET_DARK, "低秩双线性选择器 (r=256) → 16×16 词格"),
        (C_ROSE, C_ROSE_DARK, "Stock 单链游走 vs. SpecPilot 条件最优优先宽树"),
        (C_TEAL, C_TEAL_DARK, "Target 1-Pass 精确验证 (含混合架构 GDN 状态)"),
        (C_EMERALD_DARK, "#065F46", "严格无损接受 τ 词 + Bonus 词"),
    ]
    lx = sx + 22
    ly = sy + 152
    for fill, stroke, lbl in legend_items:
        svg.rect(lx, ly - 7, 14, 14, fill=fill, stroke=stroke, stroke_width=1.2, rx=3)
        svg.text(lx + 20, ly, lbl, size=11.3, weight="600", fill=C_INK, anchor="start")
        est_w = sum(11.6 if ord(ch) > 127 else 6.4 for ch in lbl)
        lx += 20 + est_w + 22


def draw_left_column(svg: SVGBuilder) -> None:
    # =========================================================================
    # L1: Failure Modes of Pure Parallel Drafting & Two-Tap Dynamic Conv (y=304..1000)
    # =========================================================================
    svg.panel(
        50, 304, 1180, 696,
        "① 纯并行草稿的缺陷与 4× Two-Tap 局部动态卷积 (Anti-Decay Backbone)",
        color=C_ORANGE_DARK,
        subtitle="解决不同续写模式拼词冲突 + 消除块尾部后缀衰减 (~3% 参数)",
    )

    # Top half: Failure modes (y=354..632)
    svg.rect(76, 354, 548, 276, fill=C_RED_LIGHT, stroke=C_RED_DARK, stroke_width=1.5, rx=10, dash="6,4")
    svg.text(94, 376, "问题 A: 多模式续写拼词冲突 (Cross-Mode Collision)", size=13.2, weight="700", fill=C_RED_DARK, anchor="start")

    # Mathematically valid collision example: P("of course")=0.40, P("no problem")=0.44, P("of that")=0.16
    # Marginals: Pos 1 P(of)=0.56 > P(no)=0.44; Pos 2 P(problem)=0.44 > P(course)=0.40 -> picks "of problem"!
    svg.box(214, 434, 212, 42, '续写 1: "of" → "course"', sublabel="联合概率 = 0.40 (+ 'of that' 0.16)", fill="#FFFFFF", text_color=C_INK, stroke=C_BLUE_DARK, size=11.2, sub_size=9.0)
    svg.box(468, 434, 212, 42, '续写 2: "no" → "problem"', sublabel="联合概率 = 0.44", fill="#FFFFFF", text_color=C_INK, stroke=C_BLUE_DARK, size=11.2, sub_size=9.2)
    svg.arrow([(214, 456), (340, 492)], color_key="red")
    svg.arrow([(468, 456), (340, 492)], color_key="red")
    svg.box(340, 520, 488, 52, '独立边际 Top-1 拼出错误组合: "of problem" ❌', sublabel="边际 Pos1: of(0.56)>no(0.44) · Pos2: problem(0.44)>course(0.40) → 立刻截断!", fill=C_RED, stroke=C_RED_DARK, size=11.8, sub_size=9.4)
    svg.text(350, 594, "根因: 并行前向产出边际分布 p(x_t|ctx)，缺少相邻条件 p(x_t|x_{t−1}, ctx)!", size=11.6, weight="700", fill=C_RED_DARK)

    svg.rect(646, 354, 558, 276, fill=C_ORANGE_LIGHT, stroke=C_ORANGE_DARK, stroke_width=1.5, rx=10, dash="6,4")
    svg.text(664, 376, "问题 B: 块尾部后缀衰减 (Suffix Decay · 示意趋势)", size=13.2, weight="700", fill="#92400E", anchor="start")

    # Mini decay bar chart across positions 1..8 (illustrative trend)
    bar_heights = [94, 84, 72, 60, 48, 36, 26, 18]
    bar_heights_d2 = [96, 90, 82, 74, 65, 56, 48, 40]
    bx0, by_base = 696, 548
    for idx in range(8):
        x_b = bx0 + idx * 58
        h1 = bar_heights[idx]
        svg.rect(x_b, by_base - h1, 20, h1, fill="#FDBA74", stroke=C_ORANGE_DARK, stroke_width=1.0, rx=3)
        h2 = bar_heights_d2[idx]
        svg.rect(x_b + 23, by_base - h2, 20, h2, fill=C_EMERALD_DARK, stroke="#065F46", stroke_width=1.0, rx=3)
        svg.text(x_b + 21, by_base + 14, f"M{idx+1}", size=10.4, weight="700", fill=C_MUTED, mono=True)
    svg.rect(942, 402, 12, 12, fill="#FDBA74", stroke=C_ORANGE_DARK, stroke_width=1.0, rx=2)
    svg.text(960, 408, "DFlash-1 示意", size=10.4, weight="600", fill=C_INK, anchor="start")
    svg.rect(1058, 402, 12, 12, fill=C_EMERALD_DARK, stroke="#065F46", stroke_width=1.0, rx=2)
    svg.text(1076, 408, "DFlash-2 (示意)", size=10.4, weight="700", fill="#065F46", anchor="start")
    svg.text(925, 594, "靠后 MASK 距锚点越远，仅靠全局注意力难以维系相邻词位局部耦合", size=11.4, weight="600", fill="#92400E")

    # Bottom half: Complete 4-Conv Two-Tap Local Dynamic Depthwise Convolution trace (y=650..980)
    svg.rect(76, 650, 1128, 330, fill="#FFFFFF", stroke=C_GREEN_DARK, stroke_width=1.6, rx=10)
    svg.text(96, 674, "DFlash2 骨干升级: 每层 4 处独立 Two-Tap 动态深度卷积 (分别包夹 Attn 与 MLP 前后 · 残差在外层)", size=13.4, weight="700", fill=C_GREEN_DARK, anchor="start")

    # All 7 horizontal blocks: Input -> Pre-Attn Conv -> Attn -> Post-Attn Conv (+res) -> Pre-MLP Conv -> MLP -> Post-MLP Conv (+res)
    cy_c = 762
    conv_nodes = [
        (140, 102, "Input x", "[B, d]", C_BLUE_LIGHT, C_BLUE_DARK, C_BLUE_DARK),
        (282, 134, "Pre-Attn\nTwo-Tap", "独立卷积 #1", C_GREEN, "#FFFFFF", C_GREEN_DARK),
        (444, 142, "Bidirectional\nBlock Attn", "Ctx KV+Block", C_ORANGE, "#FFFFFF", C_ORANGE_DARK),
        (606, 134, "Post-Attn\nTwo-Tap", "卷积 #2 (+res)", C_GREEN, "#FFFFFF", C_GREEN_DARK),
        (766, 134, "Pre-MLP\nTwo-Tap", "独立卷积 #3", C_GREEN, "#FFFFFF", C_GREEN_DARK),
        (926, 138, "SwiGLU\nMLP", "d→d_ff→d", C_INDIGO, "#FFFFFF", C_INDIGO_DARK),
        (1088, 138, "Post-MLP\nTwo-Tap", "卷积 #4 (+res)", C_GREEN, "#FFFFFF", C_GREEN_DARK),
    ]
    for idx, (nx, nw, lbl, sub, fl, tc, st) in enumerate(conv_nodes):
        svg.box(nx, cy_c, nw, 68, lbl, sublabel=sub, fill=fl, text_color=tc, stroke=st, size=11.0, sub_size=9.2)
        if idx < len(conv_nodes) - 1:
            nx_next = conv_nodes[idx + 1][0] - conv_nodes[idx + 1][1] / 2
            svg.arrow([(nx + nw / 2, cy_c), (nx_next - 2, cy_c)], color_key="green" if idx in (0, 2, 3, 5) else "blk", width=1.8)

    svg.rect(96, 822, 1088, 138, fill=C_GREEN_LIGHT, stroke=C_GREEN_DARK, stroke_width=1.3, rx=8)
    svg.text_lines(
        114, 836,
        [
            "• 数学形式 (严格不越过块边界 [0..B−1]):  y_t = x_t + w_{t,0}(x_t) ⊙ x_t + w_{t,1}(x_t) ⊙ x_{t−1}  (t = 0 处左侧补零)",
            "• 4 处独立卷积系数 + 外层 Transformer 残差: Pre/Post-Attn 与 Pre/Post-MLP 各自独立参数化，零初始化以原版 DFlash 为起点。",
            "• 极低代价缓解后缀衰减: 仅增加 ~3% 草稿骨干参数，将短程相邻位置耦合从主 Attention 卸载，显著抬升块中后段预测质量。",
            "• 保持完全块内并行: 一次 kernel launch 完成全部 B 个位置的双抽头卷积，无任何串行依赖。",
        ],
        size=11.4, line_h=28.0, fill=C_INK,
    )

    # =========================================================================
    # L2: Per-Layer Context KV Injection & Non-Causal Block Mask (y=1024..1760)
    # =========================================================================
    svg.panel(
        50, 1024, 1180, 736,
        "② 每层目标 Context KV 注入与块内双向注意力掩码 (DFlash Core)",
        color=C_BLUE_DARK,
        subtitle="防止深层稀释目标信号 · 锚点+掩码全互联去噪",
    )

    # Top: Context KV Injection Flow (y=1076..1358)
    svg.rect(76, 1076, 1128, 276, fill=C_BLUE_LIGHT, stroke=C_BLUE_DARK, stroke_width=1.5, rx=10)
    svg.text(96, 1098, "A. 多层目标隐藏特征提取 → 投影注入每一层草稿的 K / V (而非仅注入第 0 层)", size=13.4, weight="700", fill=C_BLUE_DARK, anchor="start")

    svg.box(212, 1218, 232, 140, "Frozen Target LLM\ntarget_layer_ids", sublabel="均匀采样 M 层隐藏态\n(如 [5, 19, 33, 47, 61])\n输出 [T_acc, M·d]", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.4, sub_size=10.0)
    svg.arrow([(328, 1218), (376, 1218)], color_key="blue", width=2.2)

    svg.trap(496, 1218, 224, 178, 96, "fc_ctx + RMSNorm", sublabel="[M·d → d]\n融合多层目标上下文 ctx", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.4, sub_size=10.0)
    svg.arrow([(608, 1218), (656, 1218)], color_key="indigo", width=2.2)

    # Fan-out to L_draft layers Context KV caches
    for idx, (ly_k, lbl_k) in enumerate([(1148, "Layer 0 Context KV"), (1218, "Layer 1..L−2 Context KV"), (1288, "Layer L−1 Context KV")]):
        svg.box(804, ly_k, 236, 46, lbl_k, sublabel="kv_proj_ctx(ctx) → K_ctx, V_ctx", fill="#FFFFFF", text_color=C_INDIGO_DARK, stroke=C_INDIGO_DARK, size=11.6, sub_size=9.4)
        svg.arrow([(656, 1218), (674, ly_k), (684, ly_k)], color_key="indigo", width=1.8)
        svg.arrow([(922, ly_k), (968, ly_k)], color_key="red", width=1.8)

    svg.rect(970, 1126, 214, 186, fill=C_RED_LIGHT, stroke=C_RED_DARK, stroke_width=1.6, rx=10)
    svg.text(1077, 1152, "Persistent Draft\nContext KV Cache", size=12.2, weight="700", fill=C_RED_DARK)
    svg.kv_slots(1077, 1208, bar_w=12, bar_h=28, left_n=4, right_n=2, dots_w=24)
    svg.text(1077, 1266, "仅随已接受前缀追加\n草稿层深 4–8 层\n也不稀释目标上下文!", size=10.6, weight="600", fill=C_INK)

    # Bottom: Non-Causal Block Attention Mask comparison (y=1374..1738)
    svg.rect(76, 1374, 1128, 364, fill="#FFFFFF", stroke=C_ORANGE_DARK, stroke_width=1.6, rx=10)
    svg.text(96, 1398, "B. 注意力计算结构: Q 仅来自当前块 [B, d]，K / V = Concat([Prefix Context KV (L_ctx), Block KV (B)])", size=13.2, weight="700", fill=C_ORANGE_DARK, anchor="start")

    # Mask Grid (4 rows x 8 cols: 4 Context Prefix + 4 Block slots [x_0, M1, M2, M3])
    col_hdrs = ["C1", "C2", "C3", "C4", "x_0", "M1", "M2", "M3"]
    row_hdrs = ["x_0", "M1", "M2", "M3"]
    gx0, gy0, cs = 174, 1468, 48
    svg.draw_bracket(gx0, gx0 + 4 * cs, "Prefix Context KV (L_ctx)", C_BLUE_DARK, gy0 - 24)
    svg.draw_bracket(gx0 + 4 * cs + 4, gx0 + 8 * cs, "Current Block (Bidirectional)", C_ORANGE_DARK, gy0 - 24)

    for c, h_lbl in enumerate(col_hdrs):
        svg.text(gx0 + c * cs + cs / 2, gy0 - 8, h_lbl, size=10.4, weight="700", fill=C_BLUE_DARK if c < 4 else C_ORANGE_DARK, mono=True)
    for r, r_lbl in enumerate(row_hdrs):
        svg.text(gx0 - 12, gy0 + r * cs + cs / 2, r_lbl, size=11.0, weight="700", fill=C_INK, anchor="end", mono=True)
        for c in range(8):
            fl = C_BLUE if c < 4 else C_ORANGE
            svg.rect(gx0 + c * cs + 3, gy0 + r * cs + 3, cs - 6, cs - 6, fill=fl, stroke="#FFFFFF", stroke_width=1.2, rx=6)
            svg.text(gx0 + c * cs + cs / 2, gy0 + r * cs + cs / 2, "1", size=12.0, weight="700", fill="#FFFFFF", mono=True)

    # Side callout next to mask explaining Q/K/V asymmetry & block diffusion denoising
    svg.rect(594, 1446, 588, 266, fill="#FFF8EB", stroke=C_ORANGE_DARK, stroke_width=1.4, rx=10)
    svg.text(614, 1470, "与标准自回归掩码的本质区别:", size=13.2, weight="700", fill="#92400E", anchor="start")
    svg.text_lines(
        614, 1496,
        [
            "1. 历史前缀 (蓝色 4 列): 块内所有位置 (x_0 与 M1..M_{B−1}) 均完整读取",
            "   目标模型注入的 Context KV，且本轮结束后仅保留被接受词的 Context KV。",
            "2. 块内全双向 (橙色 B×B 满 1 矩阵): 与 AR 下三角掩码不同，M1 能看见",
            "   M2..M_{B−1}，M_{B−1} 也能看见 x_0 与 M1，单次前向完成“块扩散去噪”。",
            "3. 零临时块 KV 污染: 块内临时 Block KV 用完即弃，不写入持久 Cache。",
            "4. 灵活性: 训练块长为 8 时，推理期可外推至 16 位置生成更深词格 (§4.2)。",
        ],
        size=11.4, line_h=27.5, fill=C_INK,
    )
    svg.text(366, 1694, "全 1 块注意力掩码 (对比 AR 下三角仅左下角为 1)", size=11.4, weight="700", fill=C_ORANGE_DARK)

    # =========================================================================
    # L3: Low-Rank Bilinear Selector Architecture (x=50..1230, y=1784..2496)
    # =========================================================================
    svg.panel(
        50, 1784, 1180, 712,
        "③ 低秩双线性候选选择器 (Low-Rank Pairwise Selector · r = 256)",
        color=C_VIOLET_DARK,
        subtitle="t=1 锚点行 [1,16] + t=2..B−1 并行 [B−2, 16, 16] · 仅按 Top-16 查表",
    )

    # Formula Banner
    svg.box(
        640, 1858, 1124, 62,
        "条件转移打分:   S_t(a, b) = U_t(b) + ⟨ A[a] ⊙ H(h_t),  B[b] ⟩   (t=1: a = 锚点 x_0;  t=2..B−1: a ∈ C_{t−1}, b ∈ C_t)",
        sublabel="U_t(b): 骨干基础分  |  A, B ∈ ℝ^{V×r} 词表码本 (2Vr 参数, 随 V 缩放)  |  H(h_t) ∈ ℝ^r 隐藏态门控 (低访存)",
        fill=C_VIOLET_DARK, stroke="#4C1D95", size=12.8, sub_size=10.4,
    )

    # Exact Tensor Compute Flow Diagram (y=1910..2304)
    svg.rect(76, 1908, 1128, 396, fill=C_VIOLET_LIGHT, stroke=C_VIOLET_DARK, stroke_width=1.5, rx=10)

    # Left column inputs (3 sources)
    svg.box(224, 1986, 260, 68, "前位置候选 (t=1 为 x_0)", sublabel="查表 Codebook A [V, 256]\nt=1:[1,256] | t≥2:[B−2,16,256]", fill=C_BLUE, stroke=C_BLUE_DARK, size=11.6, sub_size=9.4)
    svg.box(224, 2106, 260, 68, "后 B−1 槽草稿隐状态 h_t", sublabel="线性投影 H: [d → 256]\n→ gate H(h_t) [B−1, 1, 256]", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=11.6, sub_size=9.5)
    svg.box(224, 2226, 260, 68, "当前位置 Top-16 词 ID: C_t", sublabel="查表 Codebook B [V, 256]\n→ B_curr [B−1, 16, 256]", fill=C_TEAL, stroke=C_TEAL_DARK, size=11.6, sub_size=9.5)

    # Elementwise multiply A_prev ⊙ H(h_t)
    svg.arrow([(354, 1986), (434, 1986), (434, 2026)], color_key="blue", width=2.0)
    svg.arrow([(354, 2106), (434, 2106), (434, 2066)], color_key="orange", width=2.0)
    svg.circle_op(434, 2046, 18, "mul", fill=C_VIOLET_DARK, stroke="#4C1D95")
    svg.text(516, 2010, "上下文调制前词向量\n[B−2, 16, 256]", size=10.0, mono=True, weight="700", fill=C_VIOLET_DARK)

    # Batched Matmul [B-2, 16, 256] x [B-2, 256, 16] -> [B-2, 16, 16]
    svg.arrow([(452, 2046), (576, 2046), (576, 2103)], color_key="violet", width=2.2)
    svg.arrow([(354, 2226), (576, 2226), (576, 2193)], color_key="teal", width=2.2)
    svg.box(656, 2148, 226, 86, "Batched GEMM\n(16×256) × (256×16)", sublabel="t=1 算根行 [1,16]; t=2..B−1\n并行算出偏置 ΔS [B−2,16,16]", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=12.0, sub_size=9.5)

    # Plus unary base logit U_t(b)
    svg.box(886, 2006, 236, 60, "Unary Base Logits U_t", sublabel="后 B−1 槽 Top-16 [B−1,1,16]\n广播加到每行 b 列", fill=C_BLUE_DARK, stroke="#1E3A8A", size=11.6, sub_size=9.5)
    svg.arrow([(769, 2148), (868, 2148)], color_key="violet", width=2.2)
    svg.arrow([(886, 2036), (886, 2130)], color_key="blue", width=2.2)
    svg.circle_op(886, 2148, 18, "plus", fill=C_EMERALD_DARK, stroke="#065F46")
    svg.arrow([(904, 2148), (944, 2148)], color_key="emerald", width=2.2)

    svg.box(1066, 2148, 238, 128, "Candidate Lattice\n[1,16] + [B−2,16,16]", sublabel="• 首列锚点 x_0 起步 (1×16)\n• 后 B−2 跳各 256 条边\n• Top-16 查表耗时仅 ~1%!", fill=C_EMERALD_DARK, stroke="#065F46", size=12.2, sub_size=10.0)

    # Bottom takeaway bullets in L3 (y=2320..2476)
    svg.rect(76, 2320, 1128, 156, fill="#FFFFFF", stroke=C_VIOLET_DARK, stroke_width=1.4, rx=10)
    svg.text_lines(
        96, 2338,
        [
            "• Top-16 剪枝与召回: 相比 |V|×|V| 全词表配对，每列只算 Top-16 (16×16=256 对)；Inco Table 1 实测 Top-16 召回随位置从 ~98% 缓降至末位 87.8%。",
            "• 存储参数 vs. 运行访存: 两张 [V, 256] 码本参数为 2Vr (大词表 150K 约 77M，Qwen3.8-27B 含投影约 128M)，但每槽仅查 16 行，实际访存极轻！",
            "• 梯度可流初始化: 双线性项 ⟨A⊙H, B⟩ 不能将 A 与 B 同时零初始化 (否则梯度全零)，通常仅零初始化门控/输出侧使训练平滑起步。",
            "• 首步锚点初始化: 第 1 个草稿位前驱固定为已验证锚点 x_0 (单行 [1,16] 得分)，既是 Stock 单链起点，也是最优优先树根节点出边。",
        ],
        size=11.1, line_h=30.0, fill=C_INK,
    )


def draw_center_spine(svg: SVGBuilder) -> None:
    cx = 1800
    svg.panel(
        1270, 304, 1060, 2192,
        "DFlash2 端到端并行草稿与树验证主干数据流 (Bottom → Top)",
        color=C_ORANGE_DARK,
        fill="#FFFFFF",
        subtitle="1-Pass Parallel Block Backbone + 16×16 Lattice + Exact Verify",
    )

    # =========================================================================
    # Top: Stage 4 Target 1-Pass Exact Verification (y=350..670)
    # =========================================================================
    svg.rect(1306, 350, 988, 318, fill=C_TEAL_LIGHT, stroke=C_TEAL_DARK, stroke_width=2.0, rx=12)
    svg.text(1326, 374, "STAGE 4 · 目标大模型单次精确并行验证 (Exact Pass · Lossless)", size=14.4, weight="700", fill=C_TEAL_DARK, anchor="start")

    svg.box(
        cx, 434, 880, 60,
        "Emit τ = m+1 ∈ [1, B] Tokens (m 个匹配草稿 + 1 个目标 Bonus/纠错词)",
        sublabel="单请求下读目标权重占 >80% 耗时，多验 32~63 个树节点近乎零额外延迟 → 回放接受长度 +47.1% (4.25→6.25)!",
        fill=C_EMERALD_DARK, stroke="#065F46", size=12.6, sub_size=10.2,
    )
    svg.arrow([(cx, 496), (cx, 466)], color_key="emerald", width=2.2)

    svg.box(
        cx, 536, 880, 72,
        "Frozen Target LLM (1 Forward Pass · N Verify Rows)",
        sublabel="Standard Attention: Tree Attention Mask  |  Hybrid Target (如 Qwen3.8-27B GDN): Path / TreeWY 循环状态验证",
        fill=C_TEAL, stroke=C_TEAL_DARK, size=13.4, sub_size=10.4,
    )

    svg.rect(1344, 616, 420, 42, fill="#FFFFFF", stroke=C_RED_DARK, stroke_width=1.4, rx=8)
    svg.text(1432, 637, "Target KV / GDN State", size=11.4, weight="700", fill=C_RED_DARK)
    svg.kv_slots(1632, 637, bar_w=11, bar_h=22, left_n=4, right_n=2, dots_w=22)

    svg.box(
        2014, 637, 456, 42,
        "提交锚点+m匹配槽 KV & 抽 target_layer_ids",
        fill="#ECFDF5", text_color="#065F46", stroke="#059669", size=11.0,
    )

    svg.arrow([(cx, 722), (cx, 670)], color_key="teal", width=2.4)
    svg.text(cx + 18, 696, "Stock: 1 chain [B] (含锚点) | SpecPilot: wide tree [N=32/63]", size=10.4, mono=True, fill=C_TEAL_DARK, anchor="start")

    # =========================================================================
    # Stage 3: Split Choice — Stock Walk vs. SpecPilot Best-First Tree (y=724..910)
    # =========================================================================
    svg.rect(1306, 724, 988, 186, fill=C_ROSE_LIGHT, stroke=C_ROSE_DARK, stroke_width=2.0, rx=12)
    svg.text(1326, 748, "STAGE 3 · 从词格提取验证序列/树 (两条路线对比)", size=14.2, weight="700", fill=C_ROSE_DARK, anchor="start")

    svg.box(
        1552, 834, 444, 114,
        "原版 Stock DFlash2: 单链游走",
        sublabel="仅沿词格挑/采 1 条链 (B−1 个新草稿位)\n丢弃每列其余 15 个高排位候选词\n精确贪婪回放 (B=8): τ = 4.25",
        fill="#FFFFFF", text_color=C_ROSE_DARK, stroke=C_ROSE_DARK, stroke_width=1.8, dash="6,4", size=12.6, sub_size=10.2,
    )
    svg.box(
        2048, 834, 444, 114,
        "SpecPilot 升级: 条件最优优先宽树 (§4.2)",
        sublabel="边权 log p(b|a) = log_softmax S_t(a,b)\n外推 B=16 (最大深度 15), N=32/63 节点\n贪婪回放 τ 升至 5.38 ~ 6.25 (+47.1%)!",
        fill=C_ROSE, stroke=C_ROSE_DARK, stroke_width=1.8, size=12.4, sub_size=10.2,
    )

    svg.arrow([(cx, 956), (cx, 912)], color_key="violet", width=2.4)
    svg.text(cx + 18, 934, "Lattice: C [B−1, 16] + S ([1,16] & [B−2,16,16])", size=10.4, mono=True, fill=C_VIOLET_DARK, anchor="start")

    # =========================================================================
    # Stage 2: Parallel Low-Rank Selector & Shared LM-Head (y=958..1264)
    # =========================================================================
    svg.rect(1306, 958, 988, 306, fill=C_VIOLET_LIGHT, stroke=C_VIOLET_DARK, stroke_width=2.0, rx=12)
    svg.text(1326, 982, "STAGE 2 · 全并行 Top-16 筛选 + 低秩选择器构建词格 (1 Parallel Sweep)", size=14.2, weight="700", fill=C_VIOLET_DARK, anchor="start")

    svg.box(
        cx, 1054, 880, 74,
        "Low-Rank Pairwise Selector (selector_rank = 256 · 2V·r Codebooks)",
        sublabel="t=1 由锚点 x_0 出根行 [1,16]; t=2..B−1 并行算 S_t(a,b) = U_t(b) + ⟨A[a]⊙H(h_t), B[b]⟩ → [B−2,16,16]",
        fill=C_VIOLET, stroke=C_VIOLET_DARK, size=12.8, sub_size=10.2,
    )
    svg.arrow([(cx, 1134), (cx, 1093)], color_key="violet", width=2.2)
    svg.text(cx + 16, 1114, "后 B−1 槽: C_t [B−1,16] + U_t [B−1,16] + h_t [B−1,d]", size=10.2, mono=True, fill=C_VIOLET_DARK, anchor="start")

    svg.trap(
        cx, 1188, 620, 480, 78,
        "Shared Target LM-Head (d → V) + Per-Slot Top-16",
        sublabel="1 次 Batched GEMM 仅对后 B−1 个掩码位算出 U_t [B−1, V] → block_output_ids[:, 1:] 候选",
        fill=C_BLUE, stroke=C_BLUE_DARK, size=13.0, sub_size=10.2,
    )

    svg.arrow([(cx, 1314), (cx, 1266)], color_key="orange", width=2.4)
    svg.text(cx + 18, 1290, "h_draft[:, 1:] [B−1, d] BF16 (经 final RMSNorm)", size=10.6, mono=True, fill=C_ORANGE_DARK, anchor="start")

    # =========================================================================
    # Stage 1: L_draft x Block-Diffusion Parallel Backbone (y=1316..1970)
    # =========================================================================
    svg.rect(1306, 1316, 988, 654, fill="#FFFBF5", stroke=C_ORANGE_DARK, stroke_width=2.2, rx=12, dash="10,6")
    svg.text(1326, 1342, "STAGE 1 · DFlash2 并行块扩散骨干 (L_draft Layers · 仅跑 1 次前向!)", size=14.4, weight="700", fill="#92400E", anchor="start")
    svg.badge(2162, 1342, "1 Forward Pass · 非自回归", fill=C_ORANGE_DARK, w=194, h=24, size=11.0)

    # Inside layer box
    svg.rect(1352, 1372, 896, 514, fill="#FFFFFF", stroke=C_ORANGE_DARK, stroke_width=1.8, rx=12)
    svg.text(1372, 1394, "L_draft × DFlash2 Block-Parallel Layer (典型 4~8 层 · 含块内局部动态卷积)", size=13.4, weight="700", fill=C_ORANGE_DARK, anchor="start")

    # Top of layer: Post-MLP Two-Tap Conv + Residual
    svg.circle_op(cx, 1430, 14, "plus", fill=C_INDIGO_DARK, stroke="#312E81")
    svg.arrow([(cx, 1460), (cx, 1445)], color_key="green", width=2.0)
    svg.box(cx, 1484, 520, 44, "Post-MLP Two-Tap Dynamic Depthwise Conv (块内 W=2)", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.2)
    svg.arrow([(cx, 1528), (cx, 1507)], color_key="indigo", width=2.0)
    svg.box(cx, 1554, 520, 48, "SwiGLU MLP (d → d_ff → d)", sublabel="Pre-MLP Two-Tap Conv + post_attention_layernorm", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.6, sub_size=10.0)
    svg.arrow([(cx, 1606), (cx, 1580)], color_key="blk", width=2.0)

    # Mid of layer: Attn Residual + Post-Attn Two-Tap Conv + Hybrid Context/Block Attn
    svg.circle_op(cx, 1622, 14, "plus", fill=C_INDIGO_DARK, stroke="#312E81")
    svg.arrow([(cx, 1652), (cx, 1637)], color_key="green", width=2.0)
    svg.box(cx, 1676, 520, 44, "Post-Attn Two-Tap Dynamic Depthwise Conv (块内 W=2)", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.2)
    svg.arrow([(cx, 1720), (cx, 1699)], color_key="orange", width=2.0)

    svg.box(1646, 1756, 476, 68, "Hybrid Context + Bidirectional Block Attention", sublabel="Q: Block [B, H_q, D_h]  |  K, V: [Context KV ∥ Block KV]\n历史全可见 + 块内 B×B 全双向去噪", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=12.4, sub_size=9.8)

    # Per-layer Context KV box on right side inside layer
    svg.rect(1928, 1718, 294, 76, fill=C_RED_LIGHT, stroke=C_RED_DARK, stroke_width=1.5, rx=8)
    svg.text(2075, 1738, "Layer l Context KV (Target)", size=11.4, weight="700", fill=C_RED_DARK)
    svg.kv_slots(2075, 1770, bar_w=11, bar_h=24, left_n=4, right_n=2, dots_w=22)
    svg.arrow([(1926, 1756), (1886, 1756)], color_key="red", width=2.0)

    svg.arrow([(cx, 1824), (cx, 1792)], color_key="green", width=2.0)
    svg.box(cx, 1848, 520, 44, "input_layernorm + Pre-Attn Two-Tap Dynamic Conv", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.2)

    # Clean residual skips: first skip around Attn (x -> y=x+Attn), second skip strictly AFTER first adder (y -> y+MLP)!
    svg.arrow([(cx, 1882), (1382, 1882), (1382, 1622), (1785, 1622)], color_key="indigo", width=1.6, dash="5,4")
    svg.arrow([(cx, 1598), (1402, 1598), (1402, 1430), (1785, 1430)], color_key="indigo", width=1.6, dash="5,4")

    # Block input strip at bottom of Stage 1
    svg.arrow([(cx, 1906), (cx, 1872)], color_key="blk", width=2.0)
    svg.box(
        cx, 1932, 840, 48,
        "Parallel Block Input [B, d]:  [ embed(x_0),  MASK_1,  MASK_2,  ...,  MASK_{B−1} ]",
        sublabel="Pos 0 = 已验证锚点 · Pos 1..B−1 = B−1 个掩码草稿槽 (B=8 训练 → 7 新词; B=16 外推 → 15 新词)",
        fill="#FEF3C7", text_color="#92400E", stroke=C_ORANGE_DARK, stroke_width=1.8, size=12.4, sub_size=9.6,
    )

    # =========================================================================
    # Stage 0: Target Multi-Layer Context Feature Injection (y=2006..2472)
    # =========================================================================
    svg.rect(1306, 2006, 988, 466, fill=C_BLUE_LIGHT, stroke=C_BLUE_DARK, stroke_width=2.0, rx=12)
    # Centered heading between x=1560 (anchor arrow) and x=2268 (KV arrow) — zero arrow crossing!
    svg.text(1920, 2030, "STAGE 0 · 目标多层特征抽取与每层 Context KV 预计算", size=14.0, weight="700", fill=C_BLUE_DARK, anchor="middle")

    # Left path: anchor x_0 -> Block Input (x=1560 cleanly left of heading!)
    svg.box(1560, 2110, 420, 62, "Target Anchor Token x_0", sublabel="上轮验证末位 argmax / sampled token → 填入块 Pos 0", fill=C_BLUE_DARK, stroke="#1E3A8A", size=12.4, sub_size=9.8)
    svg.arrow([(1560, 2078), (1560, 1958)], color_key="blue", width=2.4)

    # Right path: target_layer_ids -> fc_ctx -> kv_proj_ctx -> Layer l Context KV
    svg.trap(2040, 2110, 420, 320, 66, "fc_ctx + RMSNorm → kv_proj_ctx", sublabel="Concat target_layer_ids [T_acc, M·d] → ctx [T_acc, d] → 各层 K/V", fill=C_INDIGO_DARK, stroke="#312E81", size=12.2, sub_size=9.8)
    # Route right gutter x=2268 straight into Layer l Context KV
    svg.arrow([(2218, 2110), (2268, 2110), (2268, 1756), (2224, 1756)], color_key="red", width=2.2)
    svg.badge(2268, 1988, "Context KV", fill=C_RED_DARK, w=86, h=22, size=9.8)

    # Target Backbone representation
    svg.box(cx, 2244, 880, 74, "Frozen Target LLM (M Tapped Layers: target_layer_ids, e.g. [5, 19, 33, 47, 61])", sublabel="横跨浅/中/深均匀采样隐状态，同时输出锚点词 x_0 (每轮仅对新接受的 τ 个 token 增量计算 Context KV)", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.8, sub_size=10.2)
    svg.arrow([(1560, 2206), (1560, 2143)], color_key="blue", width=2.0)
    svg.arrow([(2040, 2206), (2040, 2145)], color_key="indigo", width=2.0)

    svg.box(cx, 2368, 720, 52, "Verified Prefix Sequence x_{<t}  (Prompt Prefill / Accepted Tokens)", sublabel="无需修改目标模型权重 · 严格保持目标生成分布无损", fill="#FFFFFF", text_color=C_BLUE_DARK, stroke=C_BLUE_DARK, stroke_width=1.6, size=12.6, sub_size=10.2)
    svg.arrow([(cx, 2342), (cx, 2283)], color_key="blk", width=2.0)

    svg.text(cx, 2440, "注: DFlash2 的草稿骨干与选择器均为全并行操作，彻底消除 EAGLE 系列串行 K 步 Kernel Launch 开销", size=11.8, weight="700", fill=C_BLUE_DARK)

    # =========================================================================
    # Dashed Zoom-out Connectors (Center Spine -> Left & Right Panels)
    # =========================================================================
    svg.zoom_line(1306, 1484, 1230, 520, color=C_ORANGE_DARK)
    svg.zoom_line(1306, 1848, 1230, 960, color=C_ORANGE_DARK)

    svg.zoom_line(1306, 1756, 1230, 1120, color=C_BLUE_DARK)
    svg.zoom_line(1306, 2110, 1230, 1720, color=C_BLUE_DARK)

    svg.zoom_line(1306, 1054, 1230, 1860, color=C_VIOLET_DARK)
    svg.zoom_line(1306, 1188, 1230, 2440, color=C_VIOLET_DARK)

    svg.zoom_line(2294, 760, 2370, 340, color=C_ROSE_DARK)
    svg.zoom_line(2294, 900, 2370, 1020, color=C_ROSE_DARK)

    svg.zoom_line(2294, 434, 2370, 1120, color=C_TEAL_DARK)
    svg.zoom_line(2294, 637, 2370, 1780, color=C_TEAL_DARK)


def draw_right_column(svg: SVGBuilder) -> None:
    # =========================================================================
    # R1: 16x16 Lattice — Stock Chain vs. SpecPilot Best-First Wide Tree (y=304..1060)
    # =========================================================================
    svg.panel(
        2370, 304, 1180, 756,
        "④ 16×16 词格对比: Stock 单链 vs. SpecPilot 最优优先宽树 (§4.2 / §6.4)",
        color=C_ROSE_DARK,
        subtitle="贪婪回放实测 τ +47.1% (4.25→6.25 · Oracle 8.20)",
    )

    # Top Sub-Panel: Visual Lattice Comparison (y=354..736)
    # Left: Stock Single Chain (x=2396..2946)
    svg.rect(2396, 354, 550, 382, fill="#FFF1F6", stroke=C_ROSE_DARK, stroke_width=1.5, rx=10, dash="6,4")
    svg.text(2414, 376, "A. 原版 Stock DFlash2 (只验 1 条贪心链 · 浪费 15/16 候选)", size=12.4, weight="700", fill=C_ROSE_DARK, anchor="start")

    col_xs_s = [2454, 2588, 2722, 2856]
    row_ys_s = [440, 502, 564, 626]
    col_lbls = ["Pos 1", "Pos 2", "Pos 3", "Pos 4"]
    toks_s = [
        ["the", "a", "this", "...#16"],
        ["cat", "dog", "model", "...#16"],
        ["sat", "runs", "is", "...#16"],
        ["on", "fast", "good", "...#16"],
    ]
    # Stock picks row 0 -> 0 -> 1 -> 0 (say pos 2 target wanted "model" at row 2, so chain breaks at Pos 2!)
    stock_path = [0, 0, 0, 0]
    for ci, cx_l in enumerate(col_xs_s):
        svg.text(cx_l, 404, col_lbls[ci], size=10.8, weight="700", fill=C_MUTED, mono=True)
        for ri, ry_l in enumerate(row_ys_s):
            is_chain = (ri == stock_path[ci])
            is_target_miss = (ci == 1 and ri == 2)
            fl = C_ROSE if is_chain else ("#FEF3C7" if is_target_miss else "#E2E8F0")
            tc = "#FFFFFF" if is_chain else ("#92400E" if is_target_miss else C_SUBTLE)
            st = C_ROSE_DARK if is_chain else (C_ORANGE_DARK if is_target_miss else "#CBD5E1")
            svg.box(cx_l, ry_l, 88, 34, toks_s[ci][ri], fill=fl, text_color=tc, stroke=st, size=10.8, rx=6)
        if ci < 3:
            svg.arrow([(cx_l + 44, row_ys_s[0]), (col_xs_s[ci + 1] - 44, row_ys_s[0])], color_key="rose", width=2.4)
    svg.badge(2588, 600, "Target 真词在此!", fill=C_ORANGE_DARK, w=104, h=18, size=9.2)
    svg.text_lines(
        2414, 666,
        [
            "• Stock 仅验证红色单链，Pos 2 猜 'cat' 失手即截断 (真词 'model' 在 Top-16 被丢弃)",
            "• 精确回放 (Qwen3.8-27B, 8 位置单链): τ = 4.25 tokens/step",
        ],
        size=11.1, line_h=24.0, fill=C_INK,
    )

    # Right: SpecPilot Best-First Wide Tree on same Lattice (x=2966..3524)
    svg.rect(2966, 354, 558, 382, fill=C_EMERALD_LIGHT, stroke=C_EMERALD_DARK, stroke_width=1.6, rx=10)
    svg.text(2984, 376, "B. SpecPilot 条件最优优先宽树 (同时验 N = 32 / 63 节点)", size=12.4, weight="700", fill="#065F46", anchor="start")

    col_xs_t = [3028, 3164, 3300, 3436]
    # Active tree nodes across columns
    active_nodes = {
        (0, 0), (0, 1),
        (1, 0), (1, 1), (1, 2),
        (2, 0), (2, 1), (2, 2),
        (3, 0), (3, 2),
    }
    # Only color edges along the winning path (the -> model -> is -> good) as green hits!
    tree_edges = [
        ((0, 0), (1, 0), False), ((0, 0), (1, 2), True),
        ((0, 1), (1, 1), False),
        ((1, 0), (2, 0), False), ((1, 2), (2, 2), True), ((1, 2), (2, 1), False),
        ((2, 2), (3, 2), True), ((2, 0), (3, 0), False),
    ]
    for (c1, r1), (c2, r2), is_hit in tree_edges:
        svg.arrow(
            [(col_xs_t[c1] + 44, row_ys_s[r1]), (col_xs_t[c2] - 44, row_ys_s[r2])],
            color_key="emerald" if is_hit else "teal",
            width=2.6 if is_hit else 1.7,
        )
    for ci, cx_l in enumerate(col_xs_t):
        svg.text(cx_l, 404, col_lbls[ci], size=10.8, weight="700", fill="#065F46", mono=True)
        for ri, ry_l in enumerate(row_ys_s):
            in_t = (ci, ri) in active_nodes
            is_win = (ci, ri) in {(0, 0), (1, 2), (2, 2), (3, 2)}
            fl = C_EMERALD_DARK if is_win else (C_TEAL if in_t else "#E2E8F0")
            tc = "#FFFFFF" if in_t else C_SUBTLE
            st = "#065F46" if is_win else (C_TEAL_DARK if in_t else "#CBD5E1")
            svg.box(cx_l, ry_l, 88, 34, toks_s[ci][ri], fill=fl, text_color=tc, stroke=st, size=10.8, rx=6)

    svg.text_lines(
        2984, 666,
        [
            "• 条件边权: log p(b|a) = log_softmax(S_t(a,·))_b，非 DDTree 独立边际分!",
            "• 绿粗链成功捕获 'the → model → is → good'，且草稿外推至 B=16 宽树!",
        ],
        size=11.1, line_h=24.0, fill=C_INK,
    )

    # Bottom Exact Replay Benchmarks Bar (y=754..1038)
    svg.rect(2396, 754, 1128, 284, fill="#F8FAFC", stroke=C_ROSE_DARK, stroke_width=1.4, rx=10)
    svg.text(2416, 778, "C. 精确回放收益对比 (SpecPilot §3.1 & §6.4 · Qwen3.8-27B 单请求实测)", size=13.4, weight="700", fill=C_ROSE_DARK, anchor="start")

    bars = [
        ("Stock DFlash2 单链 (B=8, N=8)", 4.25, C_ROSE, "4.25 tok/step (基线)"),
        ("Best-First 条件树 (B=8, N=32)", 5.38, C_ORANGE, "5.38 tok/step (+26.6%)"),
        ("Best-First 宽树 (B=16, N=32)", 5.85, C_BLUE, "5.85 tok/step (+37.6%)"),
        ("Best-First 宽树 (B=16, N=63)", 6.25, C_EMERALD_DARK, "6.25 tok/step (+47.1%)"),
        ("Top-16 Oracle 上限 (B=16)", 8.20, C_INDIGO_DARK, "8.20 tok/step (理论上限)"),
    ]
    by = 812
    for lbl, val, col, vtxt in bars:
        svg.text(2416, by + 13, lbl, size=11.6, weight="700", fill=C_INK, anchor="start")
        max_w = 500
        bw = (val / 8.5) * max_w
        svg.rect(2690, by, max_w, 26, fill="#E2E8F0", stroke="none", rx=5)
        svg.rect(2690, by, bw, 26, fill=col, stroke="none", rx=5)
        svg.text(2690 + bw + 12, by + 13, vtxt, size=11.4, weight="700", fill=col, anchor="start", mono=True)
        by += 42

    # =========================================================================
    # R2: Target Verification — Standard Transformer KV vs. Hybrid GDN (y=1084..1816)
    # =========================================================================
    svg.panel(
        2370, 1084, 1180, 732,
        "⑤ 目标树验证机制: 标准 Attention vs. 混合架构循环状态 (Hybrid Target)",
        color=C_TEAL_DARK,
        subtitle="SpecPilot §2.3 & §4.2 · 解决 Gated DeltaNet 树状态分叉难题",
    )

    # Top: Standard Transformer Tree Verify (y=1134..1384)
    svg.rect(2396, 1134, 1128, 240, fill=C_TEAL_LIGHT, stroke=C_TEAL_DARK, stroke_width=1.5, rx=10)
    svg.text(2416, 1156, "A. 纯 Transformer 目标层: 树状注意力掩码 (Tree Attention Mask)", size=13.4, weight="700", fill=C_TEAL_DARK, anchor="start")
    svg.box(2620, 1244, 404, 102, "Flat Tree Tokens [N, d]\n+ Ancestor Mask [N, L_ctx+N]", sublabel="1 次前向同时验 N 个节点\n各节点只见自身祖先，兄弟互不可见", fill=C_TEAL, stroke=C_TEAL_DARK, size=12.4, sub_size=10.0)
    svg.arrow([(2822, 1244), (2876, 1244)], color_key="teal", width=2.2)
    svg.box(3192, 1244, 620, 102, "无损验证 (Exact Pass · 贪婪 / 采样均保目标分布)", sublabel="匹配 m ∈ [0, depth] 个草稿词 → 本轮产出 τ = m+1 词 (含 1 目标词)\n提交锚点+m 匹配槽 KV 至 Paged Cache；新 Bonus 词作下轮锚点", fill="#FFFFFF", text_color=C_TEAL_DARK, stroke=C_TEAL_DARK, stroke_width=1.8, size=12.2, sub_size=10.0)
    svg.text(2960, 1344, "特点: 注意力层无原地覆盖的状态矩阵，树验证只需修改 Attention Mask 与 RoPE 位置索引即可!", size=11.6, weight="700", fill=C_TEAL_DARK)

    # Bottom: Hybrid GDN Target (Qwen3.8-27B: 48/64 GDN layers) (y=1398..1794)
    svg.rect(2396, 1398, 1128, 396, fill="#FFF8EB", stroke=C_ORANGE_DARK, stroke_width=1.6, rx=10)
    svg.text(2416, 1422, "B. 混合架构目标 (如 Qwen3.8-27B: 48/64 层为 Gated DeltaNet 循环层 · §2.3 & §4.2)", size=13.4, weight="700", fill="#92400E", anchor="start")

    svg.box(
        2960, 1478, 1080, 56,
        "GDN 递推状态更新:   h_t = α_t (I − β_t k_t k_tᵀ) h_{t−1} + β_t k_t v_tᵀ,     o_t = h_tᵀ q_t",
        sublabel="每经过 1 个 token 都原地更新固定大小矩阵状态 h ∈ ℝ^{d_k × d_v} → 草稿树不同分支从分叉点往后的 h 各不相同!",
        fill=C_ORANGE_DARK, stroke="#92400E", size=12.8, sub_size=10.2,
    )

    # Compare 3 ways to handle recurrent state on trees
    gdn_cols = [
        (2582, "原版 Snapshot (昂贵)", "为树上每个节点保存 1 份 h 快照\nN=32~63 时显存读写带宽暴涨\n拖慢整个验证步", C_RED_LIGHT, C_RED_DARK),
        (2960, "Path Verify Kernel (无快照)", "不存节点快照，从已提交状态沿每条\n根路径重算 h_t；接受后由 Commit\nKernel 重放胜出路径至 48 层 GDN", C_BLUE_LIGHT, C_BLUE_DARK),
        (3338, "TreeWY Tensor-Core Kernel", "将沿路径的秩-1 更新链化为矩阵乘\n(WY 表示) 一次算完所有路径；GDN\n层输出与 Path 核误差 ≤1 BF16 ulp\n(仅极近 tie 舍入差异，同 exact pass)", C_EMERALD_LIGHT, "#065F46"),
    ]
    for i, (cx_g, ttl, desc, bg, fg) in enumerate(gdn_cols):
        svg.rect(cx_g - 166, 1528, 332, 242, fill=bg, stroke=fg, stroke_width=1.5, rx=10)
        svg.box(cx_g, 1558, 304, 38, ttl, fill=fg, stroke="none", size=12.0)
        svg.text(cx_g, 1666, desc, size=11.4, weight="600", fill=C_INK)
        if i < 2:
            svg.arrow([(cx_g + 166, 1650), (cx_g + 210, 1650)], color_key="orange", width=2.0)

    # =========================================================================
    # R3: Hardware Regime Ceiling & Dark-Slate Summary Card (y=1840..2496)
    # =========================================================================
    svg.panel(
        2370, 1840, 1180, 656,
        "⑥ 硬件带宽天花板、批处理权衡与核心定位 (Regime Trade-offs)",
        color=C_INK,
        subtitle="Batch=1 读权重主导 vs. 高并发 Batching 每行开销上升",
    )

    svg.rect(2396, 1890, 1128, 250, fill="#F8FAFC", stroke="#94A3B8", stroke_width=1.5, rx=10)
    svg.box(
        2960, 1934, 1080, 50,
        "加速比成本模型:   S(N) = τ(N) / c(N),     c(N) = T_step(N) / T_AR",
        sublabel="单请求 (SM90 GPU): 验证行数 1 → 64 时 GEMM 耗时仅 17.88 ms → 18.58 ms (读目标权重占 80%+ 步时!)",
        fill=C_BLUE_DARK, stroke="#1E3A8A", size=13.4, sub_size=10.6,
    )

    svg.text_lines(
        2416, 1976,
        [
            "• 单请求甜点区 (Memory-Bound): 权重读取把 32~63 行树计算完全隐藏掉 (c(N) 几乎持平)，宽树 + 词格带来最大加速比!",
            "• 高并发批处理反转 (Compute/State-Bound): Batch 增大后，每请求增加自身 Attention、GDN 状态与 GEMM Tile 跃迁成本，",
            "  Stock DFlash2 FP8 加速比从 3.40× (BS=1) 降至 1.89× (BS=24)；此时 24 节点宽树反而倒亏 14.9%，需改用精选窄树/短块!",
            "• 可与无损 12-bit 权重 (W12) 与两级验证 (TLV) 叠加: 单请求在 SM90 GPU 上相对 AR 可达 8.86×–9.41× 端到端加速。",
        ],
        size=11.7, line_h=29.5, fill=C_INK,
    )

    # Dark Slate Summary Card (y=2164..2472)
    svg.rect(2396, 2164, 1128, 308, fill="#1E293B", stroke="#0F172A", stroke_width=1.6, rx=12)
    svg.text(2420, 2192, "DFlash2 推理核心要点速览 (Key Takeaways)", size=15.0, weight="700", fill="#FDE68A", anchor="start")

    left_notes = [
        "1. 1-Pass 并行块骨干 (B 槽 → B−1 草稿):",
        "   [x_0, MASK×(B−1)] 骨干仅跑 1 次，无 K 步串行 Launch。",
        "2. 每层注入目标 Context KV:",
        "   跨多深度提取 target_layer_ids 注入每层 K/V，杜绝信号稀释。",
        "3. 每层 4× Two-Tap 动态卷积 (~3% 骨干参数):",
        "   分别包夹 Attn 与 MLP 前后，残差在外层，消除后缀衰减。",
    ]
    right_notes = [
        "4. 低秩双线性选择器 (r=256, K=16):",
        "   首列锚点 x_0 (1×16) + 后 B−2 跳并行 (16×16)，查表开销 ~1%。",
        "5. 词格建树释放隐藏接受率 (SpecPilot 贪婪回放):",
        "   条件 log_softmax 宽树使 τ 从 4.25 提至 6.25 (+47.1%, Oracle 8.20)。",
        "6. 与 EAGLE-3 / DSpark 核心区分:",
        "   DFlash2 靠上下文门控 H(h_t) 全并行建词格；DSpark 靠轻量串行头。",
    ]
    svg.text_lines(2420, 2224, left_notes, size=11.9, line_h=34.0, fill="#F8FAFC")
    svg.text_lines(2978, 2224, right_notes, size=11.9, line_h=34.0, fill="#F8FAFC")


def draw_footer(svg: SVGBuilder) -> None:
    svg.text(
        W / 2,
        2532,
        "References: Chen et al., DFlash (ICML 2026) · Inco AI, DFlash 2: Keep Drafting Parallel (2026) · SpecPilot (arXiv:2611.02501 §2.2, §3.1, §4.2, §6.4)",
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
    svg_path = out_dir / "dflash2_inference_architecture.svg"
    png_path = out_dir / "dflash2_inference_architecture.png"
    jpg_path = out_dir / "dflash2_inference_architecture.jpg"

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

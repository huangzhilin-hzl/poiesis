#!/usr/bin/env python3
"""Generate publication-grade DSpark speculative decoding inference diagram (SVG + high-res PNG/JPG).

Style modeled after the Inkling-2-Mini / DeepSeek-V4.1-Flash architecture diagrams:
- Clean white background, vibrant semantic color-coded modules, trapezoid projections,
  red KV cache blocks with pink token-slot bars, dashed zoom-out connectors, and exact
  tensor shapes, equations, and cross-paradigm comparisons grounded in:
  - Cheng et al., "DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation" (arXiv:2607.05147)
  - SpecPilot (arXiv:2611.02501 §1, §2.2, §4.2, §6.5)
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
                x, y + i * line_h, line,
                size=size, weight=weight, fill=fill, anchor=anchor, mono=mono, layer=layer, baseline="hanging",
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
        "DSpark 投机解码推理原理全景图 (Semi-Autoregressive Drafter · Markov/RNN Head · Confidence-Scheduled Verification)",
        size=31.2,
        weight="800",
        fill="#0F172A",
    )

    pills = [
        ("Paradigm: Semi-Autoregressive (Heavy Parallel + Tiny Serial)", "#DBEAFE", "#1D4ED8"),
        ("Anchor Packing: [x_0, MASK×(γ−1)] → γ Draft Logits (Save 1 Slot)", "#FEF3C7", "#B45309"),
        ("Sequential Heads: Low-Rank Markov (r=256) / Gated RNN (s_k)", "#DCFCE7", "#166534"),
        ("Load-Aware Schedule: Calibrated Confidence c_k + Prefix Pruner", "#E0E7FF", "#3730A3"),
        ("SpecPilot Tree: Markov Lattice (2× τ vs Naive) + Batch Budget", "#FCE7F3", "#9D174D"),
    ]
    pill_ws = [468, 476, 466, 472, 468]
    gap = 14
    total_w = sum(pill_ws) + gap * (len(pills) - 1)
    x = (W - total_w) / 2
    for (txt, bg, fg), pw in zip(pills, pill_ws):
        svg.box(
            x + pw / 2, 88, pw, 30, txt,
            fill=bg, text_color=fg, stroke=fg, stroke_width=1.0, rx=15, size=12.4, weight="700",
        )
        x += pw + gap

    # Full-width DSpark Decoding Cycle Strip (modeling arXiv:2607.05147 Fig. 1 + SpecPilot Tree)
    sx, sy, sw, sh = 50, 118, 3500, 166
    svg.rect(sx, sy, sw, sh, fill="#F8FAFC", stroke="#CBD5E1", stroke_width=1.6, rx=12, layer="panels")
    svg.text(
        sx + 18,
        sy + 19,
        "单轮 DSpark 推理循环 (arXiv:2607.05147 Fig. 1 示例: 前缀 ABC → 目标产出锚点 D → 重骨干并行 + 轻头部串行产出 EFGH 与置信度 c₁–c₄ → 裁剪低置信 H → 目标并行验 EFG)",
        size=13.2,
        weight="700",
        fill=C_INK,
        anchor="start",
    )

    cy = sy + 86
    bh = 52

    svg.box(
        248, cy, 336, bh,
        "Target Pass r−1 (ABC → D)",
        sublabel="产出锚点 D (x_0) + 抽取目标上下文 KV",
        fill=C_BLUE, stroke=C_BLUE_DARK, size=12.5, sub_size=10.0,
    )
    svg.draw_bracket(80, 416, "Stage 0 · Anchor D & Context", C_BLUE_DARK, sy + 48)
    svg.arrow([(416, cy), (470, cy)], color_key="blue", width=2.2)

    svg.box(
        762, cy, 580, bh,
        "Stage 1 · Heavy Parallel Backbone ([D, M₁, M₂, M₃])",
        sublabel="1 次并行前向产出全部 γ 个隐状态 h₁..h_γ 与基础分 U₁..U_γ (T_par 几乎不随 γ 增长)",
        fill=C_ORANGE, stroke=C_ORANGE_DARK, size=12.5, sub_size=9.8,
    )
    svg.draw_bracket(472, 1052, "Stage 1 · Parallel Stage (99% Compute)", C_ORANGE_DARK, sy + 48)
    svg.badge(762, sy + 128, "锚点 D 直接充当 Pos 1 预测位，节省 1 个输入槽", fill=C_ORANGE_LIGHT, text_color="#92400E", stroke=C_ORANGE_DARK, w=320, h=20, size=10.2)
    svg.arrow([(1052, cy), (1106, cy)], color_key="orange", width=2.2)

    svg.box(
        1428, cy, 640, bh,
        "Stage 2 · Tiny Sequential Head + Confidence Head",
        sublabel="从左到右加转移偏置 B_k(x_{<k}) (Markov r=256 / RNN) → 产出 E F G H 与生存置信 c₁..c₄",
        fill=C_EMERALD_DARK, stroke="#065F46", size=12.5, sub_size=9.8,
    )
    svg.draw_bracket(1108, 1748, "Stage 2 · Sequential Transition Stage (T_seq ≪ T_par)", "#065F46", sy + 48)
    svg.badge(1428, sy + 128, "消除多模式续写拼词冲突 ('of'→'course') · 可展条件词格树", fill=C_EMERALD_LIGHT, text_color="#065F46", stroke=C_EMERALD_DARK, w=410, h=20, size=10.0)
    svg.arrow([(1748, cy), (1802, cy)], color_key="emerald", width=2.2)

    svg.box(
        2116, cy, 624, bh,
        "Stage 3 · Hardware-Aware Causal Batch Scheduler (Alg. 1)",
        sublabel="跨请求按 A_{r,k} 排序 + 总行数 M_total 画像 + 遇首次无增益即停 (防选择偏差)",
        fill=C_VIOLET, stroke=C_VIOLET_DARK, size=12.2, sub_size=9.6,
    )
    svg.draw_bracket(1804, 2428, "Stage 3 · Causal Confidence-Scheduled Pruning", C_VIOLET_DARK, sy + 48)
    svg.badge(2116, sy + 128, "因果早停保分布无损 · 避免高并发算力浪费在必拒尾词", fill=C_VIOLET_LIGHT, text_color=C_VIOLET_DARK, stroke=C_VIOLET_DARK, w=346, h=20, size=10.0)
    svg.arrow([(2428, cy), (2482, cy)], color_key="violet", width=2.2)

    svg.box(
        2806, cy, 644, bh,
        "Stage 4 · Target 1-Pass Parallel Verify ([D, E, F, G])",
        sublabel="严格无损验真: 接受 E ✅, F ✅ · 拒绝 G ❌ → 直接产出目标纠错 Bonus 词 G*!",
        fill=C_TEAL, stroke=C_TEAL_DARK, size=12.5, sub_size=9.9,
    )
    svg.draw_bracket(2484, 3128, "Stage 4 · Exact Target Verification", C_TEAL_DARK, sy + 48)
    svg.arrow([(3128, cy), (3182, cy)], color_key="teal", width=2.2)

    svg.box(
        3350, cy, 332, bh,
        "Commit [E, F, G*]",
        sublabel="G* 成为下轮新锚点 x_0",
        fill=C_ROSE, stroke=C_ROSE_DARK, size=12.5, sub_size=10.2,
    )
    svg.draw_bracket(3184, 3516, "Stage 5 · Loop", C_ROSE_DARK, sy + 48)

    legend_items = [
        (C_BLUE, C_BLUE_DARK, "Target 锚点词 + Context KV 特征"),
        (C_ORANGE, C_ORANGE_DARK, "重骨干 1-Pass 并行块前向 (产出 h_k, U_k)"),
        (C_EMERALD_DARK, "#065F46", "超轻串行头 (Markov r=256 / 门控 RNN)"),
        (C_VIOLET, C_VIOLET_DARK, "校准置信度头 c_k + 硬件感知前缀/批调度器"),
        (C_TEAL, C_TEAL_DARK, "Target 单次无损精确并行验证"),
        (C_ROSE, C_ROSE_DARK, "SpecPilot 条件马尔可夫词格建树扩展"),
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
    # L1: First-Order Markov Head (Eq. 1 / Eq. 5) (x=50..1230, y=304..990)
    # =========================================================================
    svg.panel(
        50, 304, 1180, 686,
        "① 变体 A: 一阶低秩马尔可夫头 (First-Order Markov Head · r = 256)",
        color=C_EMERALD_DARK,
        subtitle="Eq. (1)/(5): 将 |V|×|V| 二元语法转移表低秩分解为 W₁ · W₂",
    )

    # Formula banner — exact column indexing W2[:, y] for W2 ∈ ℝ^{r×V}!
    svg.box(
        640, 378, 1124, 62,
        "ℓ_k(y) = U_k(y) + B(x_{k−1}, y) = U_k(y) + ⟨ W₁[x_{k−1}],  W₂[:, y] ⟩     (B = W₁ W₂,  W₁ ∈ ℝ^{V×r},  W₂ ∈ ℝ^{r×V})",
        sublabel="U_k(y) = 骨干并行基础分 (全局语境)  |  W₁[x_{k−1}] ∈ ℝ^{256} 查表前词特征 · 与 W₂ 第 y 列做点积 (r = 256)",
        fill=C_EMERALD_DARK, stroke="#065F46", size=12.8, sub_size=10.4,
    )

    # Compute flow diagram (y=428..690)
    svg.rect(76, 428, 1128, 256, fill=C_EMERALD_LIGHT, stroke=C_EMERALD_DARK, stroke_width=1.5, rx=10)
    svg.text(96, 450, "单步串行计算流程 (step k = 1 .. γ，T_sequential ≪ T_parallel)", size=13.2, weight="700", fill="#065F46", anchor="start")

    cy_m = 568
    svg.box(196, cy_m, 200, 74, "上步已选词 x_{k−1}", sublabel='k=1 为锚点 x_0\n例如 x₁ = "of"', fill=C_BLUE, stroke=C_BLUE_DARK, size=12.2, sub_size=9.8)
    svg.arrow([(296, cy_m), (340, cy_m)], color_key="blue", width=2.2)

    svg.box(444, cy_m, 204, 74, "Lookup W₁[x_{k−1}]", sublabel="Embedding 查表 [1, 256]\n几乎零算力", fill=C_EMERALD, stroke="#047857", size=12.0, sub_size=9.8)
    svg.arrow([(546, cy_m), (590, cy_m)], color_key="emerald", width=2.2)

    svg.trap(698, cy_m, 212, 162, 82, "× W₂ [256, V]", sublabel="低秩投影 → 转移偏置\nB(x_{k−1}, ·) ∈ ℝ^V", fill=C_TEAL, stroke=C_TEAL_DARK, size=12.4, sub_size=9.8)
    svg.arrow([(804, cy_m), (866, cy_m)], color_key="teal", width=2.2)

    # Plus Base Logits U_k from above
    svg.box(886, 482, 232, 46, "Parallel Base Logits U_k", sublabel="骨干 1 次算好 [V]", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=11.6, sub_size=9.6)
    svg.arrow([(886, 506), (886, 548)], color_key="orange", width=2.2)
    svg.circle_op(886, cy_m, 18, "plus", fill=C_EMERALD_DARK, stroke="#065F46")
    svg.arrow([(904, cy_m), (952, cy_m)], color_key="emerald", width=2.2)

    svg.box(1070, cy_m, 230, 82, "Corrected Logits ℓ_k", sublabel="Softmax / Argmax\n→ 采样 x_k 喂给 k+1", fill="#065F46", stroke="#022C22", size=12.2, sub_size=9.8)

    # Bottom concrete example: "of course" vs "no problem" (y=704..968)
    svg.rect(76, 704, 1128, 264, fill="#FFFFFF", stroke=C_EMERALD_DARK, stroke_width=1.5, rx=10)
    svg.text(96, 726, '直观数值示例: Markov Head 如何化解 "of course" vs. "no problem" 多模式续写拼词冲突 (示意数值)', size=13.0, weight="700", fill="#065F46", anchor="start")

    # Table showing before/after Markov bias (column index W2[:, y])
    hdrs = ["位置 2 候选词 y", "骨干基础分 U₂(y)", 'Markov 偏置 ⟨W₁["of"], W₂[:,y]⟩', "修正后总分 ℓ₂(y)", "结果"]
    ex_rows = [
        ('"problem"', "6.10 (独立第 1 ❌)", "−3.45 (强抑制: 'of' 后极少接 'problem')", "2.65", "被压制淘汰"),
        ('"course"', "5.95 (独立第 2)", "+2.80 (强提分: 'of course' 强共现)", "8.75", "稳居第 1 ✅"),
        ('"that"', "4.20 (独立第 3)", "+0.65 (合理搭配)", "4.85", "Top-2 候选"),
    ]
    cxs = [194, 378, 636, 896, 1086]
    ry = 768
    svg.rect(94, ry - 16, 1092, 34, fill=C_EMERALD_LIGHT, stroke="#A7F3D0", stroke_width=1.2, rx=5)
    for c_i, h_t in enumerate(hdrs):
        svg.text(cxs[c_i], ry + 1, h_t, size=11.4, weight="700", fill="#065F46")
    ry += 40
    for r_i, r_vals in enumerate(ex_rows):
        bg = "#ECFDF5" if r_i == 1 else ("#FEF2F2" if r_i == 0 else "#F8FAFC")
        st_r = C_EMERALD_DARK if r_i == 1 else ("#FCA5A5" if r_i == 0 else "#E2E8F0")
        svg.rect(94, ry - 16, 1092, 36, fill=bg, stroke=st_r, stroke_width=1.2, rx=5)
        for c_i, val in enumerate(r_vals):
            col = "#065F46" if r_i == 1 else (C_RED_DARK if (r_i == 0 and c_i in (1, 2, 4)) else C_INK)
            svg.text(cxs[c_i], ry + 2, val, size=11.3, weight="700" if (r_i == 1 or c_i == 0) else "500", fill=col, mono=(c_i in (1, 3)))
        ry += 44
    svg.text(640, 944, "本质: 相比 DFlash2 带上下文门控 H(h_t)，一阶 Markov 头是纯静态低秩 Bigram，参数与算子极其精简；若需更长块内记忆 → 见下方 RNN 头!", size=11.3, weight="600", fill=C_MUTED)

    # =========================================================================
    # L2: Gated Recurrent RNN Head (Eq. 6) (x=50..1230, y=1014..1744)
    # =========================================================================
    svg.panel(
        50, 1014, 1180, 730,
        "② 变体 B: 门控循环头 (Gated RNN Head · Eq. 6 · 打破一阶无记忆限制)",
        color=C_INDIGO_DARK,
        subtitle="维护块内循环隐状态 s_k ∈ ℝ^r (s₀ = 0) · 累积完整已采样前缀历史",
    )

    # Equations Box
    svg.box(
        640, 1096, 1124, 78,
        "z_k = [ s_{k−1} ;  W₁[x_{k−1}] ;  h_k ] ∈ ℝ^{2r+d}     →     s_k = σ(W_g z_k) ⊙ s_{k−1} + (1 − σ(W_g z_k)) ⊙ tanh(W_c z_k)",
        sublabel="输出转移偏置:   B_k(x_{<k}, ·) = W₂ᵀ tanh(W_o z_k)   (单次联合线性层 [W_g; W_c; W_o] ∈ ℝ^{3r × (2r+d)}，支持 FP64 预折叠进 LM-Head)",
        fill=C_INDIGO_DARK, stroke="#312E81", size=12.6, sub_size=10.6,
    )

    # Detailed RNN Cell Dataflow Diagram (y=1154..1560)
    svg.rect(76, 1152, 1128, 412, fill=C_INDIGO_LIGHT, stroke=C_INDIGO_DARK, stroke_width=1.5, rx=10)

    # 3 Inputs on Left (x=196)
    svg.box(212, 1222, 232, 60, "上步循环态 s_{k−1}", sublabel="s_k ∈ ℝ^r (r=256 · s₀=0)\n累积整块前缀历史 x_{<k}", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=11.8, sub_size=9.5)
    svg.box(212, 1344, 232, 60, "前词嵌入 W₁[x_{k−1}]", sublabel="查表 [1, 256]\n注入刚采样的前词", fill=C_EMERALD, stroke="#047857", size=11.8, sub_size=9.5)
    svg.box(212, 1466, 232, 60, "骨干隐态 h_k [1, d]", sublabel="来自并行骨干位置 k\n注入深层上下文语境", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=11.8, sub_size=9.5)

    # Concat -> z_k
    svg.arrow([(328, 1222), (382, 1222), (382, 1316)], color_key="violet", width=1.9)
    svg.arrow([(328, 1344), (376, 1344)], color_key="emerald", width=1.9)
    svg.arrow([(328, 1466), (382, 1466), (382, 1372)], color_key="orange", width=1.9)
    svg.box(462, 1344, 152, 76, "Concat z_k\n[2r + d]", sublabel="可预计算静态\nh_k·W_h 项加速", fill="#FFFFFF", text_color=C_INDIGO_DARK, stroke=C_INDIGO_DARK, stroke_width=1.8, size=11.8, sub_size=9.4)
    svg.arrow([(538, 1344), (584, 1344)], color_key="indigo", width=2.2)

    # Fused Linear [W_g; W_c; W_o]
    svg.trap(682, 1344, 188, 152, 148, "Fused Linear\n[W_g; W_c; W_o]", sublabel="(2r+d) → 3r\n(768 维一次出齐)", fill=C_INDIGO, stroke=C_INDIGO_DARK, size=12.0, sub_size=9.6)

    # 3 branches out: Gate g, Candidate c, Output o
    svg.arrow([(776, 1296), (824, 1244)], color_key="violet", width=2.0)
    svg.arrow([(776, 1344), (824, 1344)], color_key="indigo", width=2.0)
    svg.arrow([(776, 1392), (824, 1446)], color_key="teal", width=2.0)

    svg.box(938, 1244, 224, 56, "门控更新 GRU-like State", sublabel="s_k = σ(g)⊙s_{k−1} + (1−σ(g))⊙tanh(c)", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=11.2, sub_size=9.2)
    svg.box(938, 1344, 224, 56, "候选激活 tanh(W_c z_k)", sublabel="写入新采样词信息至 s_k", fill=C_BLUE, stroke=C_BLUE_DARK, size=11.4, sub_size=9.4)
    svg.box(938, 1446, 224, 62, "输出偏置 W₂ᵀ tanh(W_o z_k)", sublabel="+ U_k → 最终 logits ℓ_k [V]", fill=C_TEAL_DARK, stroke="#115E59", size=11.2, sub_size=9.4)

    svg.arrow([(938, 1316), (938, 1274)], color_key="blue", width=1.8)
    # Loopback state s_k -> s_{k-1} cleanly along top rail y=1174!
    svg.arrow([(1050, 1244), (1142, 1244), (1142, 1174), (212, 1174), (212, 1190)], color_key="violet", width=2.0, dash="6,4")
    svg.badge(682, 1174, "状态递推 s_k → step k+1", fill=C_VIOLET_DARK, w=178, h=20, size=10.0)

    # Note box below RNN flow (y=1580..1724)
    svg.rect(76, 1580, 1128, 144, fill="#FFFFFF", stroke=C_INDIGO_DARK, stroke_width=1.4, rx=10)
    svg.text_lines(
        96, 1596,
        [
            "• 为什么需要 RNN 头？ 一阶 Markov 头仅看 x_{k−1} (无记忆)，遇到跨 2~3 词的长程括号/短语约束会退化；RNN 用 s_k 记住整个已生成块前缀!",
            "• 工程加速技巧 1 (静态项预计算): h_k 在并行阶段已就绪，循环前一次性并行算完所有 γ 步的 h_k·W_h 偏置，串行循环只做 [s_{k−1}; W₁[x_{k−1}]] 小矩阵乘!",
            "• 工程加速技巧 2 (TP 预折叠): 在张量并行部署中可将输出映射预先以 FP64 精度折叠进分片词表头，串行步每步仅做 [B, 256] × [256, V/TP] 轻量 GEMV。",
            "• 同样保持 T_seq ≪ T_par: r = 256 维度远小于骨干隐藏维 d (如 4096~5120)，串行循环总耗时仅占单轮草稿的一小部分。",
        ],
        size=11.4, line_h=28.5, fill=C_INK,
    )

    # =========================================================================
    # L3: DSpark Lattice & Best-First Tree Expansion (SpecPilot §1 & §4.2) (y=1768..2496)
    # =========================================================================
    svg.panel(
        50, 1768, 1180, 728,
        "③ SpecPilot 关键发现: DSpark 建树必须依赖前词条件 (否则接受率腰斩!)",
        color=C_ROSE_DARK,
        subtitle="SpecPilot §1 & §4.2 · 将 DSpark Markov 头统一展开为条件词格树",
    )

    # Side-by-side comparison: Naive Marginal Tree vs. DSpark Markov Lattice Tree (y=1818..2178)
    svg.rect(76, 1818, 550, 358, fill=C_RED_LIGHT, stroke=C_RED_DARK, stroke_width=1.5, rx=10, dash="6,4")
    svg.text(94, 1840, "错误建树: 忽略 Markov 条件 (仅用骨干边际分 U_s)", size=12.8, weight="700", fill=C_RED_DARK, anchor="start")

    svg.box(350, 1906, 488, 52, "仅按骨干边际分数 U_s(y) 独立选子节点拼树", sublabel="等价退化回纯独立并行草稿 → 树分支充斥 'of problem' 类错配!", fill=C_RED, stroke=C_RED_DARK, size=11.8, sub_size=9.8)
    # Mini broken tree illustration
    svg.box(350, 1986, 130, 34, "Root: x₀", fill=C_BLUE_DARK, size=10.8)
    svg.arrow([(350, 2004), (242, 2042)], color_key="red")
    svg.arrow([(350, 2004), (458, 2042)], color_key="red")
    svg.box(242, 2060, 140, 34, '"of" (边际高)', fill="#FEE2E2", text_color=C_RED_DARK, stroke=C_RED_DARK, size=10.4)
    svg.box(458, 2060, 140, 34, '"no" (边际高)', fill="#FEE2E2", text_color=C_RED_DARK, stroke=C_RED_DARK, size=10.4)
    svg.arrow([(242, 2078), (242, 2110)], color_key="red")
    svg.arrow([(458, 2078), (458, 2110)], color_key="red")
    svg.box(242, 2128, 174, 34, '"problem" ❌ 错配!', fill=C_RED, size=10.4)
    svg.box(458, 2128, 174, 34, '"course" ❌ 错配!', fill=C_RED, size=10.4)

    svg.rect(648, 1818, 556, 358, fill=C_EMERALD_LIGHT, stroke=C_EMERALD_DARK, stroke_width=1.6, rx=10)
    svg.text(666, 1840, "正确建树: DSpark 条件词格 (按父节点代入公式 1)", size=12.8, weight="700", fill="#065F46", anchor="start")

    svg.box(926, 1906, 496, 52, "边得分: ℓ_s(y | parent) = base_s(y) + ⟨W₁[parent], W₂[:, y]⟩", sublabel="对每个入选父节点分别代入公式 (1) → 形成与 DFlash2 同构的条件词格!", fill=C_EMERALD_DARK, stroke="#065F46", size=11.4, sub_size=9.6)
    svg.box(926, 1986, 130, 34, "Root: x₀", fill=C_BLUE_DARK, size=10.8)
    svg.arrow([(926, 2004), (814, 2042)], color_key="emerald")
    svg.arrow([(926, 2004), (1038, 2042)], color_key="emerald")
    svg.box(814, 2060, 146, 34, 'parent = "of"', fill="#D1FAE5", text_color="#065F46", stroke=C_EMERALD_DARK, size=10.4)
    svg.box(1038, 2060, 146, 34, 'parent = "no"', fill="#D1FAE5", text_color="#065F46", stroke=C_EMERALD_DARK, size=10.4)
    svg.arrow([(814, 2078), (814, 2110)], color_key="emerald")
    svg.arrow([(1038, 2078), (1038, 2110)], color_key="emerald")
    svg.box(814, 2128, 178, 34, '"course" ✅ 高分!', fill=C_EMERALD_DARK, size=10.4)
    svg.box(1038, 2128, 178, 34, '"problem" ✅ 高分!', fill=C_EMERALD_DARK, size=10.4)

    # Bottom SpecPilot Results Callout (y=2196..2476)
    svg.rect(76, 2196, 1128, 278, fill="#FFF1F6", stroke=C_ROSE_DARK, stroke_width=1.5, rx=10)
    svg.text(96, 2220, "SpecPilot 对 DSpark 的三项关键系统实证 (§1, §4.2, §5.3, §6.5):", size=13.6, weight="700", fill=C_ROSE_DARK, anchor="start")
    svg.text_lines(
        96, 2250,
        [
            "1. 条件建树 vs. 无条件建树 (接受率差 2 倍!): 忽略 Markov 前词条件建出的树，每步接受的 token 数只有利用该条件建树的一半!",
            "2. 统一词格抽象 (与 DFlash2 共享 Best-First 建树器): 按父节点代入公式 (1) 后取 log_softmax，DSpark 词格可直接复用 DFlash2 的",
            "   最优优先宽树构建器；叠加 W12 + TLV 构成 SpecPilot 完整系统后，相对 Stock DSpark 单请求加速 2.38× (批处理 FP8 1.94×)。",
            "3. 高并发共享节点预算 (Shared Node Budget, §6.5): 批处理时不给每条请求硬分等大草稿树，而是按条件路径概率跨请求共享总节点预算，",
            "   把验证算力倾斜给高置信度请求——相比等大单请求树多接受 6%–14% tokens，与 DSpark 置信调度思想殊途同归!",
        ],
        size=11.5, line_h=34.0, fill=C_INK,
    )


def draw_center_spine(svg: SVGBuilder) -> None:
    cx = 1800
    svg.panel(
        1270, 304, 1060, 2192,
        "DSpark 半自回归起草 + 置信度调度主干数据流 (Bottom → Top)",
        color=C_EMERALD_DARK,
        fill="#FFFFFF",
        subtitle="1-Pass Parallel Backbone + Lightweight Sequential Head + Scheduler",
    )

    # =========================================================================
    # Top: Stage 4 Target Parallel Verification (y=350..662)
    # =========================================================================
    svg.rect(1306, 350, 988, 310, fill=C_TEAL_LIGHT, stroke=C_TEAL_DARK, stroke_width=2.0, rx=12)
    svg.text(1326, 374, "STAGE 4 · 目标模型无损并行验证 (Exact Pass · 自适应验证长度 m* ≤ γ)", size=14.2, weight="700", fill=C_TEAL_DARK, anchor="start")

    svg.box(
        cx, 434, 880, 58,
        "Emit τ = m_acc+1 ∈ [1, m*+1] Tokens (m_acc 匹配草稿 + 1 目标纠错/Bonus 词 G*)",
        sublabel="仅验证因果调度器放行的前缀 → 匹配聚合吞吐下，单用户生成速度较 MTP-1 提升 60%–85% (TPOT 显著降低!)",
        fill=C_EMERALD_DARK, stroke="#065F46", size=12.4, sub_size=10.1,
    )
    svg.arrow([(cx, 494), (cx, 465)], color_key="emerald", width=2.2)

    svg.box(
        cx, 534, 880, 72,
        "Frozen Target LLM (1 Forward Pass · M_total = B_req + ∑_r m_r* Rows)",
        sublabel="同步校验整个 Batch 内各请求的自适应长度前缀，避免必拒尾词挤占 Batch 计算与 KV 带宽",
        fill=C_TEAL, stroke=C_TEAL_DARK, size=13.2, sub_size=10.4,
    )

    svg.rect(1344, 612, 420, 38, fill="#FFFFFF", stroke=C_RED_DARK, stroke_width=1.4, rx=8)
    svg.text(1432, 631, "Target KV Cache", size=11.4, weight="700", fill=C_RED_DARK)
    svg.kv_slots(1632, 631, bar_w=11, bar_h=20, left_n=4, right_n=2, dots_w=22)

    svg.box(2014, 631, 456, 38, "提交锚点+m_acc 槽 KV & 隐藏态；G* 作下轮锚点", fill="#ECFDF5", text_color="#065F46", stroke="#059669", size=11.0)

    svg.arrow([(cx, 716), (cx, 662)], color_key="teal", width=2.4)
    svg.text(cx + 18, 688, "scheduled prefixes {m_r*} (M_total = B_req + ∑ m_r*)", size=10.4, mono=True, fill=C_TEAL_DARK, anchor="start")

    # =========================================================================
    # Stage 3: Hardware-Aware Causal Batch Scheduler (Algorithm 1, y=718..914)
    # =========================================================================
    svg.rect(1306, 718, 988, 196, fill=C_VIOLET_LIGHT, stroke=C_VIOLET_DARK, stroke_width=2.0, rx=12)
    svg.text(1326, 742, "STAGE 3 · 硬件感知因果批调度器 (DSpark Algorithm 1 · §3.2.2 & App. A.1)", size=13.8, weight="700", fill=C_VIOLET_DARK, anchor="start")

    svg.box(
        cx, 804, 880, 62,
        "批级吞吐率:  R({m_r}) = ∑_r (1 + ∑_{k=1..m_r} A_{r,k}) / [ T_draft + T_verify(B_req + ∑_r m_r) ]",
        sublabel="跨请求按 A_{r,k} 排序逐个接纳前缀扩展 · 关键因果早停: 遇首次 R 不增即停 (严禁偷看后续词，防选择偏差!)",
        fill=C_VIOLET, stroke=C_VIOLET_DARK, size=12.4, sub_size=10.0,
    )
    svg.box(1556, 876, 420, 44, "轻负载 (M_total 小): 保留长前缀 / 展开条件宽树", fill="#FFFFFF", text_color=C_VIOLET_DARK, stroke=C_VIOLET_DARK, size=11.4)
    svg.box(2044, 876, 420, 44, "高并发 (B_req 大): 因果早停截断低置信尾词，保吞吐", fill="#FFFFFF", text_color=C_ROSE_DARK, stroke=C_ROSE_DARK, size=11.4)

    svg.arrow([(cx, 964), (cx, 916)], color_key="emerald", width=2.4)
    svg.text(cx + 18, 940, "draft tokens x_{1..γ} + calibrated confidences ĉ_{1..γ}", size=10.6, mono=True, fill="#065F46", anchor="start")

    # =========================================================================
    # Stage 2: Lightweight Sequential Transition + Confidence Stage (y=966..1474)
    # =========================================================================
    svg.rect(1306, 966, 988, 508, fill=C_EMERALD_LIGHT, stroke=C_EMERALD_DARK, stroke_width=2.2, rx=12, dash="10,6")
    svg.text(1326, 992, "STAGE 2 · 超轻量串行转移头 + 置信度头 (step k = 1 .. γ · T_seq ≪ T_par)", size=14.2, weight="700", fill="#065F46", anchor="start")
    svg.badge(2166, 992, "自回归分解 P(X|x₀) = ∏ p_k", fill="#065F46", w=186, h=24, size=10.8)

    # Top of Stage 2: Sampled x_k + Confidence head side by side
    svg.box(
        1588, 1076, 476, 72,
        "Sample / Argmax x_k  (或展开 DSpark 条件词格)",
        sublabel="p_k(v | x_0, x_{<k}) = softmax( U_k(v) + B_k(x_0, x_{<k}, v) )\n原版挑单链 x_k；SpecPilot 对多父节点算条件边建树!",
        fill="#065F46", stroke="#022C22", size=12.2, sub_size=9.8,
    )
    svg.box(
        2078, 1076, 380, 72,
        "Confidence Head + Calibration",
        sublabel="c_k = σ( wᵀ [h_k ; W₁[x_{k−1}]] )\nTV 距离监督 + 后校准 → 生存概率 ĉ_k",
        fill=C_VIOLET_DARK, stroke="#4C1D95", size=12.2, sub_size=9.8,
    )

    # Combine (+) U_k + B_k
    svg.arrow([(1588, 1170), (1588, 1114)], color_key="emerald", width=2.2)
    svg.circle_op(1588, 1190, 18, "plus", fill=C_EMERALD_DARK, stroke="#065F46")

    # Left-in from Markov / RNN head, Right-in from U_k
    svg.box(
        1588, 1296, 476, 104,
        "Low-Rank Transition Bias Head  (r = 256)",
        sublabel=(
            "• Markov 变体: B(x_{k−1}, ·) = W₁[x_{k−1}] · W₂  (一阶低秩 Bigram)\n"
            "• RNN 变体:    s_k = GRU(s_{k−1}, W₁[x_{k−1}], h_k) → W₂ᵀ tanh(W_o z_k)\n"
            "仅依赖已确定前词 x_{k−1} (及状态 s_{k−1})，每步计算极轻!"
        ),
        fill=C_EMERALD, stroke="#047857", size=12.4, sub_size=9.8,
    )
    svg.arrow([(1588, 1244), (1588, 1210)], color_key="emerald", width=2.2)

    # Right branch holding precomputed U_k and h_k feeding (+) and Confidence Head
    svg.box(
        2078, 1296, 380, 104,
        "Precomputed Parallel Buffers",
        sublabel=(
            "• Base Logits U_k [V]: 直接送入左方 (+)\n"
            "• Backbone Hidden h_k [d]: 送入 RNN 头 & 置信度头\n"
            "所有 γ 个位置在 Stage 1 一次性算完!"
        ),
        fill=C_ORANGE_LIGHT, text_color="#92400E", stroke=C_ORANGE_DARK, stroke_width=1.8, size=12.2, sub_size=9.8,
    )
    # U_k -> (+)
    svg.arrow([(1888, 1272), (1854, 1272), (1854, 1190), (1608, 1190)], color_key="orange", width=2.0)
    # h_k -> Confidence Head
    svg.arrow([(2078, 1244), (2078, 1114)], color_key="violet", width=2.0)
    # W1[x_{k-1}] -> Confidence Head
    svg.arrow([(1826, 1320), (1868, 1320), (1868, 1152), (1960, 1152), (1960, 1114)], color_key="emerald", width=1.8, dash="5,4")

    # Autoregressive step loop feedback x_k -> x_{k-1} inside left gutter x=1326
    svg.arrow([(1350, 1076), (1326, 1076), (1326, 1320), (1348, 1320)], color_key="emerald", width=2.2, dash="6,4")
    svg.badge(1326, 1198, "x_k", fill="#065F46", w=38, h=22, size=10.4)

    # Bottom strip of Stage 2 showing exact scalar realized-token factorization
    svg.box(
        cx, 1434, 920, 42,
        "因果块分解:   P(X | x₀) = ∏_{k=1..γ} softmax( U_k + B_k(x₀, x_{<k}) )[x_k]   ·   兼得并行骨干速度与自回归连贯性!",
        fill="#FFFFFF", text_color="#065F46", stroke="#059669", stroke_width=1.5, size=11.8,
    )

    svg.arrow([(cx, 1524), (cx, 1476)], color_key="orange", width=2.4)
    svg.text(cx + 18, 1500, "h_{1..γ} [γ, d]  +  U_{1..γ} [γ, V]  (一次 Batched GEMM)", size=10.6, mono=True, fill=C_ORANGE_DARK, anchor="start")

    # =========================================================================
    # Stage 1: Heavy Parallel Backbone (y=1526..2034)
    # =========================================================================
    svg.rect(1306, 1526, 988, 508, fill="#FFFBF5", stroke=C_ORANGE_DARK, stroke_width=2.2, rx=12, dash="10,6")
    svg.text(1326, 1552, "STAGE 1 · 重型并行草稿骨干 (Parallel Stage · 1 Forward Pass · 承担 99% 算力)", size=14.0, weight="700", fill="#92400E", anchor="start")
    svg.badge(2172, 1552, "T_par 几乎独立于 γ", fill=C_ORANGE_DARK, w=172, h=24, size=10.8)

    svg.trap(
        cx, 1616, 620, 480, 62,
        "Shared Target LM-Head (d → V)  →  U_{1..γ} [γ, V]",
        sublabel="单次并行 Batched GEMM 算出全部 γ 个位置的基础词表分数 (无需在串行循环里重复算大 LM-Head!)",
        fill=C_BLUE, stroke=C_BLUE_DARK, size=12.8, sub_size=10.0,
    )
    svg.arrow([(cx, 1682), (cx, 1649)], color_key="orange", width=2.2)

    svg.rect(1366, 1684, 868, 224, fill="#FFFFFF", stroke=C_ORANGE_DARK, stroke_width=1.8, rx=10)
    svg.text(1386, 1706, "L_draft × Parallel Block Layers (Attention 在前 → Feed-Forward 在后 · DFlash 风格双向块)", size=12.8, weight="700", fill=C_ORANGE_DARK, anchor="start")

    # CORRECT Bottom-to-Top Transformer order: Attention FIRST (bottom y=1858) -> FFN SECOND (top y=1776)!
    svg.box(1646, 1776, 476, 52, "Feed-Forward (Dense SwiGLU 或 稀疏 MoE)", sublabel="1 次前向同时更新全部 γ 个槽位表示 → 输出 h_{1..γ} [γ, d]", fill=C_GREEN, stroke=C_GREEN_DARK, size=12.2, sub_size=9.8)
    svg.box(1646, 1858, 476, 56, "Context + Bidirectional Block Attention", sublabel="历史 Context KV 全可见 + 块内 γ×γ 全双向交互 (先执行)", fill=C_ORANGE, stroke=C_ORANGE_DARK, size=12.2, sub_size=9.8)
    svg.arrow([(1646, 1830), (1646, 1804)], color_key="blk", width=1.8)

    svg.rect(1928, 1744, 286, 146, fill=C_RED_LIGHT, stroke=C_RED_DARK, stroke_width=1.5, rx=8)
    svg.text(2071, 1766, "Draft Context KV Cache", size=11.4, weight="700", fill=C_RED_DARK)
    svg.kv_slots(2071, 1804, bar_w=11, bar_h=24, left_n=4, right_n=2, dots_w=22)
    svg.text(2071, 1856, "每层注入融合目标隐藏态\n直接送入下方 Block Attention", size=10.0, weight="600", fill=C_INK)
    # Connect Draft Context KV directly into the BOTTOM Attention box (y=1858)!
    svg.arrow([(1926, 1858), (1886, 1858)], color_key="red", width=2.0)

    # Anchor Packing Box (Key DSpark optimization!)
    svg.arrow([(cx, 1954), (cx, 1910)], color_key="blk", width=2.0)
    svg.box(
        cx, 1986, 880, 58,
        "Anchor-Packed Input [γ, d]:   [ embed(x_0),  MASK_1,  ...,  MASK_{γ−1} ]",
        sublabel="DSpark 改进: 直接把锚点 x_0 作为第 1 个预测位 → 输入 γ 个槽位直接产出 γ 个草稿 logits (省去额外 +1 位置计算)",
        fill="#FEF3C7", text_color="#92400E", stroke=C_ORANGE_DARK, stroke_width=1.8, size=12.2, sub_size=9.8,
    )

    # =========================================================================
    # Stage 0: Target Context Extraction & Anchor Token (y=2070..2472)
    # =========================================================================
    svg.rect(1306, 2070, 988, 402, fill=C_BLUE_LIGHT, stroke=C_BLUE_DARK, stroke_width=2.0, rx=12)
    # Centered heading between x=1560 (anchor arrow) and x=2268 (KV arrow) — zero arrow crossing!
    svg.text(1920, 2094, "STAGE 0 · 目标锚点与多层隐藏特征供给 (Prefill / 上轮 Verify)", size=13.8, weight="700", fill=C_BLUE_DARK, anchor="middle")

    svg.box(1560, 2170, 420, 62, "Anchor Token x_0 (示例中的 D)", sublabel="上轮目标验证产生的最新确认词 → 直接占 Pos 0 预测 Pos 1", fill=C_BLUE_DARK, stroke="#1E3A8A", size=12.4, sub_size=9.8)
    svg.arrow([(1560, 2138), (1560, 2017)], color_key="blue", width=2.4)

    svg.trap(2040, 2170, 420, 320, 66, "Target Feature Mix → Context KV", sublabel="提取多层目标隐藏态混合投影 → 写入各草稿层 Context KV", fill=C_INDIGO_DARK, stroke="#312E81", size=12.2, sub_size=9.8)
    svg.arrow([(2218, 2170), (2268, 2170), (2268, 1816), (2216, 1816)], color_key="red", width=2.2)
    svg.badge(2268, 2048, "Context KV", fill=C_RED_DARK, w=86, h=22, size=9.8)

    svg.box(cx, 2296, 880, 64, "Frozen Target LLM (Dense / MoE / Hybrid Architecture)", sublabel="为草稿骨干提供深层语义上下文，且仅按硬件调度器批准的自适应长度做验证", fill=C_BLUE, stroke=C_BLUE_DARK, size=12.8, sub_size=10.2)
    svg.arrow([(1560, 2262), (1560, 2203)], color_key="blue", width=2.0)
    svg.arrow([(2040, 2262), (2040, 2205)], color_key="indigo", width=2.0)

    svg.box(cx, 2408, 720, 50, "Verified Prefix Sequence x_{<t}  (示例: A B C)", sublabel="在生产级高并发系统中与匹配吞吐下可提升单用户生成速度 60%–85%", fill="#FFFFFF", text_color=C_BLUE_DARK, stroke=C_BLUE_DARK, stroke_width=1.6, size=12.4, sub_size=10.0)
    svg.arrow([(cx, 2382), (cx, 2330)], color_key="blk", width=2.0)

    # =========================================================================
    # Dashed Zoom-out Connectors (Center -> Left & Right Panels)
    # =========================================================================
    svg.zoom_line(1306, 1260, 1230, 520, color=C_EMERALD_DARK)
    svg.zoom_line(1306, 1340, 1230, 1340, color=C_INDIGO_DARK)
    svg.zoom_line(1306, 1076, 1230, 2000, color=C_ROSE_DARK)

    svg.zoom_line(2294, 1076, 2370, 560, color=C_VIOLET_DARK)
    svg.zoom_line(2294, 804, 2370, 1320, color=C_TEAL_DARK)


def draw_right_column(svg: SVGBuilder) -> None:
    # =========================================================================
    # R1: Confidence Head & Post-Hoc Calibration (y=304..986)
    # =========================================================================
    svg.panel(
        2370, 304, 1180, 682,
        "④ 置信度预测头与后校准 (Confidence Head & Calibration · §3.2.1)",
        color=C_VIOLET_DARK,
        subtitle="以分析接受率 TV 距离监督 · 精准估计累计前缀生存概率 A_k",
    )

    # Formula & Architecture Box (y=356..636)
    svg.rect(2396, 354, 1128, 286, fill=C_VIOLET_LIGHT, stroke=C_VIOLET_DARK, stroke_width=1.5, rx=10)
    svg.text(2416, 376, "A. 逐位置生存概率估计 (Eq. 7 & Eq. 8)", size=13.4, weight="700", fill=C_VIOLET_DARK, anchor="start")

    # Left: Forward prediction flow
    svg.box(2542, 456, 240, 62, "Concat [ h_k ; W₁[x_{k−1}] ]", sublabel="骨干隐态 [d] + 前词特征 [r]\n显式感知上一步采样结果!", fill="#FFFFFF", text_color=C_VIOLET_DARK, stroke=C_VIOLET_DARK, stroke_width=1.6, size=11.6, sub_size=9.5)
    svg.arrow([(2662, 456), (2710, 456)], color_key="violet", width=2.2)
    svg.box(2822, 456, 220, 62, "Linear wᵀ + Sigmoid σ", sublabel="极轻标量头 → c_k ∈ (0, 1)\n条件通过率 P(接受 k | 前缀全过)", fill=C_VIOLET, stroke=C_VIOLET_DARK, size=11.6, sub_size=9.5)
    svg.arrow([(2932, 456), (2980, 456)], color_key="violet", width=2.2)
    svg.box(3114, 456, 264, 62, "Post-Hoc Calibration", sublabel="纠正神经网络过度自信 (Overconfidence)\n输出无偏绝对概率 ĉ_k ∈ (0, 1)", fill=C_INDIGO_DARK, stroke="#312E81", size=11.8, sub_size=9.5)
    svg.arrow([(3246, 456), (3292, 456)], color_key="indigo", width=2.2)
    svg.box(3404, 456, 212, 62, "累计生存率 A_k", sublabel="A_k = ∏_{j=1..k} ĉ_j\nE[τ(m)] = 1 + ∑ A_k", fill=C_EMERALD_DARK, stroke="#065F46", size=11.8, sub_size=9.6)

    # Supervision equation box
    svg.box(
        2960, 566, 1076, 94,
        "训练监督标签 (总变差距离 TV Distance 精确解析接受率, Eq. 8):    c_k* = 1 − ½ ‖ p_k^d − p_k^t ‖₁",
        sublabel=(
            "• 相比简单启发式阈值 (只关心相对排序)，硬件调度器需要计算期望接受长度 E[τ(m)] = 1 + ∑_{k=1..m} ∏_{j=1..k} ĉ_j，\n"
            "  必须要求绝对概率数值准确! 因此 DSpark 在训练后对 c_k 做后校准 (Post-Hoc Calibration)，保证预测期望与真实接受数对齐。"
        ),
        fill="#FFFFFF", text_color=C_INK, stroke=C_VIOLET_DARK, stroke_width=1.5, size=12.4, sub_size=10.4,
    )

    # Bottom: Concrete Confidence Survival Curve visual (y=658..966)
    svg.rect(2396, 658, 1128, 306, fill="#FFFFFF", stroke=C_PERI_DARK, stroke_width=1.5, rx=10)
    svg.text(2416, 682, "B. 不同领域任务的累计前缀生存曲线 A_k = ∏ ĉ_j (示意曲线 · 说明为何固定块长浪费算力)", size=13.0, weight="700", fill=C_PERI_DARK, anchor="start")

    # Visual bar comparison for Code (high survival) vs Open Chat (fast decay)
    pos_x = [2518, 2652, 2786, 2920, 3054, 3188, 3322, 3456]
    code_surv = [0.96, 0.91, 0.85, 0.78, 0.70, 0.61, 0.52, 0.44]
    chat_surv = [0.84, 0.63, 0.41, 0.23, 0.11, 0.05, 0.02, 0.01]
    base_y = 892
    max_h = 152
    for idx in range(8):
        x_p = pos_x[idx]
        hc = code_surv[idx] * max_h
        hh = chat_surv[idx] * max_h
        svg.rect(x_p - 34, base_y - hc, 30, hc, fill=C_EMERALD_DARK, stroke="#065F46", stroke_width=1.0, rx=4)
        svg.text(x_p - 19, base_y - hc - 10, f"{code_surv[idx]:.2f}", size=9.6, weight="700", fill="#065F46", mono=True)
        svg.rect(x_p + 2, base_y - hh, 30, hh, fill=C_ROSE if idx >= 3 else C_ORANGE, stroke=C_ROSE_DARK if idx >= 3 else C_ORANGE_DARK, stroke_width=1.0, rx=4)
        svg.text(x_p + 17, base_y - hh - 10, f"{chat_surv[idx]:.2f}", size=9.6, weight="700", fill=C_ROSE_DARK if idx >= 3 else "#92400E", mono=True)
        svg.text(x_p, base_y + 16, f"Pos {idx+1}", size=10.4, weight="700", fill=C_MUTED, mono=True)

    # Pruning cutoff dashed vertical line for Chat at high load (after Pos 3)
    svg.add(
        f'<line x1="2853" y1="718" x2="2853" y2="914" stroke="{C_RED}" stroke-width="2.0" stroke-dasharray="6,4"/>',
        layer="arrows",
    )
    svg.badge(3164, 728, "闲聊高并发: Pos 4..8 生存率 <0.25 → 调度器果断剪除!", fill=C_RED, w=366, h=22, size=10.4)

    # Legend inside chart
    svg.rect(2418, 928, 14, 14, fill=C_EMERALD_DARK, rx=3)
    svg.text(2438, 935, "代码/结构化文本 (高生存率 → 保留长前缀 m*=7~8)", size=11.0, weight="600", fill=C_INK, anchor="start")
    svg.rect(2816, 928, 14, 14, fill=C_ORANGE, rx=3)
    svg.text(2836, 935, "开放对话保留段 (Pos 1..3)", size=11.0, weight="600", fill=C_INK, anchor="start")
    svg.rect(3034, 928, 14, 14, fill=C_ROSE, rx=3)
    svg.text(3054, 935, "高并发被剪除尾词 (Pos 4..8)", size=11.0, weight="700", fill=C_ROSE_DARK, anchor="start")

    # =========================================================================
    # R2: Hardware-Aware Prefix Scheduler under High Concurrency (y=1010..1744)
    # =========================================================================
    svg.panel(
        2370, 1010, 1180, 734,
        "⑤ 硬件感知前缀调度器 (Hardware-Aware Prefix Scheduler · §3.2.2)",
        color=C_TEAL_DARK,
        subtitle="按引擎实测负载动态裁剪验证长度 · 破解高并发吞吐退化难题",
    )

    # Top: Objective & Latency Surface Explanation (y=1060..1360)
    svg.rect(2396, 1060, 1128, 294, fill=C_TEAL_LIGHT, stroke=C_TEAL_DARK, stroke_width=1.5, rx=10)
    svg.text(2416, 1084, "A. 为什么高并发 Batching 下固定长度草稿反而变慢？", size=13.4, weight="700", fill=C_TEAL_DARK, anchor="start")

    # Two side-by-side regime boxes
    svg.rect(2416, 1110, 526, 224, fill="#FFFFFF", stroke=C_BLUE_DARK, stroke_width=1.5, rx=10)
    svg.box(2679, 1138, 492, 34, "轻负载 / 单请求 (Memory-Bound 甜点区)", fill=C_BLUE_DARK, size=11.8)
    svg.text_lines(
        2432, 1168,
        [
            "• 总验证行数 M_total 很小，读目标权重主宰步时",
            "• 额外多验 1 个低置信尾词的边际耗时 ΔT_verify ≈ 0",
            "• 哪怕尾词只有 15% 概率通过，多验依然正收益!",
            "• 调度器决策: 放行完整块长 (m* = γ) 或宽树验证",
        ],
        size=11.3, line_h=34.0, fill=C_INK,
    )

    svg.rect(2970, 1110, 534, 224, fill="#FFFFFF", stroke=C_RED_DARK, stroke_width=1.5, rx=10)
    svg.box(3237, 1138, 500, 34, "高并发 Batching (Compute / Attention-Bound)", fill=C_RED_DARK, size=11.8)
    svg.text_lines(
        2986, 1168,
        [
            "• 活跃请求数 B_req 大，每请求多验 1 词 → 总行数暴涨 B_req 行!",
            "• GEMM 跨过硬件 Tile 边界阶跃耗时 + 每请求 KV/Attention 叠加",
            "• 必拒尾词白白抢占其他活跃请求的 Batch 算力槽位 (Verification Waste)",
            "• 调度器决策: 按请求级 ĉ 精准剪枝 (短的 m*=1~2，高置信 m*=5~7)",
        ],
        size=11.3, line_h=34.0, fill=C_INK,
    )

    # Bottom: Offline Profile + Online Per-Request Scheduling Loop (y=1374..1722)
    svg.rect(2396, 1374, 1128, 348, fill="#FFFFFF", stroke=C_TEAL_DARK, stroke_width=1.6, rx=10)
    svg.text(2416, 1398, "B. 离线硬件画像 + 在线自适应调度闭环", size=13.4, weight="700", fill=C_TEAL_DARK, anchor="start")

    sched_boxes = [
        (2574, "1. 离线引擎耗时画像", "实测目标引擎在不同总验证\n行数 M_total 下的步耗时:\nT_verify(M_total) (含 Tile 阶跃)\n与草稿开销 T_draft", C_SKY_LIGHT, C_SKY_DARK),
        (2960, "2. 跨请求排序 + 因果早停", "跨全部请求按 A_{r,k} 降序接纳:\n在总行数 M_total 评估批吞吐率 R\n遇首次 R 不增立即停止接纳!\n(禁止前瞻后续词，防选择偏差)", C_VIOLET_LIGHT, C_VIOLET_DARK),
        (3346, "3. 输出各请求 m_r* (无损)", "仅保留正净收益的高置信前缀\n• 生产系统 (DeepSeek-V4 Flash):\n  匹配聚合吞吐下，单用户生成\n  速度较 MTP-1 提速 60%–85%!", C_EMERALD_LIGHT, "#065F46"),
    ]
    for i, (cx_s, ttl, body, bg, fg) in enumerate(sched_boxes):
        svg.rect(cx_s - 160, 1430, 320, 206, fill=bg, stroke=fg, stroke_width=1.5, rx=10)
        svg.box(cx_s, 1460, 292, 36, ttl, fill=fg, stroke="none", size=12.0)
        svg.text(cx_s, 1554, body, size=11.3, weight="600", fill=C_INK)
        if i < 2:
            svg.arrow([(cx_s + 160, 1534), (cx_s + 224, 1534)], color_key="teal", width=2.2)

    svg.box(
        2960, 1676, 1080, 50,
        "与 SpecPilot 共享批处理预算的统一性:   单请求靠宽树榨干免费权重带宽 · 高并发靠置信调度把有限验证行数分给最值得验的 Token!",
        fill=C_TEAL_DARK, stroke="#115E59", size=12.2,
    )

    # =========================================================================
    # R3: Cross-Architecture Comparison (EAGLE-3 vs DFlash2 vs DSpark) + Summary Card (y=1768..2496)
    # =========================================================================
    svg.panel(
        2370, 1768, 1180, 728,
        "⑥ 三大投机解码范式横向对照 (EAGLE-3 vs. DFlash2 vs. DSpark)",
        color=C_INK,
        subtitle="一目了然看清演进脉络与部署选型边界",
    )

    # Comparison Table (y=1818..2152)
    t_hdrs = ["对比维度", "EAGLE-3 (串行特征自回归)", "DFlash2 (全并行块+词格)", "DSpark (半自回归+调度)"]
    t_rows = [
        ("草稿骨干前向", "∝ K (串行 K 次 1L+LM头)", "1-Pass 骨干 (+ 1次选择器)", "1-Pass 重骨干 + 极轻串行头"),
        ("块内条件依赖", "天然自回归 (a_{s−1} ⊕ e)", "并行双线性 ⟨A⊙H(h), B⟩", "串行 Markov W₁W₂ / RNN"),
        ("草稿词格与建树", "Beam 动态树 + d2t 词表", "现成词格 (B−1位) → 宽树", "按父代公式(1) → 条件树"),
        ("高并发批处理", "需手动缩树宽与深度 K", "宽树高 Batch 易退化", "原生因果置信调度器裁剪"),
        ("最优部署甜点", "通用模型 / 高单步接受率", "单请求低延迟 / 宽树极限", "高并发生产服务 / 长块"),
    ]
    tx0 = 2396
    col_ws = [184, 314, 315, 315]
    col_fills = ["#F1F5F9", C_BLUE_LIGHT, C_ORANGE_LIGHT, C_EMERALD_LIGHT]
    col_tcs = [C_INK, C_BLUE_DARK, "#92400E", "#065F46"]

    ty = 1820
    # Header row
    cur_x = tx0
    for ci, (hdr, cw_c) in enumerate(zip(t_hdrs, col_ws)):
        svg.rect(cur_x, ty, cw_c - 3, 40, fill=C_INK if ci == 0 else col_tcs[ci], stroke="none", rx=5)
        svg.text(cur_x + (cw_c - 3) / 2, ty + 20, hdr, size=11.4, weight="700", fill="#FFFFFF")
        cur_x += cw_c
    ty += 46

    for r_idx, row in enumerate(t_rows):
        cur_x = tx0
        for ci, (val, cw_c) in enumerate(zip(row, col_ws)):
            bg = col_fills[ci] if r_idx % 2 == 0 else "#FFFFFF"
            svg.rect(cur_x, ty, cw_c - 3, 52, fill=bg, stroke="#CBD5E1", stroke_width=1.0, rx=5)
            svg.text(
                cur_x + (cw_c - 3) / 2, ty + 26, val,
                size=11.1, weight="700" if ci == 0 else "600",
                fill=col_tcs[ci] if ci == 0 else C_INK,
            )
            cur_x += cw_c
        ty += 56

    # Signature Dark-Slate Summary Card (y=2164..2472)
    svg.rect(2396, 2164, 1128, 308, fill="#1E293B", stroke="#0F172A", stroke_width=1.6, rx=12)
    svg.text(2420, 2192, "DSpark 推理核心要点速览 (Key Takeaways)", size=15.0, weight="700", fill="#FDE68A", anchor="start")

    left_notes = [
        "1. 半自回归两段解耦 (99% 并行 + 1% 串行):",
        "   重骨干 1 次前向算齐 h_k 与 U_k；轻量头串行补齐词间条件依赖。",
        "2. 两种低秩串行头 (r = 256):",
        "   Markov 头 B = W₁W₂ 极简快；门控 RNN 头 s_k 记住整块前缀。",
        "3. 锚点复用输入 [x₀, MASK×(γ−1)]:",
        "   γ 个槽位直接产出 γ 个草稿预测，省去冗余输入位置。",
    ]
    right_notes = [
        "4. 校准置信度 + 因果批调度 (Alg. 1):",
        "   TV 监督 + 后校准 ĉ_k，总行数画像 + 首次不增即停防偏差。",
        "5. 条件词格建树 + 系统叠加 (SpecPilot):",
        "   条件建树防 τ 腰斩；叠加 W12/TLV 整套系统较 Stock 提速 2.38×。",
        "6. 面向真实生产高并发的核心哲学:",
        "   好草稿不仅要“猜得长”，更要在不同负载下“验得准、不浪费”。",
    ]
    svg.text_lines(2420, 2224, left_notes, size=11.9, line_h=34.0, fill="#F8FAFC")
    svg.text_lines(2978, 2224, right_notes, size=11.9, line_h=34.0, fill="#F8FAFC")


def draw_footer(svg: SVGBuilder) -> None:
    svg.text(
        W / 2,
        2532,
        "References: Cheng et al., DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation (arXiv:2607.05147) · SpecPilot (arXiv:2611.02501)",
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
    svg_path = out_dir / "dspark_inference_architecture.svg"
    png_path = out_dir / "dspark_inference_architecture.png"
    jpg_path = out_dir / "dspark_inference_architecture.jpg"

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

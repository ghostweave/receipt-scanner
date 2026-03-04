#!/usr/bin/env python3
"""
render_receipt.py — Render receipt JSON as a clean thermal-paper-style PNG.

Usage:
    python3 render_receipt.py <receipt.json> [output.png]

JSON format (as produced by crop_receipt pipeline):
    {"store": "...", "lines": [{"text": "...", "align": "left|center|right",
                                 "style": "normal|bold|separator"}, ...]}

Or pass a JSON array and all receipts are rendered.
"""

import sys
import json
import textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# ── Config ────────────────────────────────────────────────────────────────────
# NotoSansMonoCJK: full Unicode monospace — Latin + Japanese/Chinese/Korean
# Falls back to Courier if not installed.
_NOTO_CJK  = "/Users/synthweave/Library/Fonts/NotoSansMonoCJKjp-Regular.otf"
_NOTO_BOLD = "/Users/synthweave/Library/Fonts/NotoSansMonoCJKjp-Bold.otf"
_COURIER   = "/System/Library/Fonts/Courier.ttc"
import os as _os
FONT_PATH       = _NOTO_CJK  if _os.path.exists(_NOTO_CJK)  else _COURIER
FONT_PATH_BOLD  = _NOTO_BOLD if _os.path.exists(_NOTO_BOLD) else _COURIER
FONT_SIZE       = 28        # px — tight thermal-print feel
FONT_SIZE_SMALL = 22
LINE_SPACING    = 6         # extra px between lines
PAD_H           = 60        # left/right padding
PAD_V           = 70        # top/bottom padding
RECEIPT_WIDTH   = 800       # px total image width
CHARS_PER_LINE  = 38        # matches the original receipt char width

BG_COLOR   = (252, 250, 245)   # warm off-white — thermal paper
TEXT_COLOR = (15, 15, 15)
SEP_COLOR  = (80, 80, 80)
SHADOW_COLOR = (200, 198, 190)

# ── Fonts ─────────────────────────────────────────────────────────────────────

def load_fonts():
    f_normal = ImageFont.truetype(FONT_PATH,      FONT_SIZE)
    f_bold   = ImageFont.truetype(FONT_PATH_BOLD, FONT_SIZE)
    f_small  = ImageFont.truetype(FONT_PATH,      FONT_SIZE_SMALL)
    return f_normal, f_bold, f_small


# ── Rendering ─────────────────────────────────────────────────────────────────

def char_width(font):
    """Width of a single monospace character."""
    bb = font.getbbox("M")
    return bb[2] - bb[0]


def draw_receipt(receipt: dict, output_path: str):
    f_normal, f_bold, f_small = load_fonts()

    cw       = char_width(f_normal)
    line_h   = FONT_SIZE + LINE_SPACING
    inner_w  = RECEIPT_WIDTH - 2 * PAD_H

    # Pre-process lines: wrap long lines
    processed = []
    for line in receipt["lines"]:
        text  = line["text"]
        align = line.get("align", "left")
        style = line.get("style", "normal")

        if style == "separator":
            processed.append({"text": "-" * CHARS_PER_LINE, "align": "left",
                               "style": "separator", "font": f_small})
        elif text == "":
            processed.append({"text": "", "align": "left",
                               "style": "blank", "font": f_normal})
        else:
            font = f_bold if style == "bold" else f_normal
            processed.append({"text": text, "align": align,
                               "style": style, "font": font})

    # Calculate total height
    total_h = PAD_V * 2 + len(processed) * line_h

    # ── Create image ──────────────────────────────────────────────────────────
    img  = Image.new("RGB", (RECEIPT_WIDTH, total_h), BG_COLOR)
    draw = ImageDraw.Draw(img)

    # Subtle edge shadow to give receipt a slight lifted feel
    for i in range(6):
        alpha = int(30 * (1 - i / 6))
        c = tuple(max(0, BG_COLOR[j] - alpha) for j in range(3))
        draw.line([(i, 0), (i, total_h)], fill=c)
        draw.line([(RECEIPT_WIDTH - 1 - i, 0), (RECEIPT_WIDTH - 1 - i, total_h)], fill=c)

    # ── Draw lines ────────────────────────────────────────────────────────────
    y = PAD_V
    for item in processed:
        text  = item["text"]
        align = item["align"]
        style = item["style"]
        font  = item["font"]

        if style in ("blank",):
            y += line_h
            continue

        if style == "separator":
            mid_y = y + line_h // 2
            draw.line([(PAD_H, mid_y), (RECEIPT_WIDTH - PAD_H, mid_y)],
                      fill=SEP_COLOR, width=1)
            y += line_h
            continue

        # Measure text
        bb = font.getbbox(text)
        tw = bb[2] - bb[0]

        if align == "center":
            x = PAD_H + (inner_w - tw) // 2
        elif align == "right":
            x = RECEIPT_WIDTH - PAD_H - tw
        else:
            x = PAD_H

        color = TEXT_COLOR
        draw.text((x, y), text, font=font, fill=color)
        y += line_h

    # ── Slight noise texture for thermal paper feel ───────────────────────────
    import random
    rng = random.Random(42)
    px  = img.load()
    for _ in range(total_h * RECEIPT_WIDTH // 40):
        rx = rng.randint(0, RECEIPT_WIDTH - 1)
        ry = rng.randint(0, total_h - 1)
        v  = rng.randint(-6, 6)
        r, g, b = px[rx, ry]
        px[rx, ry] = (
            max(0, min(255, r + v)),
            max(0, min(255, g + v)),
            max(0, min(255, b + v)),
        )

    img.save(output_path, "PNG", optimize=True)
    print(f"[render_receipt] saved {RECEIPT_WIDTH}x{total_h} → {output_path}")
    return output_path


def render_from_file(json_path: str, output_path: str = None):
    data = json.loads(Path(json_path).read_text())
    receipts = data if isinstance(data, list) else [data]
    outputs  = []
    for i, receipt in enumerate(receipts):
        if output_path:
            p = output_path if len(receipts) == 1 else \
                str(Path(output_path).parent / f"{Path(output_path).stem}_{i}{Path(output_path).suffix}")
        else:
            name = receipt.get("store", f"receipt_{i}").replace(" ", "_").replace("/", "-")
            p = f"/tmp/{name}_{i}.png"
        draw_receipt(receipt, p)
        outputs.append(p)
    return outputs


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    outputs = render_from_file(sys.argv[1],
                               sys.argv[2] if len(sys.argv) > 2 else None)
    for o in outputs:
        print(o)

# receipt-scanner

Two-script Python toolkit for processing receipt photos — cropping/perspective correction and clean re-rendering from extracted text.

## Scripts

### `crop_receipt.py`
Perspective-corrects and crops a receipt photo using computer vision.

**Pipeline:**
1. Detects background type (dark vs light, hand-held vs flat)
2. Routes to the appropriate segmentation strategy:
   - **`white-paper-hsv`** — hand-held in dark/mixed lighting; HSV saturation separates paper from skin and background
   - **`bright-region`** — white receipt on dark surface (granite, wood); brightness thresholding + exact corner extraction
   - **`text-density`** — white receipt on white/light surface; Sobel gradient finds text clusters, not paper edges
   - **`edge-canny`** — fallback for high-contrast scenes
   - **`brightness-fallback`** — axis-aligned crop, last resort
3. Applies perspective transform to produce a flat top-down view

```bash
python3 crop_receipt.py input.jpg [output.jpg]
# Prints output path to stdout, method used to stderr
```

**Requirements:** `opencv-python`, `numpy`

---

### `render_receipt.py`
Renders a receipt JSON (extracted via vision model) as a clean thermal-paper-style PNG. Photo quality becomes irrelevant — crumpled, hand-held, bad lighting all produce the same clean output.

```bash
python3 render_receipt.py receipt.json [output.png]
```

**JSON format:**
```json
{
  "store": "Store Name",
  "lines": [
    {"text": "ITEM NAME          12,50", "align": "left",   "style": "normal"},
    {"text": "YHTEENSÄ           12,50", "align": "left",   "style": "bold"},
    {"text": "---",                      "align": "left",   "style": "separator"},
    {"text": "Centred footer",           "align": "center", "style": "normal"}
  ]
}
```

**`align`:** `left` | `center` | `right`  
**`style`:** `normal` | `bold` | `separator`

Pass a JSON array to render multiple receipts in one call.

**Requirements:** `Pillow`, Courier font (macOS: `/System/Library/Fonts/Courier.ttc`)

---

## Typical Workflow

```bash
# Step 1 (optional): correct the photo
python3 crop_receipt.py photo.jpg cropped.jpg

# Step 2: extract text with a vision model, save to receipt.json

# Step 3: render clean receipt
python3 render_receipt.py receipt.json clean_receipt.png
```

The render step eliminates any need for Step 1 — even a badly photographed receipt produces a pixel-perfect clean output as long as the text is readable.

## Strategy Selection Logic

```
border_mean < 125  →  dark background
  skin_frac > 45%  →  hand-held  →  white-paper-hsv
  else             →  flat       →  bright-region → edge-canny → text-density

border_mean ≥ 125  →  light background
                   →  text-density → edge-canny
```

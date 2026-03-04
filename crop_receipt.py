#!/usr/bin/env python3
"""
crop_receipt.py — Document scanner with perspective correction.

Primary strategy: text-density detection.
  - Compute gradient magnitude (Sobel) → binary text mask
  - Dilate aggressively to merge text lines into one document blob
  - Take minAreaRect of blob → perspective transform
  - Works even when receipt paper and background are the same colour.

Fallback chain:
  - CLAHE-enhanced Canny (multiple thresholds)
  - LAB L-channel Canny
  - Adaptive threshold
  - Axis-aligned brightness crop

Usage:
    python3 crop_receipt.py <input_image> [output_image]
"""

import sys
import cv2
import numpy as np
from pathlib import Path


# ── Geometry ──────────────────────────────────────────────────────────────────

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s    = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image, pts):
    rect   = order_points(pts)
    tl, tr, br, bl = rect
    width  = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
    height = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))
    dst    = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype="float32")
    M      = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (width, height))


def expand_quad(pts, ih, iw, pad_frac=0.02, top_extra=0.0):
    """
    Push each corner outward by pad_frac of the longer dimension.
    top_extra: additional upward push (fraction of ih) for top corners,
               to capture headers / logo areas above the first text line.
    """
    cx = pts[:, 0].mean()
    cy = pts[:, 1].mean()
    pad = max(ih, iw) * pad_frac
    out = pts.copy()
    for i, (x, y) in enumerate(pts):
        dx = x - cx
        dy = y - cy
        norm = max(np.sqrt(dx*dx + dy*dy), 1e-6)
        out[i, 0] = np.clip(x + dx / norm * pad, 0, iw - 1)
        out[i, 1] = np.clip(y + dy / norm * pad, 0, ih - 1)
        # Extra nudge upward for the two "top" corners
        if top_extra > 0 and y < cy:
            out[i, 1] = np.clip(out[i, 1] - ih * top_extra, 0, ih - 1)
    return out


def minrect_pts(contour):
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    return box.astype("float32")


# ── Strategy 1: text-density (PRIMARY) ───────────────────────────────────────

def find_by_text_density(image, min_area_frac=0.10):
    """
    Receipts have lots of internal text contrast even on same-colour backgrounds.

    Algorithm:
      1. Sobel gradient magnitude → binary text-pixel mask
      2. Small dilation to connect chars → words → lines (two-pass)
      3. Convex hull of the merged blob
      4. Approximate hull as a quadrilateral
      5. Expand by a tight fixed margin to include blank receipt edges

    The two-pass dilation (small then medium) is the key: we connect text
    without bleeding far into the background.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ih, iw = gray.shape
    min_area = ih * iw * min_area_frac

    smooth = cv2.bilateralFilter(gray, 9, 75, 75)
    gx  = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    gy  = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    mag = np.clip(mag / mag.max() * 255, 0, 255).astype(np.uint8)

    for g_thresh in (25, 15, 10):
        _, tmask = cv2.threshold(mag, g_thresh, 255, cv2.THRESH_BINARY)

        # Pass 1: small kernel → connect character strokes within a word/line
        k_small = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        blob    = cv2.dilate(tmask, k_small, iterations=3)   # ~15 px total

        # Pass 2: medium kernel → bridge inter-line gaps (but not far beyond doc)
        gap     = max(8, int(max(ih, iw) * 0.015))           # ≈1.5 % → ~18 px
        k_mid   = cv2.getStructuringElement(cv2.MORPH_RECT, (gap, gap))
        blob    = cv2.dilate(blob, k_mid, iterations=2)       # ~36 px total
        blob    = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, k_mid)

        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for c in contours[:3]:
            if cv2.contourArea(c) < min_area:
                continue

            hull = cv2.convexHull(c)

            # Option A: tight quad from convex hull
            peri = cv2.arcLength(hull, True)
            for eps in (0.02, 0.04, 0.07, 0.10):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.contourArea(approx) >= min_area:
                    pts = approx.reshape(4, 2).astype("float32")
                    pts = expand_quad(pts, ih, iw, pad_frac=0.045, top_extra=0.05)
                    return pts

            # Option B: minAreaRect (handles rotation cleanly)
            pts = minrect_pts(hull)
            pts = expand_quad(pts, ih, iw, pad_frac=0.045, top_extra=0.05)
            return pts

    return None


# ── Strategy 2-4: edge-based (FALLBACKS) ─────────────────────────────────────

def _try_quad_in_edges(edge_mask, min_area):
    contours, _ = cv2.findContours(edge_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for c in contours[:10]:
        if cv2.contourArea(c) < min_area:
            break
        peri = cv2.arcLength(c, True)
        for eps in (0.02, 0.03, 0.05):
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4 and cv2.contourArea(approx) >= min_area:
                return approx.reshape(4, 2).astype("float32")
    return None


def quad_is_bright(image, pts, min_brightness_ratio=1.15):
    """
    Return True if the mean brightness inside pts is significantly higher
    than outside — confirms we captured the bright document, not background.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ih, iw = gray.shape
    mask = np.zeros((ih, iw), dtype=np.uint8)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    inside  = gray[mask == 255].mean() if mask.any() else 0
    outside = gray[mask == 0  ].mean() if (mask == 0).any() else 0
    return inside >= outside * min_brightness_ratio


def mask_to_4corners(mask):
    """
    Extract the 4 true document corners from a binary mask by finding
    extreme points in all 4 diagonal directions.
    This avoids convex-hull approximation errors.
    """
    coords = np.column_stack(np.where(mask == 255)[::-1])  # (x, y)
    if len(coords) < 4:
        return None
    s    = coords.sum(axis=1)
    diff = coords[:, 0] - coords[:, 1]
    tl = coords[np.argmin(s)]
    br = coords[np.argmax(s)]
    tr = coords[np.argmax(diff)]
    bl = coords[np.argmin(diff)]
    return np.array([tl, tr, br, bl], dtype="float32")


def find_by_white_paper(image):
    """
    Segment by HSV saturation: paper = low saturation regardless of brightness.
    This handles dim/unevenly-lit receipts and hand-held shots where the top
    of the receipt may be darker than the bottom.

    Skin tone has higher saturation than white paper, so fingers are naturally
    excluded. Pure-black pixels (sat=0 but also dark) are filtered by gray>25.
    """
    hsv  = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ih, iw = gray.shape
    min_area = ih * iw * 0.08

    s_ch = hsv[:, :, 1]

    for sat_max in (45, 55, 65):
        mask = (s_ch < sat_max).astype(np.uint8) * 255
        mask[gray < 25] = 0   # exclude pure-black background pixels

        # Bridge finger gaps — fingers can be 60-100px wide at working resolution
        k_fill = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 40))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_fill, iterations=3)
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for c in contours[:3]:
            if cv2.contourArea(c) < min_area:
                continue
            c_mask = np.zeros((ih, iw), dtype=np.uint8)
            cv2.drawContours(c_mask, [c], -1, 255, thickness=cv2.FILLED)
            pts = mask_to_4corners(c_mask)
            if pts is not None:
                # No brightness check here — saturation is already the discriminator
                return expand_quad(pts, ih, iw, pad_frac=0.04, top_extra=0.01)

    return None


def find_by_bright_region(image):
    """
    High-contrast strategy: isolate the bright white document region directly.
    Uses exact extreme-point corner detection rather than hull approximation,
    giving accurate document corners even on slightly rotated/angled receipts.
    Works well when receipt is white on a dark background.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ih, iw = gray.shape
    min_area = ih * iw * 0.10

    for thresh_val in (200, 180, 160, 140):
        _, mask = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
        # Fill holes from text (dark on white) without inflating the boundary
        k_fill = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_fill)
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for c in contours[:3]:
            if cv2.contourArea(c) < min_area:
                continue

            # Build a clean filled mask for just this contour
            c_mask = np.zeros((ih, iw), dtype=np.uint8)
            cv2.drawContours(c_mask, [c], -1, 255, thickness=cv2.FILLED)

            pts = mask_to_4corners(c_mask)
            if pts is None:
                continue
            if quad_is_bright(image, pts):
                # Tiny expansion — just for sub-pixel / margin rounding
                return expand_quad(pts, ih, iw, pad_frac=0.012, top_extra=0.008)

    return None


def find_by_edges(image):
    gray     = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ih, iw   = gray.shape
    min_area = ih * iw * 0.12
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    k3       = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    lab    = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch   = clahe.apply(lab[:, :, 0])
    cg     = clahe.apply(gray)

    configs = [(75, 200, 2), (50, 150, 2), (30, 100, 3), (15, 80, 4)]
    for src in (cv2.GaussianBlur(gray,(5,5),0),
                cv2.GaussianBlur(cg,(5,5),0),
                cv2.GaussianBlur(l_ch,(5,5),0)):
        for lo, hi, dil in configs:
            edges = cv2.Canny(src, lo, hi)
            edges = cv2.dilate(edges, k3, iterations=dil)
            pts   = _try_quad_in_edges(edges, min_area)
            if pts is not None and quad_is_bright(image, pts):
                return pts

    # Adaptive threshold
    for src in (gray, cg):
        thresh = cv2.adaptiveThreshold(
            cv2.GaussianBlur(src,(11,11),0),
            255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        thresh = cv2.bitwise_not(thresh)
        thresh = cv2.dilate(thresh, k3, iterations=2)
        pts = _try_quad_in_edges(thresh, min_area)
        if pts is not None and quad_is_bright(image, pts):
            return pts

    return None


# ── Strategy 5: brightness fallback (last resort) ────────────────────────────

def brightness_fallback(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    col_means = gray.mean(axis=0)
    thr  = np.percentile(col_means, 40)
    left  = next((x for x in range(w)        if col_means[x] > thr), 0)
    right = next((x for x in range(w-1,-1,-1) if col_means[x] > thr), w-1)
    band  = gray[:, left:right]
    rb    = np.sum(band > 200, axis=1)
    mb    = max(20, (right - left) * 0.08)
    top    = next((y for y in range(h)         if rb[y] > mb), 0)
    bottom = next((y for y in range(h-1,top,-1) if rb[y] > mb), h-1)
    pad = 20
    return image[max(0,top-pad):min(h,bottom+pad),
                 max(0,left-pad):min(w,right+pad)]


# ── Main ──────────────────────────────────────────────────────────────────────

def background_is_dark(image, dark_threshold=125):
    """
    Returns True if the image border pixels are dark (e.g. dark table/granite),
    meaning simple brightness thresholding can cleanly isolate the document.
    Returns False for light backgrounds (white fabric, desk) where
    bright-region isolation would confuse background with document.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    border = np.concatenate([
        gray[:20, :].ravel(), gray[-20:, :].ravel(),
        gray[:, :20].ravel(), gray[:, -20:].ravel()
    ])
    return float(border.mean()) < dark_threshold


def find_document_contour(image):
    """
    Choose detection strategy based on background contrast:
      - High contrast (dark bg, light doc) → Canny edges work well → try first
      - Low contrast (similar bg, e.g. white-on-white) → text-density primary
    """
    dark_bg = background_is_dark(image)

    if dark_bg:
        # Detect whether a hand is holding the receipt by checking for skin tone
        # (warm-hued, medium-sat pixels). Granite/wood don't have skin tone.
        hsv_full = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h_ch = hsv_full[:, :, 0]
        s_ch = hsv_full[:, :, 1]
        v_ch = hsv_full[:, :, 2]
        # Skin: hue 0-25° (warm) OR 160-180° (wraps), sat 30-200, val > 50
        skin_mask = (((h_ch < 25) | (h_ch > 160)) &
                     (s_ch > 30) & (s_ch < 200) & (v_ch > 50))
        skin_frac = skin_mask.mean()
        hand_held = skin_frac > 0.45   # granite ~30%, real hands ~70%+

        if hand_held:
            # Hand-held: white-paper HSV avoids confusing skin with paper
            pts = find_by_white_paper(image)
            if pts is not None:
                return pts, "white-paper-hsv"

        # Flat on dark surface (granite, wood, desk): bright-region is reliable
        pts = find_by_bright_region(image)
        if pts is not None:
            return pts, "bright-region"
        pts = find_by_edges(image)
        if pts is not None:
            return pts, "edge-canny"
        pts = find_by_text_density(image)
        if pts is not None:
            return pts, "text-density"
    else:
        # Light background (white fabric, desk, paper) — bright-region can't
        # distinguish receipt from background; use text-density instead
        pts = find_by_text_density(image)
        if pts is not None:
            return pts, "text-density"
        pts = find_by_edges(image)
        if pts is not None:
            return pts, "edge-canny"

    return None, None


def crop_receipt(input_path: str, output_path: str = None) -> str:
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Could not read image: {input_path}")

    h, w   = img.shape[:2]
    scale  = min(1.0, 1200 / max(h, w))
    small  = cv2.resize(img, (int(w * scale), int(h * scale)))

    pts, method = find_document_contour(small)

    if pts is not None:
        pts_full = pts / scale
        result   = four_point_transform(img, pts_full)
    else:
        result = brightness_fallback(img)
        method = "brightness-fallback"

    print(
        f"[crop_receipt] method={method}  "
        f"in={w}x{h}  out={result.shape[1]}x{result.shape[0]}",
        file=sys.stderr
    )

    if output_path is None:
        p = Path(input_path)
        output_path = str(p.parent / f"{p.stem}_cropped{p.suffix}")

    cv2.imwrite(output_path, result, [cv2.IMWRITE_JPEG_QUALITY, 93])
    return output_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    out = crop_receipt(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(out)

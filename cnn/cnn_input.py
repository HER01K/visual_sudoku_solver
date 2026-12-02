"""
cnn_input.py - The input format the CNN expects (28x28, white digit on black, centered, and scaled)

Shared by the training data scripts and main.py so both prepare digits the same way for the CNN
"""

import cv2
import numpy as np
from PIL import Image
import struct

# Cell -> CNN input settings (the preprocessor returns whole cells, grid lines included)
CELL_TRIM = 0.14           # fraction trimmed off each side of a cell to drop grid lines
MIN_CONTRAST = 30          # ink must beat the paper by this much (0-255) or the cell is empty
INK_FRACTION = 0.5         # pixels at least this fraction of the peak ink count as strokes
MIN_BLOB_FRACTION = 0.003  # ignore specks smaller than this share of the cell
MIN_EDGE_BLOB = 0.15       # pieces touching the trimmed edge thinner than this are leftover grid line
MIN_INK_FRACTION = 0.015   # total digit area below this share of the cell -> empty
MEDIAN_BLUR_SIZE = 5       # removes speck noise before measuring ink "colour"


def normalize_img(img, threshold=128, box=20, size=28):
    arr = np.asarray(img)
    mask = arr > threshold
    if not mask.any():
        return np.zeros((size, size), dtype=np.uint8)

    # Find where digit is in image
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))

    # Crop image to just digit
    crop = arr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].astype(np.uint8)
    crop_h, crop_w = crop.shape

    scale = box / max(crop_h, crop_w)
    w = max(1, round(crop_w * scale))
    h = max(1, round(crop_h * scale))
    crop = Image.fromarray(crop).resize((w, h), Image.Resampling.LANCZOS)

    # Center crop in canvas using center of mass
    c = np.asarray(crop, dtype=np.float64)
    total = c.sum() or 1.0
    ys, xs = np.indices(c.shape)

    center_x = (xs * c).sum() / total
    center_y = (ys * c).sum() / total
    center = (size - 1) / 2

    offset_x = int(np.clip(round(center - center_x), 0, size - w))
    offset_y = int(np.clip(round(center - center_y), 0, size - h))

    canvas = Image.new("L", (size, size), 0)
    canvas.paste(crop, (offset_x, offset_y))

    # Normalize values so that brightest value in image is set to 255
    out = np.asarray(canvas, dtype=np.float32)
    peak = out.max()
    if peak > 0:
        out *= 255.0 / peak

    return out.round().astype(np.uint8)


def keep_digit_blobs(mask: np.ndarray) -> np.ndarray:
    """Drop specks and leftover gridlines, keeping on the pieces of a mask that could be part of the digit"""
    ch, cw = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        touches_edge = x == 0 or y == 0 or x + bw == cw or y + bh == ch
        line_like = touches_edge and min(bw / cw, bh / ch) < MIN_EDGE_BLOB
        if line_like or area < MIN_BLOB_FRACTION * ch * cw:
            continue
        keep[labels == i] = 1

    return keep


def cell_to_cnn_input(jpg: bytes) -> bytes:
    """One cell (JPEG bytes) -> 784 bytes: 28x28, white digit on black, or zeros if empty."""
    cell = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = cell.shape
    my, mx = int(round(h * CELL_TRIM)), int(round(w * CELL_TRIM))
    crop = cv2.medianBlur(cell[my:h - my, mx:w - mx], MEDIAN_BLUR_SIZE)

    paper = np.median(crop)
    ink = np.clip(paper - crop.astype(np.float32), 0, None)
    blank = bytes(28 * 28)

    strokes = keep_digit_blobs((ink >= MIN_CONTRAST).astype(np.uint8))
    peak = float((ink * strokes).max())
    if peak < MIN_CONTRAST:
        return blank

    keep = keep_digit_blobs((ink >= INK_FRACTION * peak).astype(np.uint8))
    if keep.sum() < MIN_INK_FRACTION * keep.size:
        return blank

    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))  # retains anti-aliased stroke edges
    digit = np.clip(ink, 0, peak) * keep
    digit = np.clip(digit * (255.0 / digit.max()), 0, 255).astype(np.uint8)
    return normalize_img(digit).tobytes()


def write_idx(prefix, x, y):
    x = np.ascontiguousarray(x, dtype=np.uint8)

    with open(f"{prefix}-images.idx3-ubyte", "wb") as f:
        f.write(struct.pack(">IIII", 2051, len(x), 28, 28))
        f.write(x.tobytes())

    with open(f"{prefix}-labels.idx1-ubyte", "wb") as f:
        f.write(struct.pack(">II", 2049, len(y)))
        f.write(y.astype(np.uint8).tobytes())

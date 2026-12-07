"""
sudoku_cells.py - Find a sudoku grid in a photo, straighten it, and split it
into a 9x9 array of JPEG-encoded cell images.

Images must be provided roughly upright (tilted less than ~40 degrees). Past
~45 degrees the grid is still found, but the cells come out rotated by 90.

Usage:
    from sudoku_cells import extract_cells
    cells = extract_cells("photo.jpg")      # 9x9 list of JPEG bytes
    cells[0][0]                              # top-left cell, as .jpg bytes
    if not cells: ...                        # [] means no grid was found

To visually check the output, pass debug_dir="debug" and open debug/debug_cells.jpg,
or build the same picture with make_cell_sheet(split_cells(warped)).

Or from the command line (debug images go to preprocessing/debug/):
    python sudoku_cells.py photo.jpg                # find the grid, save debug images
    python sudoku_cells.py photo.jpg --out cells    # also write the 81 cells

To check it against the datasets, run check_dataset.py. Unit tests are in
test_sudoku_cells.py.

Requires: pip install opencv-python numpy    (OpenCV >= 5)
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


# Settings
DEBUG_DIR = None                  # set to a folder name (e.g. "./debug") to save debug images
CLI_DEBUG_DIR = Path(__file__).resolve().parent / "debug"  # Default debug folder when this file is run from the command line

GRID_SIZE = 9                     # cells per row / column
BOX_SIZE = 3                      # cells per row / column of a box
WARPED_SIZE_PX = 900              # side length of the straightened grid image
CELL_MARGIN = 0.0                 # fraction trimmed off each cell edge (e.g. 0.1)
JPEG_QUALITY = 95                 # 0-100

# Preprocessing
# Tuned with check_dataset.py. With a 7x7 blur and an 11 px block, thin cell
# lines on low-res (640x480) photos broke into dashes, cells merged and the
# grid was rejected. A 5x5 close kernel instead produced many wrong grids.
BLUR_KERNEL_SIZE = (3, 3)         # must be odd
BLUR_SIGMA = 0                    # 0 = let OpenCV derive it from the kernel size
WHITE = 255                       # value given to "ink" pixels after thresholding
THRESHOLD_BLOCK_SIZE = 15         # neighbourhood (px) each pixel is compared against
THRESHOLD_OFFSET = 2              # how much darker than its neighbourhood counts as ink
CLOSE_KERNEL_SIZE = (3, 3)        # bridges small gaps in broken grid lines
MAX_WORKING_SIDE_PX = 800         # shrink large photos because the threshold settings were tuned on smaller ones
MEDIAN_BLUR_SIZE = 3              # removes speck noise before thresholding
GRID_SEARCH_ATTEMPTS = (          # different grid search settings to try until we find a solvable reading
    (0, MAX_WORKING_SIDE_PX),
    (MEDIAN_BLUR_SIZE, MAX_WORKING_SIDE_PX),
    (0, 600),
    (MEDIAN_BLUR_SIZE, 600),
    (MEDIAN_BLUR_SIZE, 400)
)

# Grid detection
MIN_CELL_HOLES = 20               # a grid encloses 81 cells; allows for some merged ones
MAX_CELL_HOLES = 500              # noise/texture blobs have thousands
MIN_GRID_AREA_FRACTION = 0.02     # reject "grids" covering less than this share of the photo
PARENT = 3                        # index of the parent field in OpenCV's hierarchy rows
NO_PARENT = -1

# Debug drawing
RED = (0, 0, 255)                 # OpenCV colours are BGR
OUTLINE_THICKNESS = 4
FONT_SCALE = 1.2
TEXT_THICKNESS = 3
LABEL_OFFSET = (8, 30)            # px from each corner to its label
SHEET_GAP_PX = 6                  # gap between cells in the cell sheet
SHEET_BOX_GAP_PX = 16             # wider gap between 3x3 boxes in the cell sheet
SHEET_BACKGROUND = (60, 60, 60)   # gap colour in the cell sheet


# Grid finding

def _binarize(gray: np.ndarray, median_blur: int = 0) -> np.ndarray:
    """Binary image where grid lines are white, needed for cv2.findContours"""
    if median_blur:
        gray = cv2.medianBlur(src=gray, ksize=median_blur)

    blur = cv2.GaussianBlur(src=gray, ksize=BLUR_KERNEL_SIZE, sigmaX=BLUR_SIGMA)
    binary = cv2.adaptiveThreshold(
        src=blur,
        maxValue=WHITE,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY_INV,
        blockSize=THRESHOLD_BLOCK_SIZE,
        C=THRESHOLD_OFFSET,
    )
    # Closing (dilate, then erode) reconnects small gaps in the lines so the
    # cells become closed holes again, without thickening the lines overall.
    kernel = cv2.getStructuringElement(shape=cv2.MORPH_RECT, ksize=CLOSE_KERNEL_SIZE)
    return cv2.morphologyEx(src=binary, op=cv2.MORPH_CLOSE, kernel=kernel)


def _find_corners_in_binary(binary: np.ndarray) -> np.ndarray | None:
    """Returns the coordinates of the 4 corners (TL, TR, BR, BL) of the sudoku grid,
    or None if nothing grid-like was found.

    The grid is the largest white shape with MIN_CELL_HOLES to MAX_CELL_HOLES
    holes (its cells). Picking the largest shape alone could grab things like
    the entire piece of paper if it was fully visible, or another picture if
    the sudoku grid isn't the biggest thing on the page. Corners that fail
    _is_plausible_quad also give None.
    """
    # https://docs.opencv.org/5.0/py_tutorials/py_imgproc/py_contours/py_table_of_contents_contours.html
    contours, hierarchy = cv2.findContours(
        image=binary, mode=cv2.RETR_CCOMP, method=cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:  # blank image: no contours at all
        return None
    parents = hierarchy[0][:, PARENT]
    hole_counts = np.bincount(parents[parents != NO_PARENT], minlength=len(contours))
    candidates = [
        contour
        for contour, parent, holes in zip(contours, parents, hole_counts)
        if parent == NO_PARENT and MIN_CELL_HOLES <= holes <= MAX_CELL_HOLES
    ]
    if not candidates:
        return None
    grid = max(candidates, key=cv2.contourArea)
    # The outline's most extreme points along the diagonals are the grid's corners.
    corners = _order_corners(grid.reshape(-1, 2).astype(np.float32))
    return corners if _is_plausible_quad(corners, binary.shape) else None


def _find_corners(gray: np.ndarray, working_side: int = MAX_WORKING_SIDE_PX, median_blur: int = 0) -> tuple[np.ndarray | None, np.ndarray]:
    """Returns a tuple of the grid corners in full-size coords or None, and the binary image used"""
    scale = min(1.0, working_side / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(src=gray, dsize=None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    binary = _binarize(gray, median_blur)
    corners = _find_corners_in_binary(binary)
    return (None if corners is None else corners / scale), binary


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Pick the top-left, top-right, bottom-right, bottom-left points."""
    s = np.sum(pts, axis=1).ravel()         # x + y
    d = np.diff(pts, axis=1).ravel()        # y - x
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def _is_plausible_quad(corners: np.ndarray, image_shape: tuple[int, ...]) -> bool:
    """Reject corners that would give a garbage warp: a tiny area, two corners
    on the same point, or a self-intersecting (non-convex) outline."""
    area = cv2.contourArea(corners)
    if area < MIN_GRID_AREA_FRACTION * image_shape[0] * image_shape[1]:
        return False
    return bool(cv2.isContourConvex(corners))


# Main steps

def find_grid_corners(img: np.ndarray) -> np.ndarray | None:
    """Corners (TL, TR, BR, BL) of the sudoku grid in a BGR photo, or None."""
    gray = cv2.cvtColor(src=img, code=cv2.COLOR_BGR2GRAY)
    return _find_corners(gray)[0]


def warp_to_square(img: np.ndarray, corners: np.ndarray, size: int = WARPED_SIZE_PX) -> np.ndarray:
    """Perspective-warp the quad given by corners (TL, TR, BR, BL) into a size x size square."""
    last = size - 1
    target = np.array([[0, 0], [last, 0], [last, last], [0, last]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src=corners, dst=target)
    return cv2.warpPerspective(src=img, M=matrix, dsize=(size, size), flags=cv2.INTER_CUBIC)


def warp_grid(
    img: np.ndarray,
    size: int = WARPED_SIZE_PX,
    debug_dir: str | Path | None = DEBUG_DIR,
    working_side: int = MAX_WORKING_SIDE_PX,
    median_blur: int = 0,
) -> np.ndarray | None:
    """Locate the sudoku grid and return a top-down, square, size x size crop,
    or None if no grid was found."""
    gray = cv2.cvtColor(src=img, code=cv2.COLOR_BGR2GRAY)
    corners, binary = _find_corners(gray, working_side, median_blur)
    warped = None if corners is None else warp_to_square(img, corners, size)
    if debug_dir:
        _save_debug_images(debug_dir, img, binary, corners, warped)
    return warped


def split_cells(warped: np.ndarray, margin: float = CELL_MARGIN) -> list[list[np.ndarray]]:
    """Cut the straightened grid into 81 cell images.

    margin: fraction of each cell to trim from every side
    (e.g. 0.1) to drop grid-line borders. 0 keeps the full cell.
    """
    h, w = (np.array(warped.shape[:2]) / GRID_SIZE).astype(int).tolist()
    cells = []
    for r in range(GRID_SIZE):
        row = []
        y0, y1 = r * h, (r + 1) * h
        for c in range(GRID_SIZE):
            x0, x1 = c * w, (c + 1) * w
            my, mx = int((y1 - y0) * margin), int((x1 - x0) * margin)
            row.append(warped[y0 + my:y1 - my, x0 + mx:x1 - mx].copy())
        cells.append(row)
    return cells


def extract_cells(
    path: str | Path,
    size: int = WARPED_SIZE_PX,
    margin: float = CELL_MARGIN,
    jpeg_quality: int = JPEG_QUALITY,
    debug_dir: str | Path | None = DEBUG_DIR,
) -> list[list[bytes]]:
    """Photo path -> 9x9 list of JPEG bytes, or [] if no grid was found.

    Requires photos to be given roughly upright (see the top of this file).
    cv2.imread applies a photo's EXIF orientation tag, so phone photos are
    usually loaded upright. A wrong tag loads them sideways, though: 8 iPhone
    photos in v2_train have one.

    Raises FileNotFoundError if the file is missing or isn't a readable image.
    """
    img = _read_image(path)
    warped = warp_grid(img, size=size, debug_dir=debug_dir)
    if warped is None:
        return []

    return _encode_cells(warped, margin, jpeg_quality)


def extract_cell_candidates(
    path: str | Path,
    attempts: tuple[tuple[int, int], ...] = GRID_SEARCH_ATTEMPTS,
    size: int = WARPED_SIZE_PX,
    margin: float = CELL_MARGIN,
    jpeg_quality: int = JPEG_QUALITY,
):
    """Like extract_cells, but yields one 9x9 list of JPEG bytes for each (median blur, working side)
    attempts that finds a grid.

    Raises FileNotFoundError if the file is missing or isn't a readable image.
    """
    img = _read_image(path)
    for median_blur, working_side in attempts:
        warped = warp_grid(img, size=size, debug_dir=None, working_side=working_side, median_blur=median_blur)

        if warped is not None:
            yield _encode_cells(warped, margin, jpeg_quality)


def _read_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(filename=str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    return img


def _encode_cells(warped: np.ndarray, margin: float, jpeg_quality: int) -> list[list[bytes]]:
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    return [
        [cv2.imencode(ext=".jpg", img=cell, params=params)[1].tobytes() for cell in row]
        for row in split_cells(warped, margin=margin)
    ]


# Viewing / debug output

def make_cell_sheet(cells: list[list[np.ndarray]]) -> np.ndarray:
    """Tile the 9x9 cells back into one picture with gaps between them (wider
    between 3x3 boxes), so every cut can be checked at a glance: each tile
    should hold one digit or nothing, with no grid line running through it."""
    cell_h = max(cell.shape[0] for row in cells for cell in row)
    cell_w = max(cell.shape[1] for row in cells for cell in row)

    def tile_offset(i: int, cell_px: int) -> int:
        """Pixel offset of the i-th tile along one axis."""
        inner_gaps = i - i // BOX_SIZE  # normal gaps passed
        box_gaps = i // BOX_SIZE + 1  # box gaps passed, including the outer border
        return i * cell_px + inner_gaps * SHEET_GAP_PX + box_gaps * SHEET_BOX_GAP_PX

    sheet_h = tile_offset(GRID_SIZE, cell_h) - SHEET_GAP_PX
    sheet_w = tile_offset(GRID_SIZE, cell_w) - SHEET_GAP_PX
    sheet = np.full((sheet_h, sheet_w, 3), SHEET_BACKGROUND, dtype=np.uint8)
    for r, row in enumerate(cells):
        for c, cell in enumerate(row):
            if cell.ndim == 2:
                cell = cv2.cvtColor(src=cell, code=cv2.COLOR_GRAY2BGR)
            y, x = tile_offset(r, cell_h), tile_offset(c, cell_w)
            sheet[y:y + cell.shape[0], x:x + cell.shape[1]] = cell
    return sheet


def draw_grid_outline(img: np.ndarray, corners: np.ndarray, color: tuple[int, int, int] = RED) -> np.ndarray:
    """Copy of img with the grid outline and its TL/TR/BR/BL labels drawn on."""
    overlay = img.copy()
    cv2.polylines(img=overlay, pts=[corners.astype(np.int32)], isClosed=True,
                  color=color, thickness=OUTLINE_THICKNESS)
    for (x, y), label in zip(corners.astype(int), ("TL", "TR", "BR", "BL")):
        cv2.putText(img=overlay, text=label, org=(x + LABEL_OFFSET[0], y + LABEL_OFFSET[1]),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=FONT_SCALE,
                    color=color, thickness=TEXT_THICKNESS)
    return overlay


def _save_debug_images(debug_dir: str | Path, img, binary, corners, warped) -> None:
    """Save the threshold mask and, if a grid was found, the detected outline,
    the straightened grid and the cell sheet."""
    debug_dir = Path(debug_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(filename=str(debug_dir / "debug_threshold.jpg"), img=binary)
    if corners is None:
        # Remove the previous photo's results so they can't be mistaken for this one's.
        for name in ("debug_corners.jpg", "debug_warped.jpg", "debug_cells.jpg"):
            (debug_dir / name).unlink(missing_ok=True)
        return
    cv2.imwrite(filename=str(debug_dir / "debug_corners.jpg"), img=draw_grid_outline(img, corners))
    cv2.imwrite(filename=str(debug_dir / "debug_warped.jpg"), img=warped)
    cv2.imwrite(filename=str(debug_dir / "debug_cells.jpg"), img=make_cell_sheet(split_cells(warped)))


def _save_cells(cells: list[list[bytes]], out_dir: str | Path) -> None:
    """Write the 81 JPEG-encoded cells as out_dir/cell_r<row>_c<col>.jpg."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for r, row in enumerate(cells):
        for c, jpg in enumerate(row):
            (out_dir / f"cell_r{r}_c{c}.jpg").write_bytes(jpg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find the sudoku grid in a photo and cut it into 81 cells.")
    parser.add_argument("image", help="path to the photo")
    parser.add_argument("--debug-dir", type=Path, default=CLI_DEBUG_DIR,
                        help="where the debug images go (default: preprocessing/debug)")
    parser.add_argument("--out", type=Path, help="also write the 81 cells to this folder as cell_r<row>_c<col>.jpg")
    args = parser.parse_args()

    try:
        cells = extract_cells(args.image, debug_dir=args.debug_dir)
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    if not cells:
        raise SystemExit(f"No sudoku grid found in {args.image}. "
                         f"See {args.debug_dir / 'debug_threshold.jpg'} for what it saw.")

    print(f"Found the grid. Open {args.debug_dir / 'debug_cells.jpg'} to check the cut.")
    if args.out:
        _save_cells(cells, args.out)
        print(f"Wrote {GRID_SIZE * GRID_SIZE} cells to {args.out}")

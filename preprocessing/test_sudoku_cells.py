"""
Tests for sudoku_cells.py

Small checks of the error handling (blank image, noise, missing file) and of a
clean synthetic grid. These run under pytest too, if it is installed.

Run from the preprocessing folder:
    python test_sudoku_cells.py

To see how well it works on real photos, run check_dataset.py instead.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np

from sudoku_cells import GRID_SIZE, extract_cells, find_grid_corners


def _draw_synthetic_grid(size: int = 600, border: int = 60) -> np.ndarray:
    """A clean, synthetic 9x9 grid drawn on white paper."""
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    step = (size - 2 * border) / GRID_SIZE
    for i in range(GRID_SIZE + 1):
        p = int(border + i * step)
        thickness = 4 if i % 3 == 0 else 2
        cv2.line(img, (border, p), (size - border, p), (0, 0, 0), thickness)
        cv2.line(img, (p, border), (p, size - border), (0, 0, 0), thickness)
    return img


def _extract_cells_from_array(img: np.ndarray) -> list[list[bytes]]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "img.png"
        cv2.imwrite(str(path), img)
        return extract_cells(path, debug_dir=None)


def test_blank_image_returns_empty():
    assert _extract_cells_from_array(np.full((400, 400, 3), 255, dtype=np.uint8)) == []


def test_black_image_returns_empty():
    assert _extract_cells_from_array(np.zeros((400, 400, 3), dtype=np.uint8)) == []


def test_noise_returns_empty():
    rng = np.random.default_rng(0)
    assert _extract_cells_from_array(rng.integers(0, 256, (400, 400, 3), dtype=np.uint8)) == []


def test_missing_file_raises():
    try:
        extract_cells("does/not/exist.jpg", debug_dir=None)
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")


def test_synthetic_grid_gives_81_cells():
    cells = _extract_cells_from_array(_draw_synthetic_grid())
    assert len(cells) == GRID_SIZE and all(len(row) == GRID_SIZE for row in cells)


def test_synthetic_grid_corners_are_accurate():
    corners = find_grid_corners(_draw_synthetic_grid(size=600, border=60))
    expected = np.array([[60, 60], [540, 60], [540, 540], [60, 540]], dtype=np.float32)
    assert corners is not None
    assert np.abs(corners - expected).max() < 6, corners


def run_unit_tests() -> bool:
    tests = [obj for name, obj in globals().items() if name.startswith("test_") and callable(obj)]
    ok = True
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except Exception as e:  # report every failing check, not just the first
            ok = False
            print(f"  FAIL  {test.__name__}: {type(e).__name__}: {e}")
    return ok


if __name__ == "__main__":
    print("Unit tests:")
    if not run_unit_tests():
        raise SystemExit(1)

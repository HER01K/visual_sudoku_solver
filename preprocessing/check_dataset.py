"""
check_dataset.py - Run sudoku_cells.py over the image datasets, report which
photos parse and which don't, and write preview images so you can check each
cut by eye.

Run from the preprocessing folder:
    python check_dataset.py                     # original dataset
    python check_dataset.py --levels 1 2 3      # also the deteriorated levels
    python check_dataset.py --previews failures # only save previews of failures

Statuses:
    parsed      grid found (for v2_* photos, its corners also match outlines_sorted.csv)
    wrong_grid  v2_* photo where something was found, but its corners are far
                from the ones in outlines_sorted.csv
    no_grid     extract_cells would return []
    unreadable  the file couldn't be opened as an image

Output (in --out, default preprocessing/dataset_check_output):
    results.csv                          one row per image
    <dataset>/<status>/<image>.jpg       preview: photo with the detected outline
                                         (red) and the true outline (green), next to
                                         the cut-up cells, or the threshold mask
                                         when no grid was found
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from sudoku_cells import (
    _binarize,
    draw_grid_outline,
    find_grid_corners,
    make_cell_sheet,
    split_cells,
    warp_to_square,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ORIGINAL_DIR = DATA_DIR / "sudoku-image-dataset"
DETERIORATED_DIR = DATA_DIR / "sudoku-deteriorated"
GROUND_TRUTH_CSV = ORIGINAL_DIR / "outlines_sorted.csv"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "dataset_check_output"

# A detected corner further than this fraction of the grid's side from the
# true corner counts as a wrong grid. One cell is 1/9 = 0.11 of the side.
MAX_CORNER_ERROR = 0.05

PREVIEW_HEIGHT_PX = 450
GREEN = (0, 200, 0)


def load_true_outlines() -> dict[str, np.ndarray]:
    """Image file name -> true corners (TL, TR, BR, BL), from outlines_sorted.csv."""
    if not GROUND_TRUTH_CSV.exists():
        return {}
    truth = {}
    with open(GROUND_TRUTH_CSV, newline="") as f:
        for row in csv.DictReader(f):
            pts = [float(row[f"p{i}_{axis}"]) for i in range(1, 5) for axis in "xy"]
            truth[Path(row["filepath"]).name] = np.array(pts, dtype=np.float32).reshape(4, 2)
    return truth


def corner_error(found: np.ndarray, true: np.ndarray) -> float:
    """Largest corner distance, as a fraction of the true grid's average side length."""
    side = np.mean([np.linalg.norm(true[i] - true[(i + 1) % 4]) for i in range(4)])
    return float(np.linalg.norm(found - true, axis=1).max() / side)


def _resize_to_height(img: np.ndarray, height: int = PREVIEW_HEIGHT_PX) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    scale = height / img.shape[0]
    return cv2.resize(img, (max(1, round(img.shape[1] * scale)), height), interpolation=cv2.INTER_AREA)


def make_preview(img: np.ndarray, corners: np.ndarray | None, true: np.ndarray | None) -> np.ndarray:
    """Photo with outlines on the left and the cut-up cells (or the threshold
    mask, if no grid was found) on the right."""
    annotated = img
    if true is not None:
        annotated = draw_grid_outline(annotated, true, color=GREEN)
    if corners is not None:
        annotated = draw_grid_outline(annotated, corners)
        right = make_cell_sheet(split_cells(warp_to_square(img, corners)))
    else:
        right = _binarize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    return np.hstack([_resize_to_height(annotated), _resize_to_height(right)])


def check_image(path: Path, true: np.ndarray | None) -> tuple[str, float | None, np.ndarray | None, np.ndarray | None]:
    """-> (status, corner error or None, image, detected corners)"""
    img = cv2.imread(str(path))
    if img is None:
        return "unreadable", None, None, None
    corners = find_grid_corners(img)
    if corners is None:
        return "no_grid", None, img, None
    if true is None:
        return "parsed", None, img, corners
    err = corner_error(corners, true)
    return ("parsed" if err <= MAX_CORNER_ERROR else "wrong_grid"), err, img, corners


def list_datasets(levels: list[int]) -> list[tuple[str, Path]]:
    """(name, folder) for the original dataset and each requested deteriorated level."""
    datasets = [("original", ORIGINAL_DIR)]
    datasets += [(f"level_{n}", DETERIORATED_DIR / f"level_{n}") for n in levels]
    return [(name, folder) for name, folder in datasets if folder.exists()]


def check_datasets(levels: list[int], out_dir: Path, previews: str, limit: int | None) -> None:
    truth = load_true_outlines()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, folder in list_datasets(levels):
        paths = sorted(folder.rglob("*.jpg"))[:limit]
        print(f"\n{name}: {len(paths)} images in {folder}")
        counts = Counter()
        for i, path in enumerate(paths, 1):
            subset = path.parent.relative_to(folder).as_posix()
            # The outlines only fit the v2_* photos: some "mixed" files are different
            # photos under the same names, and the deteriorated images are warped.
            use_truth = name == "original" and subset.startswith("v2")
            true = truth.get(path.name) if use_truth else None
            status, err, img, corners = check_image(path, true)
            counts[status] += 1
            rows.append({
                "dataset": name,
                "subset": subset,
                "file": path.name,
                "status": status,
                "corner_error": "" if err is None else f"{err:.4f}",
                "path": str(path),
            })
            want_preview = previews == "all" or (previews == "failures" and status != "parsed")
            if want_preview and img is not None:
                preview_dir = out_dir / name / status
                preview_dir.mkdir(parents=True, exist_ok=True)
                preview_name = f"{subset.replace('/', '_').replace(' ', '')}_{path.name}"
                cv2.imwrite(str(preview_dir / preview_name),
                            make_preview(img, corners, true), [cv2.IMWRITE_JPEG_QUALITY, 80])
            if i % 100 == 0:
                print(f"  {i}/{len(paths)}")
        _print_status_counts(counts, len(paths))

    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "subset", "file", "status", "corner_error", "path"])
        writer.writeheader()
        writer.writerows(rows)
    failures = [r for r in rows if r["status"] != "parsed"]
    print(f"\nWrote {out_dir / 'results.csv'} and previews under {out_dir}/")
    if failures:
        print(f"{len(failures)} image(s) not parsed:")
        for r in failures[:50]:
            extra = f" (corner error {r['corner_error']})" if r["corner_error"] else ""
            print(f"  {r['status']:<11} {r['dataset']}/{r['subset']}/{r['file']}{extra}")
        if len(failures) > 50:
            print(f"  ... and {len(failures) - 50} more, see results.csv")


def _print_status_counts(counts: Counter, total: int) -> None:
    for status in ("parsed", "wrong_grid", "no_grid", "unreadable"):
        if counts[status]:
            print(f"  {status:<11} {counts[status]:>5}  ({100 * counts[status] / max(total, 1):.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", type=int, nargs="*", default=[],
                        help="deteriorated levels to include, e.g. --levels 1 2 3")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="where results and previews go")
    parser.add_argument("--previews", choices=["all", "failures", "none"], default="all",
                        help="which images get a preview saved (default: all)")
    parser.add_argument("--limit", type=int, default=None, help="only check the first N images per dataset")
    args = parser.parse_args()
    check_datasets(args.levels, args.out, args.previews, args.limit)

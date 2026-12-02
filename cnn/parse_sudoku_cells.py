import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "preprocessing"))

from sudoku_cells import extract_cells
from cnn_input import cell_to_cnn_input, write_idx

DATA = ROOT / "data"
BLANK = bytes(28 * 28)
BLANKS_PER_EXAMPLE = 1 / 9
# about 1 in 10 examples is an empty cell, we don't want to just include all blanks because
# that would be way too many blank cells (most of an unsolved sudoku grid is empty)


def read_labels(dat_path):
    body = dat_path.read_text().splitlines()[2:]
    labels = [int(d) for d in " ".join(body).split()]
    if len(labels) != 81:
        raise ValueError(f"Expected 81 labels in {dat_path}, got {len(labels)}")

    return labels


def cells_from_photo(img_path):
    labels = read_labels(img_path.with_suffix(".dat"))
    cells = extract_cells(img_path)
    if not cells:
        return []

    inputs = [cell_to_cnn_input(jpg) for row in cells for jpg in row]
    correct = sum((x != BLANK) == (y != 0) for x, y in zip(inputs, labels)) / 81
    if correct <= 0.9:
        return []

    return [(x, y) for x, y in zip(inputs, labels) if x != BLANK]


def build(name, dirs, add_blanks):
    photos = sorted(p for d in dirs for p in d.rglob("*.jpg"))
    examples = []

    for path in photos:
        examples += cells_from_photo(path)

    if add_blanks:
        # no need to add noise to the blanks because cell_to_cnn_input cleans
        # up the blanks before giving them to the CNN
        examples += [(BLANK, 0)] * int(len(examples) * BLANKS_PER_EXAMPLE)

    x = np.frombuffer(b"".join(img for img, _ in examples), dtype=np.uint8).reshape(-1, 28, 28)
    y = np.array([label for _, label in examples], dtype=np.uint8)
    write_idx(str(Path(__file__).resolve().parent / "data" / name), x, y)

    print(f"{name}: {len(photos)} photos -> {len(y)} cells")


if __name__ == "__main__":
    build("cells-train", [
        DATA / "our-sudoku-images" / "train",
        DATA / "our-sudoku-images-deteriorated" / "level_1" / "train",
        DATA / "our-sudoku-images-deteriorated" / "level_2" / "train",
        DATA / "our-sudoku-images-deteriorated" / "level_3" / "train",
        DATA / "sudoku-image-dataset" / "v2_train",
        DATA / "sudoku-deteriorated" / "level_1" / "v2_train",
        DATA / "sudoku-deteriorated" / "level_2" / "v2_train",
        DATA / "sudoku-deteriorated" / "level_3" / "v2_train",
    ], True)
    build("cells-test", [
        DATA / "our-sudoku-images" / "test",
        DATA / "our-sudoku-images-deteriorated" / "level_1" / "test",
        DATA / "our-sudoku-images-deteriorated" / "level_2" / "test",
        DATA / "our-sudoku-images-deteriorated" / "level_3" / "test",
        DATA / "sudoku-image-dataset" / "v2_test",
        DATA / "sudoku-deteriorated" / "level_1" / "v2_test",
        DATA / "sudoku-deteriorated" / "level_2" / "v2_test",
        DATA / "sudoku-deteriorated" / "level_3" / "v2_test",
    ], False)

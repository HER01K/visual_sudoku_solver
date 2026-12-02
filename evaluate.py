import sys
from collections import Counter

import cnn
from main import MODEL_PATH, ROOT, extract_cells, cell_to_cnn_input, solve_sudoku

TEST_DIRS = [
    "our-sudoku-images/test",
    "our-sudoku-images-deteriorated/level_1/test",
    "our-sudoku-images-deteriorated/level_2/test",
    "sudoku-image-dataset/v2_test",
    "sudoku-deteriorated/level_1/v2_test",
    "sudoku-deteriorated/level_2/v2_test",
]


def read_labels(dat_path):
    return [int(d) for d in " ".join(dat_path.read_text().splitlines()[2:]).split()]


def evaluate(model, photos, stats):
    for labels, inputs in photos:
        if inputs is None:
            stats["no grid"] += 1
            continue

        probs = [list(p) for p in model.predict(inputs)]
        stats["cells right"] += sum(p.index(max(p)) == label for p, label in zip(probs, labels))
        stats["cells"] += 81

        result = solve_sudoku(probs)
        if result is None:
            stats["no solution"] += 1
        elif all(label in (0, digit) for (digit, _), label in zip(result, labels)):
            stats["solved"] += 1
        else:
            stats["wrong"] += 1


def show(stats):
    photos = stats["solved"] + stats["wrong"] + stats["no solution"] + stats["no grid"]
    print(
        f"  correct {stats['solved']:3d}/{photos:<3d} = {stats['solved'] / max(photos, 1):6.1%}   wrong {stats['wrong']:3d}   "
        f"no solution {stats['no solution']:3d}   no grid {stats['no grid']:3d}   "
        f"cells right {stats['cells right'] / max(stats['cells'], 1):.1%}"
    )


if __name__ == "__main__":
    model = cnn.load(str(MODEL_PATH))
    total = Counter()

    for folder in TEST_DIRS:
        photos = []
        for path in sorted((ROOT / "data" / folder).rglob("*.jpg")):
            cells = extract_cells(path)
            inputs = [cell_to_cnn_input(jpg) for row in cells for jpg in row] if cells else None
            photos.append((read_labels(path.with_suffix(".dat")), inputs))

        print(f"\n{folder} ({len(photos)} photos)")
        stats = Counter()
        evaluate(model, photos, stats)
        show(stats)
        total += stats

    print("\nAll folders")
    show(total)
# Visual Sudoku Solver

Take a photo of a printed sudoku and get back the solved grid.

```
photo -> find the grid -> cut 81 cells -> read each digit (CNN) -> solve (CSP) -> solution
```

1. **Preprocessing** (`preprocessing/sudoku_cells.py`) finds the sudoku grid in the photo, straightens it with a perspective warp and cuts it into 81 cells.
2. **Digit recognition** (`cnn/`) turns each cell into a 28×28 image and reads it with a convolutional neural network written from scratch in Rust. For every cell it returns 10 probabilities: empty, or the digits 1–9.
3. **Solving** (`csp/csp_solver.py`) treats the sudoku as a constraint satisfaction problem. If the most likely reading of the digits can't be solved, error correction uses the CNN's confidence to try its next most likely readings of the cells it was least sure about.

## Results

Share of test photos solved completely and correctly (`python evaluate.py`):

| Damage level | Our photos | Public dataset |
|---|---|---|
| None | 100% (15/15) | 100% (40/40) |
| Light (level 1) | 100% (30/30) | 100% (80/80) |
| Medium (level 2) | 100% (30/30) | 98.8% (79/80) |
| Heavy (level 3) | 93.3% (28/30) | 22.5% (18/80) |

## Setup

Needs Python 3.10 or newer. From the repo root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The CNN is a Rust library with Python bindings. `requirements.txt` installs it from the prebuilt wheels in `cnn/python-wheels` (Linux x86_64, Windows x64 and macOS arm64), so you don't need Rust just to run the solver. On any other platform, see [Building the CNN from source](#building-the-cnn-from-source-optional).

## Usage

Solve a photo:

```bash
python main.py data/our-sudoku-images/test/C21_1.jpg
```

The photo should show dark digits on light paper, held roughly upright.

Measure the solve rate on every test set:

```bash
python evaluate.py
```

## How it works

### Finding the grid and cutting cells
`preprocessing/sudoku_cells.py` thresholds the photo so the grid lines turn white, then picks the largest shape with >= 20 holes (a grid's cells). Its four corners are warped into a 900×900 square, which is split into 81 cells.

### Reading the digits
The CNN (`cnn/src/`) is written from scratch in Rust with no ML libraries.

```
Conv 3×3 (1->8 filters) -> ReLU -> MaxPool 2x2 -> Conv 3×3 (8->16 filter) -> ReLU -> MaxPool 2x2 -> Dense (400→64) -> ReLU -> Dense (64->10) -> Sigmoid
```

Python uses it through [PyO3](https://pyo3.rs) bindings:

```python
import cnn
model = cnn.load("cnn/model.bin")
probabilities = model.predict(images)   # images: list of 784-byte 28×28 images
```

See `cnn/example.py` for a complete example.

### Solving and error correction
`csp/csp_solver.py` solves the grid with constraint propagation and backtracking search. A reading counts only if it has exactly one solution.

If the CNN's most likely reading has no solution, or more than one, `correct_and_solve` searches for alternative readings, cheapest first. This fixes most photos with one or two misread digits. See `csp/usage.txt` for the solver's input and output format.

## Project layout

```
main.py                              solve one photo
evaluate.py                          solve rates on every test set
requirements.txt
preprocessing/
    sudoku_cells.py                  find the grid and cut it into cells
    test_sudoku_cells.py             tests
    check_dataset.py                 check grid detection over the datasets, with preview images
cnn/
    src/                             the CNN in Rust (training in main.rs, Python bindings in python.rs)
    model.bin                        trained model used by the pipeline
    cnn_input.py                     cell image → 28×28 CNN input
    parse_sudoku_cells.py            build the training and test sets from the sudoku photos
    parse_chars74k_dataset.py        build a training set from Chars74K printed digits (older approach)
    python-wheels/                   prebuilt wheels of the Python package
    example.py                       how to call the CNN from Python
csp/
    csp_solver.py                    CSP solver with error correction
    test_csp_solver.py               tests
data/
    our-sudoku-images/               75 photos of sudoku puzzles
    sudoku-image-dataset/            sudoku_dataset
    our-sudoku-images-deteriorated/  damaged copies of our photos, levels 1–3
    sudoku-deteriorated/             damaged copies of the public photos, levels 1–3
    bad_data_generator.py            makes the damaged copies
```

## Data

- **Our photos** (`data/our-sudoku-images`): 25 generated puzzles, printed and photographed three times each (easy, angled, bad lighting).
- **Public dataset** (`data/sudoku-image-dataset`): the `v2_train` and `v2_test` photos from [wichtounet/sudoku_dataset](https://github.com/wichtounet/sudoku_dataset). Most are 640×480. 
- **Chars74K** (`cnn/data/Chars74K`): digits printed in many computer fonts, from the [Chars74K digital English font](https://www.kaggle.com/datasets/supreethrao/chars74kdigitalenglishfont) dataset. The earlier version of the CNN trained on these (`cnn/parse_chars74k_dataset.py`). Training still reports accuracy on them as an extra check.
- **Damaged copies**: `data/bad_data_generator.py` makes two copies of every photo at each of three levels, adding perspective tilt, uneven lighting, blur, noise and specks.

## Training the CNN (optional)

Needs [Rust](https://rustup.rs). From `cnn/`:

```bash
python parse_sudoku_cells.py     # cut cells from the training and test photos into cnn/data/cells-*
cargo run --release              # train for 10 epochs, writes cnn/model.bin
```

The pipeline loads `cnn/model.bin` when it runs, so a new model takes effect straight away. You only need to rebuild the Python package if you change the Rust code itself (see below).

## Building the CNN from source (optional)

The prebuilt wheels in `cnn/python-wheels` are all you need to run the solver. These instructions are for if you want the build the CNN yourself.

1. Install [Rust](https://rustup.rs), version 1.85 or newer (the crate uses the 2024 edition). Check with `rustc --version`.
2. With your virtual environment active, from the repo root:

   ```bash
   pip install ./cnn
   ```

   pip fetches [maturin](https://www.maturin.rs), compiles the crate in release mode with its Python bindings, and installs it in place of the prebuilt wheel. The first build also downloads the Rust dependencies, so it takes longer than later ones.
3. Check that it works:

   ```bash
   python cnn/example.py
   ```

   It loads `cnn/model.bin` and prints its predictions for five test digits.

### While working on the Rust code

`maturin develop` rebuilds and reinstalls the package in one step. It needs your virtual environment activated, because it finds it through `VIRTUAL_ENV`:

```bash
pip install maturin
cd cnn
maturin develop --release
```

Run `maturin develop --release` again after each change. Always build with `--release`: a debug build works, but the network runs much more slowly.

### Building wheels to share

`maturin build --release` (from `cnn/`) builds a wheel for your platform into `cnn/target/wheels/`.

To update `cnn/python-wheels`, run the `build-wheels.yml` workflow from the GitHub Actions tab and copy in its `python-wheels` artifact (manylinux x86_64, Windows x64, macOS arm64).

## Tests

From the repo root:

```bash
python csp/test_csp_solver.py
python preprocessing/test_sudoku_cells.py
cargo test --manifest-path cnn/Cargo.toml
```

The Python tests also run under pytest: `pytest csp preprocessing`.

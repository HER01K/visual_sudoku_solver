import shutil
from pathlib import Path
import cv2
import numpy as np


LEVEL_CONFIGS: dict[int, dict[str, float | tuple[float, float] | list[int]]] = {
    1: {
        "max_shift_ratio": 0.04,
        "blur_prob": 0.35,
        "blur_kernels": [3],
        "sigma_range": (2.0, 5.0),
        "gain_low_range": (0.80, 0.90),
        "gain_high_range": (0.95, 1.05),
        "speck_prob_range": (0.0002, 0.001),
    },
    2: {
        "max_shift_ratio": 0.10,
        "blur_prob": 0.70,
        "blur_kernels": [3],
        "sigma_range": (5.0, 10.0),
        "gain_low_range": (0.60, 0.75),
        "gain_high_range": (0.75, 1.05),
        "speck_prob_range": (0.001, 0.004),
    },
    3: {
        "max_shift_ratio": 0.18,
        "blur_prob": 0.90,
        "blur_kernels": [5, 7],
        "sigma_range": (18.0, 34.0),
        "gain_low_range": (0.18, 0.38),
        "gain_high_range": (0.60, 1.10),
        "speck_prob_range": (0.008, 0.022),
    },
}


def apply_perspective_jitter(
    img: np.ndarray,
    rng: np.random.Generator,
    max_shift_ratio: float,
) -> np.ndarray:
    h, w = img.shape[:2]
    dx = max_shift_ratio * w
    dy = max_shift_ratio * h

    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    jitter = rng.uniform(-1.0, 1.0, size=(4, 2))
    dst = np.float32([
        [max(0.0, jitter[0, 0] * dx), max(0.0, jitter[0, 1] * dy)],
        [min(w - 1.0, (w - 1) + jitter[1, 0] * dx), max(0.0, jitter[1, 1] * dy)],
        [min(w - 1.0, (w - 1) + jitter[2, 0] * dx), min(h - 1.0, (h - 1) + jitter[2, 1] * dy)],
        [max(0.0, jitter[3, 0] * dx), min(h - 1.0, (h - 1) + jitter[3, 1] * dy)],
    ])

    matrix = cv2.getPerspectiveTransform(src, dst)
    border_val = int(rng.integers(30, 120))
    border = (border_val, border_val, border_val) if img.ndim == 3 else border_val

    return cv2.warpPerspective(
        img, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def apply_poor_lighting(
    img: np.ndarray,
    rng: np.random.Generator,
    gain_low_range: tuple[float, float],
    gain_high_range: tuple[float, float],
) -> np.ndarray:
    h, w = img.shape[:2]
    y_lin = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x_lin = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    angle = rng.uniform(0.0, 2.0 * np.pi)
    ramp = np.cos(angle) * (x_lin - 0.5) + np.sin(angle) * (y_lin - 0.5)
    ramp = (ramp - ramp.min()) / (ramp.max() - ramp.min() + 1e-8)

    low_gain = rng.uniform(*gain_low_range)
    high_gain = rng.uniform(*gain_high_range)
    gain_map = low_gain + (high_gain - low_gain) * ramp

    if img.ndim == 3:
        gain_map = gain_map[:, :, None]

    out = img.astype(np.float32) * gain_map
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_noise_and_blur(
    img: np.ndarray,
    rng: np.random.Generator,
    blur_prob: float,
    blur_kernels: list[int],
    sigma_range: tuple[float, float],
    speck_prob_range: tuple[float, float],
) -> np.ndarray:
    out = img.copy()
    if rng.random() < blur_prob:
        ksize = int(rng.choice(blur_kernels))
        out = cv2.GaussianBlur(out, (ksize, ksize), sigmaX=rng.uniform(0.6, 2.0))

    sigma = rng.uniform(*sigma_range)
    noise = rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    speck_prob = rng.uniform(*speck_prob_range)
    mask = rng.random(out.shape[:2])
    if out.ndim == 3:
        out[mask < speck_prob / 2.0] = [0, 0, 0]
        out[(mask >= speck_prob / 2.0) & (mask < speck_prob)] = [255, 255, 255]
    else:
        out[mask < speck_prob / 2.0] = 0
        out[(mask >= speck_prob / 2.0) & (mask < speck_prob)] = 255

    return out


def apply_level_deterioration(
    img: np.ndarray,
    rng: np.random.Generator,
    level: int,
) -> np.ndarray:
    cfg = LEVEL_CONFIGS[level]
    warped = apply_perspective_jitter(
        img, rng, max_shift_ratio=float(cfg["max_shift_ratio"])
    )
    lit = apply_poor_lighting(
        warped,
        rng,
        gain_low_range=cfg["gain_low_range"],  # type: ignore[arg-type]
        gain_high_range=cfg["gain_high_range"],  # type: ignore[arg-type]
    )
    return apply_noise_and_blur(
        lit,
        rng,
        blur_prob=float(cfg["blur_prob"]),
        blur_kernels=cfg["blur_kernels"],  # type: ignore[arg-type]
        sigma_range=cfg["sigma_range"],  # type: ignore[arg-type]
        speck_prob_range=cfg["speck_prob_range"],  # type: ignore[arg-type]
    )


def generate_deteriorated_dataset(
    input_dir: Path,
    output_dir: Path,
    levels: tuple[int, ...] = (1, 2, 3),
    variants_per_level: int = 2,
    seed: int = 42,
) -> dict[int, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    dat_files = sorted(input_dir.rglob("*.dat"))
    counts: dict[int, int] = {lvl: 0 for lvl in levels}

    for dat_path in dat_files:
        rel_parent = dat_path.parent.relative_to(input_dir)

        img_path = None
        ext_used = None
        for ext in (".png", ".jpg", ".jpeg", ".bmp", ".PNG", ".JPG", ".JPEG", ".BMP"):
            candidate = dat_path.with_suffix(ext)
            if candidate.exists():
                img_path = candidate
                ext_used = ext.lower()
                break

        if img_path is None:
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue

        stem = dat_path.stem
        for level in levels:
            level_dir = output_dir / f"level_{level}" / rel_parent
            level_dir.mkdir(parents=True, exist_ok=True)

            for v_idx in range(variants_per_level):
                degraded = apply_level_deterioration(img, rng, level=level)

                out_stem = f"{stem}_lvl{level}_v{v_idx}"
                out_img_path = level_dir / f"{out_stem}{ext_used}"
                out_dat_path = level_dir / f"{out_stem}.dat"

                if cv2.imwrite(str(out_img_path), degraded):
                    shutil.copy2(dat_path, out_dat_path)
                    counts[level] += 1

    return counts


if __name__ == "__main__":
    data_root = Path(__file__).resolve().parent
    datasets = [
        ("sudoku-image-dataset", "sudoku-deteriorated"),
        ("our-sudoku-images", "our-sudoku-images-deteriorated"),
    ]
    src_dir = data_root / "sudoku-image-dataset"
    dst_dir = data_root / "sudoku-deteriorated"

    for src, dst in datasets:
        results = generate_deteriorated_dataset(
            input_dir=data_root / src,
            output_dir=data_root / dst,
            levels=(1, 2, 3),
            variants_per_level=2,
            seed=42,
        )

        for lvl, cnt in results.items():
            print(f"Level {lvl}: generated {cnt} image + .dat pairs in {dst_dir / f'level_{lvl}'}")

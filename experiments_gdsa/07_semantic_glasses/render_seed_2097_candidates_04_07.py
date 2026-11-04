"""Render seed 2097 candidates 04 and 07 at symmetric lambdas through 12."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE_EXPERIMENT = ROOT / "experiments_gdsa" / "03_unknown_semantic_discovery"
SOURCE_DIR = ROOT / "experiments_gdsa" / "05_verify_hat_semantic" / "outputs"
OUTPUT_DIR = (
    HERE / "outputs_hilbert_neighbors_367"
    / "seed_02097_candidates_04_07_lambda_12"
)
SEED = 2097
CANDIDATES = (4, 7)
LAMBDAS = [-12, -8, -4, 0, 4, 8, 12]


def load_base_module():
    path = BASE_EXPERIMENT / "run.py"
    spec = importlib.util.spec_from_file_location(
        "gdsa_exp03_seed2097_candidates_04_07", path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load base experiment module: {}".format(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    base = load_base_module()
    from utils import get_gan_type, load_generator

    source_config = json.loads(
        (SOURCE_DIR / "experiment_config.json").read_text(encoding="utf-8"))
    with np.load(
            SOURCE_DIR / "hat_candidate_directions.npz",
            allow_pickle=False) as archive:
        all_q = np.asarray(archive["candidate_q"], dtype=np.float64)
        alpha = float(np.asarray(archive["alpha"]).reshape(()))

    generator = load_generator(source_config["model"]).eval()
    if get_gan_type(generator) not in ("stylegan", "stylegan2", "psp_stylegan2"):
        raise ValueError("Expected a StyleGAN-family generator")
    transform = base.build_legendre_transform(int(generator.w_space_dim))
    point = base.sample_w(
        generator,
        [SEED],
        float(source_config["trunc_psi"]),
        int(source_config["trunc_layers"]),
    )[0]
    h0 = base.chart_forward(point, transform, alpha)

    image_dir = OUTPUT_DIR / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for candidate in CANDIDATES:
        q = all_q[:, candidate].copy()
        tangent = base.inverse_chart_tangent(point, q, transform, alpha)
        q /= max(np.linalg.norm(tangent), 1e-12)
        images = []
        for value in LAMBDAS:
            edited = base.chart_inverse(
                h0 + float(value) * q, transform, alpha)
            image = base.decode_uint8(generator, edited, resolution=256)
            images.append(image)
            filename = (
                "seed_02097_candidate_{:02d}_lambda_{:+g}.png".format(
                    candidate, value)
                .replace("+", "p")
                .replace("-", "m")
            )
            base.Image.fromarray(image).save(image_dir / filename)
        rows.append(("candidate_{:02d}".format(candidate), images))

    grid = OUTPUT_DIR / "seed_02097_candidates_04_07_lambda_m12_p12.png"
    base.make_grid(
        rows,
        LAMBDAS,
        grid,
        "Seed 2097 / candidates 04 and 07 / symmetric lambda 12",
    )
    (OUTPUT_DIR / "experiment_config.json").write_text(json.dumps({
        "experiment": "07_semantic_glasses_seed_2097_candidates_04_07",
        "purpose": "visual rendering only",
        "seed": SEED,
        "candidates": list(CANDIDATES),
        "lambdas": LAMBDAS,
        "alpha": alpha,
        "individual_image_count": len(CANDIDATES) * len(LAMBDAS),
        "grid_count": 1,
    }, indent=2) + "\n", encoding="utf-8")
    print("Saved focused grid to {}".format(grid), flush=True)


if __name__ == "__main__":
    main()

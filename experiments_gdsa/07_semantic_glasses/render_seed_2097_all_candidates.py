"""Render every saved Experiment 05 candidate on seed 2097 through lambda +12."""

from __future__ import annotations

import csv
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
OUTPUT_DIR = HERE / "outputs_hilbert_neighbors_367" / "seed_02097_all_candidates_lambda_p12"
SEED = 2097
LAMBDAS = [-8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12]


def load_base_module():
    path = BASE_EXPERIMENT / "run.py"
    spec = importlib.util.spec_from_file_location(
        "gdsa_exp03_seed2097_all_candidates", path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load base experiment module: {}".format(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def image_filename(candidate, value):
    return (
        "seed_02097_candidate_{:02d}_lambda_{:+g}.png".format(candidate, value)
        .replace("+", "p")
        .replace("-", "m")
    )


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    base = load_base_module()
    from utils import get_gan_type, load_generator

    direction_file = SOURCE_DIR / "hat_candidate_directions.npz"
    config_file = SOURCE_DIR / "experiment_config.json"
    source_config = json.loads(config_file.read_text(encoding="utf-8"))
    with np.load(direction_file, allow_pickle=False) as archive:
        candidate_q = np.asarray(archive["candidate_q"], dtype=np.float64)
        alpha = float(np.asarray(archive["alpha"]).reshape(()))
    if candidate_q.shape[1] != 8:
        raise ValueError(
            "Expected exactly eight saved candidates (00-07), got {}".format(
                candidate_q.shape[1]))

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
    manifest = []
    grid_rows = []
    for candidate in range(candidate_q.shape[1]):
        q = candidate_q[:, candidate].copy()
        tangent = base.inverse_chart_tangent(point, q, transform, alpha)
        q /= max(np.linalg.norm(tangent), 1e-12)
        images = []
        for value in LAMBDAS:
            edited = base.chart_inverse(
                h0 + float(value) * q, transform, alpha)
            image = base.decode_uint8(generator, edited, resolution=256)
            images.append(image)
            filename = image_filename(candidate, value)
            base.Image.fromarray(image).save(image_dir / filename)
            manifest.append({
                "seed": SEED,
                "candidate": candidate,
                "lambda": value,
                "image": str(Path("images") / filename),
            })
        grid_rows.append(("candidate_{:02d}".format(candidate), images))

    grid_file = OUTPUT_DIR / "seed_02097_candidates_00_07_lambda_to_p12.png"
    base.make_grid(
        grid_rows,
        LAMBDAS,
        grid_file,
        "Seed 2097 / all saved candidates 00-07 / lambda through +12",
    )
    with (OUTPUT_DIR / "image_manifest.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    config = {
        "experiment": "07_semantic_glasses_seed_2097_all_candidates",
        "purpose": "visual rendering only",
        "source_direction_file": str(direction_file),
        "seed": SEED,
        "candidate_indices": list(range(candidate_q.shape[1])),
        "candidate_08_available": False,
        "alpha": alpha,
        "lambdas": LAMBDAS,
        "individual_image_count": len(manifest),
        "grid_count": 1,
    }
    (OUTPUT_DIR / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Saved seed 2097 all-candidate grid to {}".format(grid_file), flush=True)


if __name__ == "__main__":
    main()

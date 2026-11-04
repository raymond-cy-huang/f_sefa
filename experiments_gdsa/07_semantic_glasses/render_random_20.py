"""Render 20 additional random seeds without semantic evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE_EXPERIMENT = ROOT / "experiments_gdsa" / "03_unknown_semantic_discovery"
DEFAULT_SOURCE_DIR = HERE / "outputs"
DEFAULT_OUTPUT_DIR = HERE / "outputs_random_20"
RANDOM_SELECTION_SEED = 20261102
DEFAULT_SEEDS = [
    9411, 1216, 6309, 2741, 2122, 6923, 862, 3455, 6769, 8582,
    7779, 3288, 9934, 3180, 9292, 6805, 9387, 7379, 9836, 5437,
]
DEFAULT_LAMBDAS = [-8, -6, -4, -2, 0, 2, 4, 6, 8]
METHODS = ("sefa_glasses", "candidate_04", "candidate_06", "candidate_07")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument(
        "--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    parser.add_argument("--trunc-psi", type=float, default=0.7)
    parser.add_argument("--trunc-layers", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()
    if len(args.seeds) != 20 or len(set(args.seeds)) != 20:
        parser.error("seeds must contain exactly 20 unique values")
    if 0.0 not in args.lambdas:
        parser.error("lambdas must include zero")
    if args.resolution <= 0:
        parser.error("resolution must be positive")
    return args


def load_base_module():
    path = BASE_EXPERIMENT / "run.py"
    spec = importlib.util.spec_from_file_location(
        "gdsa_exp03_glasses_random_render", path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load base experiment module: {}".format(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def filename(seed, method, value):
    return (
        "seed_{:04d}_{}_lambda_{:+g}.png".format(seed, method, value)
        .replace("+", "p")
        .replace("-", "m")
    )


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    base = load_base_module()
    from utils import get_gan_type, load_generator

    source_dir = Path(args.source_dir).resolve()
    source_file = source_dir / "verified_glasses_directions.npz"
    source_config_file = source_dir / "experiment_config.json"
    if not source_file.is_file():
        raise FileNotFoundError(source_file)
    if not source_config_file.is_file():
        raise FileNotFoundError(source_config_file)
    source_config = json.loads(source_config_file.read_text(encoding="utf-8"))
    with np.load(source_file, allow_pickle=False) as archive:
        candidate_q = np.asarray(archive["candidate_q"], dtype=np.float64)
        glasses_w = np.asarray(archive["glasses_w"], dtype=np.float64)
        alpha = float(np.asarray(archive["alpha"]).reshape(()))
        candidate_indices = np.asarray(
            archive["candidate_indices"], dtype=np.int64)
    if candidate_q.shape[1] != 3 or candidate_indices.tolist() != [4, 6, 7]:
        raise ValueError("expected oriented candidates 04, 06, and 07")

    generator = load_generator(source_config["model"]).eval()
    if get_gan_type(generator) not in ("stylegan", "stylegan2", "psp_stylegan2"):
        raise ValueError("Expected a StyleGAN-family generator")
    if candidate_q.shape[0] != int(generator.w_space_dim):
        raise ValueError("candidate dimension does not match generator")
    transform = base.build_legendre_transform(int(generator.w_space_dim))
    points = base.sample_w(
        generator, args.seeds, args.trunc_psi, args.trunc_layers)

    output = Path(args.output_dir).resolve()
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for seed, point in zip(args.seeds, points):
        h0 = base.chart_forward(point, transform, alpha)
        grid_rows = []
        for method_index, method in enumerate(METHODS):
            images = []
            for value in args.lambdas:
                if method == "sefa_glasses":
                    edited = point + float(value) * glasses_w
                else:
                    q = candidate_q[:, method_index - 1].copy()
                    tangent = base.inverse_chart_tangent(
                        point, q, transform, alpha)
                    q /= max(np.linalg.norm(tangent), 1e-12)
                    edited = base.chart_inverse(
                        h0 + float(value) * q, transform, alpha)
                image = base.decode_uint8(
                    generator, edited, resolution=args.resolution)
                images.append(image)
                image_file = filename(seed, method, value)
                base.Image.fromarray(image).save(image_dir / image_file)
                manifest_rows.append({
                    "seed": seed,
                    "method": method,
                    "lambda": value,
                    "image": str(Path("images") / image_file),
                })
            grid_rows.append((method, images))
        base.make_grid(
            grid_rows,
            args.lambdas,
            output / "random_seed_{:04d}_glasses_comparison.png".format(seed),
            "Glasses candidates / additional random seed {}".format(seed),
        )
        print("rendered random seed {}".format(seed), flush=True)

    with (output / "image_manifest.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    config = {
        "experiment": "07_semantic_glasses_random_20",
        "purpose": "visual rendering only; no semantic metrics or ranking",
        "source_direction_file": str(source_file),
        "source_direction_sha256": file_sha256(source_file),
        "candidate_indices": candidate_indices.tolist(),
        "candidate_reoptimized": False,
        "selection": "20 deterministic random seeds, excluding earlier experiment seeds",
        "random_selection_seed": RANDOM_SELECTION_SEED,
        "seeds": args.seeds,
        "model": source_config["model"],
        "alpha": alpha,
        "lambdas": args.lambdas,
        "trunc_psi": args.trunc_psi,
        "trunc_layers": args.trunc_layers,
        "resolution": args.resolution,
        "individual_image_count": len(manifest_rows),
        "grid_count": len(args.seeds),
    }
    (output / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Saved 20 random visual tests to {}".format(output), flush=True)


if __name__ == "__main__":
    main()

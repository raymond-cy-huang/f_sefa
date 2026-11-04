"""Verify candidate 00 as an eye-close/open direction on new identities."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE_EXPERIMENT = ROOT / "experiments_gdsa" / "03_unknown_semantic_discovery"
DEFAULT_SOURCE_DIR = BASE_EXPERIMENT / "outputs_structural_penalty"
DEFAULT_SEEDS = [131, 149, 167, 191, 211, 233, 257, 281, 307, 331]
DEFAULT_LAMBDAS = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10]
CANDIDATE_INDEX = 0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument(
        "--heldout-seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument(
        "--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    parser.add_argument("--trunc-psi", type=float, default=0.7)
    parser.add_argument("--trunc-layers", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--output-dir", default=str(HERE / "outputs"))
    args = parser.parse_args()
    if not args.heldout_seeds:
        parser.error("heldout-seeds must be non-empty")
    if len(set(args.heldout_seeds)) != len(args.heldout_seeds):
        parser.error("heldout-seeds must be unique")
    if not args.lambdas or 0.0 not in args.lambdas:
        parser.error("lambdas must be non-empty and include zero")
    if args.resolution <= 0:
        parser.error("resolution must be positive")
    return args


def load_base_module():
    module_path = BASE_EXPERIMENT / "run.py"
    spec = importlib.util.spec_from_file_location(
        "gdsa_unknown_semantic_discovery_run", module_path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load base experiment module: {}".format(module_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_filename(seed: int, value: float) -> str:
    return (
        "seed_{:03d}_candidate_{:02d}_lambda_{:+g}.png".format(
            seed, CANDIDATE_INDEX, value)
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
    source_direction_file = source_dir / "discovered_hilbert_directions.npz"
    source_config_file = source_dir / "experiment_config.json"
    if not source_direction_file.is_file():
        raise FileNotFoundError(source_direction_file)
    if not source_config_file.is_file():
        raise FileNotFoundError(source_config_file)

    source_config = json.loads(source_config_file.read_text(encoding="utf-8"))
    model_name = source_config["model"]
    with np.load(source_direction_file, allow_pickle=False) as archive:
        candidate_matrix = np.asarray(archive["candidate_q"], dtype=np.float64)
        alpha = float(np.asarray(archive["alpha"]).reshape(()))
    if candidate_matrix.ndim != 2 or candidate_matrix.shape[1] <= CANDIDATE_INDEX:
        raise ValueError(
            "candidate_q does not contain candidate {}".format(CANDIDATE_INDEX))
    candidate_q = candidate_matrix[:, CANDIDATE_INDEX].copy()
    if not np.isclose(alpha, float(source_config["alpha"])):
        raise ValueError("Source direction alpha disagrees with source config")

    generator = load_generator(model_name).eval()
    if get_gan_type(generator) not in ("stylegan", "stylegan2", "psp_stylegan2"):
        raise ValueError("Expected a StyleGAN-family generator")
    dimension = int(generator.w_space_dim)
    if candidate_q.shape != (dimension,):
        raise ValueError(
            "candidate dimension {} does not match generator dimension {}".format(
                candidate_q.shape, dimension))

    output_dir = Path(args.output_dir).resolve()
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    transform = base.build_legendre_transform(dimension)
    points = base.sample_w(
        generator, args.heldout_seeds, args.trunc_psi, args.trunc_layers)

    manifest_rows = []
    for seed, point in zip(args.heldout_seeds, points):
        h0 = base.chart_forward(point, transform, alpha)
        start_tangent = base.inverse_chart_tangent(
            point, candidate_q, transform, alpha)
        local_norm = float(np.linalg.norm(start_tangent))
        if local_norm <= 1e-12:
            raise ValueError("Candidate tangent vanished for seed {}".format(seed))
        q_scaled = candidate_q / local_norm

        images = []
        for value in args.lambdas:
            edited = base.chart_inverse(
                h0 + float(value) * q_scaled, transform, alpha)
            image = base.decode_uint8(
                generator, edited, resolution=args.resolution)
            images.append(image)
            filename = image_filename(seed, value)
            base.Image.fromarray(image).save(image_dir / filename)
            manifest_rows.append({
                "seed": seed,
                "candidate": CANDIDATE_INDEX,
                "lambda": value,
                "local_start_tangent_norm": local_norm,
                "image": str(Path("images") / filename),
            })

        base.make_grid(
            [("candidate_00", images)],
            args.lambdas,
            output_dir / "heldout_seed_{:03d}_candidate_00.png".format(seed),
            "Eye close/open verification / held-out seed {}".format(seed),
        )
        print("rendered seed {}".format(seed), flush=True)

    manifest_file = output_dir / "image_manifest.csv"
    with manifest_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    config = {
        "experiment": "04_verify_eyes_close_open",
        "purpose": "held-out visual verification of eye close/open consistency",
        "source_experiment": source_config.get("experiment"),
        "source_direction_file": str(source_direction_file),
        "source_direction_sha256": file_sha256(source_direction_file),
        "source_candidate_index": CANDIDATE_INDEX,
        "candidate_reoptimized": False,
        "model": model_name,
        "alpha": alpha,
        "heldout_seeds": args.heldout_seeds,
        "lambdas": args.lambdas,
        "trunc_psi": args.trunc_psi,
        "trunc_layers": args.trunc_layers,
        "resolution": args.resolution,
        "direction_scaling": (
            "candidate_q divided by the W-space norm of its inverse-chart "
            "tangent at each held-out identity"
        ),
        "individual_image_count": len(manifest_rows),
        "grid_count": len(args.heldout_seeds),
        "interpretation": (
            "Validate consistent eye close/open behavior across identities; "
            "other facial changes are treated as semantic coupling."
        ),
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Saved eye close/open verification to {}".format(output_dir))


if __name__ == "__main__":
    main()

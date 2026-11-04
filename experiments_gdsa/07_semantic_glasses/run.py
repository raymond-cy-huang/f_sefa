"""Verify Experiment 05 candidates 04, 06, and 07 as glasses directions."""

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
SOURCE_EXPERIMENT = ROOT / "experiments_gdsa" / "05_verify_hat_semantic"
DEFAULT_SOURCE_DIR = SOURCE_EXPERIMENT / "outputs"
EYE_SOURCE = BASE_EXPERIMENT / "outputs_structural_penalty" / "discovered_hilbert_directions.npz"
CANDIDATE_INDICES = (4, 6, 7)
REFERENCE_SEED = 367
DEFAULT_HELDOUT_SEEDS = [
    431, 449, 467, 487, 509, 523, 547, 563,
    587, 601, 619, 641, 659, 683, 701,
]
DEFAULT_LAMBDAS = [-8, -6, -4, -2, 0, 2, 4, 6, 8]
KNOWN_SEMANTICS = (
    ("gender", 1),
    ("age", 3),
    ("pose", 7),
    ("glasses", 10),
    ("smile", 18),
)
GLASSES_SEMANTIC_INDEX = 3


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--reference-seed", type=int, default=REFERENCE_SEED)
    parser.add_argument(
        "--heldout-seeds", type=int, nargs="+", default=DEFAULT_HELDOUT_SEEDS)
    parser.add_argument(
        "--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--response-resolution", type=int, default=64)
    parser.add_argument("--direction-batch", type=int, default=2)
    parser.add_argument("--trunc-psi", type=float, default=0.7)
    parser.add_argument("--trunc-layers", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--output-dir", default=str(HERE / "outputs"))
    args = parser.parse_args()
    if not args.heldout_seeds:
        parser.error("heldout-seeds must be non-empty")
    if args.reference_seed in args.heldout_seeds:
        parser.error("reference seed must not be repeated in heldout-seeds")
    if len(set(args.heldout_seeds)) != len(args.heldout_seeds):
        parser.error("heldout-seeds must be unique")
    if 0.0 not in args.lambdas:
        parser.error("lambdas must include zero")
    if args.epsilon <= 0 or args.response_resolution <= 0 or args.resolution <= 0:
        parser.error("epsilon and resolutions must be positive")
    return args


def load_base_module():
    path = BASE_EXPERIMENT / "run.py"
    spec = importlib.util.spec_from_file_location("gdsa_exp03_glasses_base", path)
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


def unit_columns(matrix):
    return matrix / np.maximum(
        np.linalg.norm(matrix, axis=0, keepdims=True), 1e-12)


def image_filename(split, seed, method, value):
    return (
        "{}_seed_{:03d}_{}_lambda_{:+g}.png".format(
            split, seed, method, value)
        .replace("+", "p")
        .replace("-", "m")
    )


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    base = load_base_module()
    from utils import factorize_weight, get_gan_type, load_generator

    source_dir = Path(args.source_dir).resolve()
    source_directions = source_dir / "hat_candidate_directions.npz"
    source_config_file = source_dir / "experiment_config.json"
    if not source_directions.is_file():
        raise FileNotFoundError(source_directions)
    if not source_config_file.is_file():
        raise FileNotFoundError(source_config_file)
    source_config = json.loads(source_config_file.read_text(encoding="utf-8"))
    with np.load(source_directions, allow_pickle=False) as archive:
        all_candidate_q = np.asarray(archive["candidate_q"], dtype=np.float64)
        alpha = float(np.asarray(archive["alpha"]).reshape(()))
    if all_candidate_q.ndim != 2 or all_candidate_q.shape[1] <= max(CANDIDATE_INDICES):
        raise ValueError("source does not contain candidates 04, 06, and 07")
    candidate_q = all_candidate_q[:, CANDIDATE_INDICES].copy()

    output = Path(args.output_dir).resolve()
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    model_name = source_config["model"]
    generator = load_generator(model_name).eval()
    if get_gan_type(generator) not in ("stylegan", "stylegan2", "psp_stylegan2"):
        raise ValueError("Expected a StyleGAN-family generator")
    dimension = int(generator.w_space_dim)
    if candidate_q.shape[0] != dimension:
        raise ValueError("source candidate dimension does not match generator")
    transform = base.build_legendre_transform(dimension)

    layers, boundaries, eigenvalues = factorize_weight(generator, "all")
    order = np.argsort(np.real(eigenvalues))[::-1]
    ranked = np.real(boundaries)[order].astype(np.float64)
    ranked /= np.maximum(np.linalg.norm(ranked, axis=1, keepdims=True), 1e-12)
    known_w = ranked[[rank for _, rank in KNOWN_SEMANTICS]].T
    glasses_w = known_w[:, GLASSES_SEMANTIC_INDEX]

    eye_q = None
    if EYE_SOURCE.is_file():
        with np.load(EYE_SOURCE, allow_pickle=False) as archive:
            eye_alpha = float(np.asarray(archive["alpha"]).reshape(()))
            if np.isclose(eye_alpha, alpha):
                eye_q = np.asarray(
                    archive["candidate_q"][:, 0], dtype=np.float64).copy()

    # Orient every candidate once on the original observation seed so positive
    # lambda follows the same local response sign as ranked SeFa glasses.
    reference_point = base.sample_w(
        generator, [args.reference_seed], args.trunc_psi, args.trunc_layers)[0]
    reference_tangents = np.column_stack([
        base.inverse_chart_tangent(
            reference_point, candidate_q[:, j], transform, alpha)
        for j in range(candidate_q.shape[1])
    ])
    reference_tangents = unit_columns(reference_tangents)
    reference_candidate_response = base.finite_difference_matrix(
        generator, reference_point, reference_tangents, args.epsilon,
        args.response_resolution, args.direction_batch, "face_edges")
    reference_glasses_response = base.finite_difference_matrix(
        generator, reference_point, glasses_w[:, None], args.epsilon,
        args.response_resolution, 1, "face_edges")[:, 0]
    orientation_cosines = []
    for j in range(candidate_q.shape[1]):
        cosine = float(
            reference_candidate_response[:, j] @ reference_glasses_response
            / max(
                np.linalg.norm(reference_candidate_response[:, j])
                * np.linalg.norm(reference_glasses_response),
                1e-12,
            )
        )
        orientation_cosines.append(cosine)
        if cosine < 0.0:
            candidate_q[:, j] *= -1.0

    heldout_points = base.sample_w(
        generator, args.heldout_seeds, args.trunc_psi, args.trunc_layers)
    samples = [("reference", args.reference_seed, reference_point)]
    samples += [("heldout", seed, point) for seed, point in zip(
        args.heldout_seeds, heldout_points)]

    per_seed_rows = []
    manifest_rows = []
    methods = ["sefa_glasses"] + [
        "candidate_{:02d}".format(index) for index in CANDIDATE_INDICES]
    for split, seed, point in samples:
        h0 = base.chart_forward(point, transform, alpha)
        local_candidates = np.column_stack([
            base.inverse_chart_tangent(
                point, candidate_q[:, j], transform, alpha)
            for j in range(candidate_q.shape[1])
        ])
        local_candidates = unit_columns(local_candidates)
        edit_directions = np.column_stack([glasses_w, local_candidates])

        method_response = base.finite_difference_matrix(
            generator, point, edit_directions, args.epsilon,
            args.response_resolution, args.direction_batch, "face_edges")
        known_response = base.finite_difference_matrix(
            generator, point, known_w, args.epsilon,
            args.response_resolution, args.direction_batch, "face_edges")
        method_response = unit_columns(method_response)
        known_response = unit_columns(known_response)
        known_cosines = np.abs(method_response.T @ known_response)

        eye_response = None
        if eye_q is not None:
            eye_tangent = base.inverse_chart_tangent(
                point, eye_q, transform, alpha)
            eye_tangent /= max(np.linalg.norm(eye_tangent), 1e-12)
            eye_response = base.finite_difference_matrix(
                generator, point, eye_tangent[:, None], args.epsilon,
                args.response_resolution, 1, "face_edges")[:, 0]
            eye_response /= max(np.linalg.norm(eye_response), 1e-12)

        grid_rows = []
        for method_index, method in enumerate(methods):
            glasses_cosine = float(
                method_response[:, method_index]
                @ known_response[:, GLASSES_SEMANTIC_INDEX])
            other_cosines = np.delete(
                known_cosines[method_index], GLASSES_SEMANTIC_INDEX)
            eye_cosine = (
                float(abs(method_response[:, method_index] @ eye_response))
                if eye_response is not None else float("nan")
            )
            per_seed_rows.append({
                "split": split,
                "seed": seed,
                "method": method,
                "signed_glasses_response_cosine": glasses_cosine,
                "abs_glasses_response_cosine": abs(glasses_cosine),
                "max_other_known_response_cosine": float(np.max(other_cosines)),
                "glasses_selectivity_margin": (
                    abs(glasses_cosine) - float(np.max(other_cosines))),
                "eye_response_cosine": eye_cosine,
            })

            images = []
            for value in args.lambdas:
                if method == "sefa_glasses":
                    edited = point + float(value) * glasses_w
                else:
                    candidate_column = method_index - 1
                    q = candidate_q[:, candidate_column].copy()
                    q /= max(np.linalg.norm(base.inverse_chart_tangent(
                        point, q, transform, alpha)), 1e-12)
                    edited = base.chart_inverse(
                        h0 + float(value) * q, transform, alpha)
                image = base.decode_uint8(
                    generator, edited, resolution=args.resolution)
                images.append(image)
                filename = image_filename(split, seed, method, value)
                base.Image.fromarray(image).save(image_dir / filename)
                manifest_rows.append({
                    "split": split,
                    "seed": seed,
                    "method": method,
                    "lambda": value,
                    "image": str(Path("images") / filename),
                })
            grid_rows.append((method, images))

        base.make_grid(
            grid_rows,
            args.lambdas,
            output / "{}_seed_{:03d}_glasses_comparison.png".format(split, seed),
            "Glasses candidates vs SeFa baseline / {} seed {}".format(split, seed),
        )
        print("rendered {} seed {}".format(split, seed), flush=True)

    aggregate_rows = []
    heldout_only = [row for row in per_seed_rows if row["split"] == "heldout"]
    for method in methods:
        rows = [row for row in heldout_only if row["method"] == method]
        aggregate_rows.append({
            "method": method,
            "heldout_count": len(rows),
            "abs_glasses_response_cosine_mean": float(np.mean([
                row["abs_glasses_response_cosine"] for row in rows])),
            "abs_glasses_response_cosine_min": float(np.min([
                row["abs_glasses_response_cosine"] for row in rows])),
            "max_other_known_response_cosine_mean": float(np.mean([
                row["max_other_known_response_cosine"] for row in rows])),
            "glasses_selectivity_margin_mean": float(np.mean([
                row["glasses_selectivity_margin"] for row in rows])),
            "eye_response_cosine_mean": float(np.mean([
                row["eye_response_cosine"] for row in rows])),
        })

    with (output / "per_seed_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_seed_rows[0]))
        writer.writeheader()
        writer.writerows(per_seed_rows)
    with (output / "aggregate_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)
    with (output / "image_manifest.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    np.savez_compressed(
        output / "verified_glasses_directions.npz",
        candidate_indices=np.asarray(CANDIDATE_INDICES, dtype=np.int64),
        candidate_q=candidate_q,
        source_orientation_cosines=np.asarray(orientation_cosines),
        glasses_w=glasses_w,
        alpha=np.asarray(alpha),
        heldout_points=heldout_points,
    )
    config = {
        "experiment": "07_semantic_glasses",
        "source_experiment": source_config.get("experiment"),
        "source_run": str(source_dir),
        "source_direction_file": str(source_directions),
        "source_direction_sha256": file_sha256(source_directions),
        "source_candidates": list(CANDIDATE_INDICES),
        "candidate_reoptimized": False,
        "model": model_name,
        "alpha": alpha,
        "reference_seed": args.reference_seed,
        "heldout_seeds": args.heldout_seeds,
        "baseline": "ranked SeFa glasses direction at rank 10",
        "candidate_editing": "source Hilbert direction with per-identity inverse-chart tangent normalization",
        "epsilon": args.epsilon,
        "response_resolution": args.response_resolution,
        "lambdas": args.lambdas,
        "trunc_psi": args.trunc_psi,
        "trunc_layers": args.trunc_layers,
        "resolution": args.resolution,
        "factorization_layers": [int(x) for x in layers],
        "eye_direction_used_for_leakage": str(EYE_SOURCE) if eye_q is not None else None,
        "individual_image_count": len(manifest_rows),
        "grid_count": len(samples),
        "evaluation_note": (
            "Response similarity to SeFa glasses is a reference metric, not "
            "independent semantic ground truth. Visual stability and held-out "
            "consistency determine whether the candidates are less entangled."
        ),
    }
    (output / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Saved glasses semantic verification to {}".format(output), flush=True)


if __name__ == "__main__":
    main()

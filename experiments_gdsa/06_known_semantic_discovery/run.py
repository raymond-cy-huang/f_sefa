"""Compare current target-conditioned discovery with known SeFa directions."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE_EXPERIMENT = ROOT / "experiments_gdsa" / "03_unknown_semantic_discovery"
SEMANTICS = (
    ("smile", 18),
    ("glasses", 10),
    ("pose", 7),
    ("gender", 1),
    ("age", 3),
)
DEFAULT_TRAIN_SEEDS = [11, 29, 47]
DEFAULT_HELDOUT_SEEDS = [131, 149, 167, 191, 211, 233, 257, 281, 307, 331]
DEFAULT_LAMBDAS = [-6, -4, -2, 0, 2, 4, 6]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="e4e_ffhq_encode")
    parser.add_argument("--search-rank-count", type=int, default=128)
    parser.add_argument(
        "--train-seeds", type=int, nargs="+", default=DEFAULT_TRAIN_SEEDS)
    parser.add_argument(
        "--heldout-seeds", type=int, nargs="+", default=DEFAULT_HELDOUT_SEEDS)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--response-resolution", type=int, default=64)
    parser.add_argument("--nuisance-weight", type=float, default=3.0)
    parser.add_argument("--direction-batch", type=int, default=2)
    parser.add_argument(
        "--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    parser.add_argument("--trunc-psi", type=float, default=0.7)
    parser.add_argument("--trunc-layers", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--output-dir", default=str(HERE / "outputs"))
    args = parser.parse_args()
    if args.search_rank_count <= max(rank for _, rank in SEMANTICS):
        parser.error("search-rank-count must include all five known ranks")
    if not args.train_seeds or not args.heldout_seeds:
        parser.error("train-seeds and heldout-seeds must be non-empty")
    if set(args.train_seeds).intersection(args.heldout_seeds):
        parser.error("train and heldout seeds must be disjoint")
    if len(set(args.heldout_seeds)) != len(args.heldout_seeds):
        parser.error("heldout-seeds must be unique")
    if 0.0 not in args.lambdas:
        parser.error("lambdas must include zero")
    if args.alpha < 0 or args.epsilon <= 0 or args.nuisance_weight < 0:
        parser.error("alpha and nuisance-weight must be non-negative; epsilon positive")
    return args


def load_base_module():
    path = BASE_EXPERIMENT / "run.py"
    spec = importlib.util.spec_from_file_location("gdsa_exp03_base", path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load base experiment module: {}".format(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unit_columns(matrix):
    return matrix / np.maximum(
        np.linalg.norm(matrix, axis=0, keepdims=True), 1e-12)


def residualize_vector(base, vector, exclusions):
    if exclusions.shape[1] == 0:
        return vector
    return base.residualize(vector[:, None], exclusions)[:, 0]


def optimize_target_direction(
        base, generator, transform, ranked, target_index, train_points, args):
    target_name, target_rank = SEMANTICS[target_index]
    other_ranks = [rank for i, (_, rank) in enumerate(SEMANTICS)
                   if i != target_index]
    search_ranks = [rank for rank in range(args.search_rank_count)
                    if rank not in other_ranks]
    search_w, _ = np.linalg.qr(ranked[search_ranks].T)

    mean_point = train_points.mean(axis=0)
    mean_scales = (
        np.ones(transform.shape[0]) if args.alpha == 0.0
        else np.cosh(args.alpha * (transform @ mean_point))
    )
    search_h, _ = np.linalg.qr(mean_scales[:, None] * transform @ search_w)
    target_w = ranked[target_rank].copy()
    target_w /= max(np.linalg.norm(target_w), 1e-12)
    other_w = unit_columns(ranked[other_ranks].T)

    residual_responses = []
    nuisance_responses = []
    target_couplings = []
    for sample_id, point in enumerate(train_points):
        local_search = np.column_stack([
            base.inverse_chart_tangent(
                point, search_h[:, j], transform, args.alpha)
            for j in range(search_h.shape[1])
        ])
        structural = base.finite_difference_matrix(
            generator, point, local_search, args.epsilon,
            args.response_resolution, args.direction_batch, "face_edges")
        other_response = base.finite_difference_matrix(
            generator, point, other_w, args.epsilon,
            args.response_resolution, args.direction_batch, "face_edges")
        residual = base.residualize(structural, other_response)
        target_response = base.finite_difference_matrix(
            generator, point, target_w[:, None], args.epsilon,
            args.response_resolution, 1, "face_edges")[:, 0]
        target_response = residualize_vector(
            base, target_response, other_response)
        target_response /= max(np.linalg.norm(target_response), 1e-12)
        residual_responses.append(residual)
        target_couplings.append(residual.T @ target_response)
        nuisance_responses.append(base.finite_difference_matrix(
            generator, point, local_search, args.epsilon,
            args.response_resolution, args.direction_batch, "lowfreq_rgb"))
        print("{} train anchor {} ready".format(target_name, sample_id), flush=True)

    energy = sum(x.T @ x for x in residual_responses) / len(residual_responses)
    nuisance = sum(x.T @ x for x in nuisance_responses) / len(nuisance_responses)
    energy_trace = max(float(np.trace(energy)), 1e-12)
    nuisance *= energy_trace / max(float(np.trace(nuisance)), 1e-12)
    denominator = energy + args.nuisance_weight * nuisance
    ridge = max(float(np.trace(denominator)) / len(denominator), 1e-12) * 1e-4
    inverse_sqrt = base.inverse_sqrt_spd(
        denominator + ridge * np.eye(len(denominator)))

    mean_coupling = np.mean(target_couplings, axis=0)
    operator = inverse_sqrt @ np.outer(mean_coupling, mean_coupling) @ inverse_sqrt
    operator = (operator + operator.T) / 2.0
    values, vectors = np.linalg.eigh(operator)
    coefficient = inverse_sqrt @ vectors[:, np.argmax(values)]
    if float(mean_coupling @ coefficient) < 0.0:
        coefficient *= -1.0

    q = search_h @ coefficient
    tangent_norms = [
        np.linalg.norm(base.inverse_chart_tangent(
            point, q, transform, args.alpha))
        for point in train_points
    ]
    q /= max(float(np.mean(tangent_norms)), 1e-12)
    diagnostics = {
        "target": target_name,
        "target_rank": target_rank,
        "search_dimension": len(search_ranks),
        "target_operator_score": float(np.max(values)),
        "mean_signed_target_coupling": float(mean_coupling @ coefficient),
    }
    return q, target_w, other_w, diagnostics


def image_name(seed, semantic, method, value):
    return (
        "seed_{:03d}_{}_{}_lambda_{:+g}.png".format(
            seed, semantic, method, value)
        .replace("+", "p")
        .replace("-", "m")
    )


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    base = load_base_module()
    from utils import factorize_weight, get_gan_type, load_generator

    output = Path(args.output_dir).resolve()
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    generator = load_generator(args.model).eval()
    if get_gan_type(generator) not in ("stylegan", "stylegan2", "psp_stylegan2"):
        raise ValueError("Expected a StyleGAN-family generator")
    dimension = int(generator.w_space_dim)
    transform = base.build_legendre_transform(dimension)
    layers, boundaries, eigenvalues = factorize_weight(generator, "all")
    order = np.argsort(np.real(eigenvalues))[::-1]
    ranked = np.real(boundaries)[order].astype(np.float64)
    ranked = ranked / np.maximum(
        np.linalg.norm(ranked, axis=1, keepdims=True), 1e-12)

    train_points = base.sample_w(
        generator, args.train_seeds, args.trunc_psi, args.trunc_layers)
    heldout_points = base.sample_w(
        generator, args.heldout_seeds, args.trunc_psi, args.trunc_layers)

    current_q = {}
    baseline_w = {}
    other_w = {}
    optimization_rows = []
    for index, (name, _) in enumerate(SEMANTICS):
        q, baseline, exclusions, diagnostics = optimize_target_direction(
            base, generator, transform, ranked, index, train_points, args)
        current_q[name] = q
        baseline_w[name] = baseline
        other_w[name] = exclusions
        optimization_rows.append(diagnostics)

    metric_accumulator = {
        (name, method): {"responses": [], "target": [], "leakage": [], "nuisance": []}
        for name, _ in SEMANTICS
        for method in ("baseline_sefa", "current_method")
    }
    manifest_rows = []
    for seed, point in zip(args.heldout_seeds, heldout_points):
        h0 = base.chart_forward(point, transform, args.alpha)
        grid_rows = []
        for name, _ in SEMANTICS:
            target_response = base.finite_difference_matrix(
                generator, point, baseline_w[name][:, None], args.epsilon,
                args.response_resolution, 1, "face_edges")[:, 0]
            target_response /= max(np.linalg.norm(target_response), 1e-12)
            exclusion_response = base.finite_difference_matrix(
                generator, point, other_w[name], args.epsilon,
                args.response_resolution, args.direction_batch, "face_edges")
            exclusion_response = unit_columns(exclusion_response)

            current_tangent = base.inverse_chart_tangent(
                point, current_q[name], transform, args.alpha)
            current_tangent /= max(np.linalg.norm(current_tangent), 1e-12)
            directions = {
                "baseline_sefa": baseline_w[name],
                "current_method": current_tangent,
            }
            for method, direction in directions.items():
                response = base.finite_difference_matrix(
                    generator, point, direction[:, None], args.epsilon,
                    args.response_resolution, 1, "face_edges")[:, 0]
                nuisance = base.finite_difference_matrix(
                    generator, point, direction[:, None], args.epsilon,
                    args.response_resolution, 1, "lowfreq_rgb")[:, 0]
                response_norm = max(np.linalg.norm(response), 1e-12)
                normalized_response = response / response_norm
                signed_target = float(normalized_response @ target_response)
                if method == "current_method" and signed_target < 0.0:
                    direction = -direction
                    normalized_response = -normalized_response
                    signed_target = -signed_target
                leakage = float(np.max(np.abs(
                    normalized_response @ exclusion_response)))
                metric_accumulator[(name, method)]["responses"].append(
                    normalized_response)
                metric_accumulator[(name, method)]["target"].append(signed_target)
                metric_accumulator[(name, method)]["leakage"].append(leakage)
                metric_accumulator[(name, method)]["nuisance"].append(
                    float(np.linalg.norm(nuisance) / response_norm))

                images = []
                for value in args.lambdas:
                    if method == "baseline_sefa":
                        edited = point + float(value) * direction
                    else:
                        local_q = current_q[name].copy()
                        if float(direction @ current_tangent) < 0.0:
                            local_q *= -1.0
                        local_q /= max(np.linalg.norm(base.inverse_chart_tangent(
                            point, local_q, transform, args.alpha)), 1e-12)
                        edited = base.chart_inverse(
                            h0 + float(value) * local_q, transform, args.alpha)
                    image = base.decode_uint8(
                        generator, edited, resolution=args.resolution)
                    images.append(image)
                    filename = image_name(seed, name, method, value)
                    base.Image.fromarray(image).save(image_dir / filename)
                    manifest_rows.append({
                        "seed": seed,
                        "semantic": name,
                        "method": method,
                        "lambda": value,
                        "image": str(Path("images") / filename),
                    })
                grid_rows.append(("{} / {}".format(name, method), images))

        base.make_grid(
            grid_rows,
            args.lambdas,
            output / "heldout_seed_{:03d}_comparison.png".format(seed),
            "Known semantics: baseline SeFa vs current method / seed {}".format(seed),
        )
        print("rendered held-out seed {}".format(seed), flush=True)

    metric_rows = []
    for name, _ in SEMANTICS:
        for method in ("baseline_sefa", "current_method"):
            values = metric_accumulator[(name, method)]
            response_matrix = np.column_stack(values["responses"])
            coherence = float(np.linalg.norm(
                np.mean(response_matrix, axis=1)) ** 2)
            metric_rows.append({
                "semantic": name,
                "method": method,
                "heldout_target_response_cosine_mean": float(np.mean(values["target"])),
                "heldout_target_response_cosine_min": float(np.min(values["target"])),
                "heldout_cross_identity_response_coherence": coherence,
                "heldout_non_target_known_leakage_mean": float(np.mean(values["leakage"])),
                "heldout_lowfreq_to_structural_norm_mean": float(np.mean(values["nuisance"])),
            })

    with (output / "comparison_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    with (output / "optimization_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(optimization_rows[0]))
        writer.writeheader()
        writer.writerows(optimization_rows)
    with (output / "image_manifest.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    np.savez_compressed(
        output / "known_semantic_directions.npz",
        semantic_names=np.asarray([name for name, _ in SEMANTICS]),
        semantic_ranks=np.asarray([rank for _, rank in SEMANTICS], dtype=np.int64),
        baseline_w=np.column_stack([baseline_w[name] for name, _ in SEMANTICS]),
        current_q=np.column_stack([current_q[name] for name, _ in SEMANTICS]),
        train_points=train_points,
        heldout_points=heldout_points,
        alpha=np.asarray(args.alpha),
    )
    config = {
        "experiment": "06_known_semantic_discovery",
        "purpose": "compare original known SeFa directions with the current target-conditioned method",
        "model": args.model,
        "semantics": [{"name": name, "rank": rank} for name, rank in SEMANTICS],
        "eyes_included": False,
        "baseline": "direct W-space traversal along the original ranked SeFa direction",
        "current_method": (
            "target-conditioned Hilbert-chart response coherence over the first "
            "128 ranks, other-known response residualization, and low-frequency RGB penalty"
        ),
        "search_rank_count": args.search_rank_count,
        "train_seeds": args.train_seeds,
        "heldout_seeds": args.heldout_seeds,
        "alpha": args.alpha,
        "epsilon": args.epsilon,
        "response_resolution": args.response_resolution,
        "nuisance_weight": args.nuisance_weight,
        "direction_batch": args.direction_batch,
        "lambdas": args.lambdas,
        "trunc_psi": args.trunc_psi,
        "trunc_layers": args.trunc_layers,
        "resolution": args.resolution,
        "random_seed": args.seed,
        "factorization_layers": [int(x) for x in layers],
        "individual_image_count": len(manifest_rows),
        "grid_count": len(args.heldout_seeds),
        "evaluation_note": (
            "The original SeFa response defines each target. Metrics therefore "
            "evaluate retention, identity consistency, leakage, and nuisance; "
            "they are not independent semantic ground truth."
        ),
    }
    (output / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Saved known-semantic comparison to {}".format(output), flush=True)


if __name__ == "__main__":
    main()

"""Search only SeFa ranks 128-511 for unknown semantic directions."""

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
SEARCH_RANK_START = 128
SEARCH_RANK_STOP = 512
EXPECTED_SEARCH_DIMENSION = SEARCH_RANK_STOP - SEARCH_RANK_START


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="e4e_ffhq_encode")
    parser.add_argument("--candidates-per-grid", type=int, default=8)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[11, 29, 47])
    parser.add_argument("--heldout-seeds", type=int, nargs="+", default=[71, 89, 107])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--response-resolution", type=int, default=64)
    parser.add_argument(
        "--feature-mode",
        choices=("rgb_centered", "face_edges"),
        default="face_edges",
    )
    parser.add_argument(
        "--nuisance-weight",
        type=float,
        default=3.0,
        help="Penalty on coherent low-frequency RGB/illumination response.",
    )
    parser.add_argument("--direction-batch", type=int, default=2)
    parser.add_argument(
        "--lambdas", type=float, nargs="+", default=[-6, -4, -2, 0, 2, 4, 6])
    parser.add_argument("--trunc-psi", type=float, default=0.7)
    parser.add_argument("--trunc-layers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument(
        "--output-dir",
        default=str(HERE / "outputs_all_384_candidates"),
    )
    args = parser.parse_args()
    if args.candidates_per_grid <= 0:
        parser.error("candidates-per-grid must be positive")
    if args.alpha < 0 or args.epsilon <= 0 or args.nuisance_weight < 0:
        parser.error("alpha must be non-negative and epsilon positive")
    if not args.train_seeds or not args.heldout_seeds:
        parser.error("train and heldout seeds must be non-empty")
    if 0.0 not in args.lambdas:
        parser.error("lambdas must include zero")
    return args


def load_base_module():
    module_path = BASE_EXPERIMENT / "run.py"
    spec = importlib.util.spec_from_file_location(
        "gdsa_unknown_semantic_discovery_remaining_ranks", module_path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load base experiment module: {}".format(module_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    base = load_base_module()
    from utils import factorize_weight, get_gan_type, load_generator

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    generator = load_generator(args.model).eval()
    if get_gan_type(generator) not in ("stylegan", "stylegan2", "psp_stylegan2"):
        raise ValueError("Expected a StyleGAN-family generator")
    dimension = int(generator.w_space_dim)
    if dimension != SEARCH_RANK_STOP:
        raise ValueError(
            "Expected a 512-dimensional W space, got {}".format(dimension))
    transform = base.build_legendre_transform(dimension)

    layers, boundaries, eigenvalues = factorize_weight(generator, "all")
    eigenvalues = np.real(eigenvalues).astype(np.float64)
    boundaries = np.real(boundaries).astype(np.float64)
    ranked = boundaries[np.argsort(eigenvalues)[::-1]]
    known_w = ranked[list(base.KNOWN_RANKS)].T
    known_w, _ = np.linalg.qr(known_w)

    search_ranks = list(range(SEARCH_RANK_START, SEARCH_RANK_STOP))
    overlap = sorted(set(search_ranks).intersection(base.KNOWN_RANKS))
    if overlap:
        raise ValueError("Known ranks unexpectedly overlap search: {}".format(overlap))
    if len(search_ranks) != EXPECTED_SEARCH_DIMENSION:
        raise ValueError("Expected exactly 384 remaining search ranks")
    search_w = ranked[search_ranks].T
    search_w, _ = np.linalg.qr(search_w)

    train_points = base.sample_w(
        generator, args.train_seeds, args.trunc_psi, args.trunc_layers)
    mean_point = train_points.mean(axis=0)
    mean_coordinate = transform @ mean_point
    mean_scales = (
        np.ones_like(mean_coordinate)
        if args.alpha == 0.0
        else np.cosh(args.alpha * mean_coordinate)
    )
    mean_jacobian = mean_scales[:, None] * transform
    search_h, _ = np.linalg.qr(mean_jacobian @ search_w)

    residual_matrices = []
    nuisance_matrices = []
    for sample_id, point in enumerate(train_points):
        local_search = np.column_stack([
            base.inverse_chart_tangent(
                point, search_h[:, index], transform, args.alpha)
            for index in range(search_h.shape[1])
        ])
        search_response = base.finite_difference_matrix(
            generator,
            point,
            local_search,
            args.epsilon,
            args.response_resolution,
            args.direction_batch,
            args.feature_mode,
        )
        known_response = base.finite_difference_matrix(
            generator,
            point,
            known_w,
            args.epsilon,
            args.response_resolution,
            args.direction_batch,
            args.feature_mode,
        )
        residual = base.residualize(search_response, known_response)
        residual_matrices.append(residual)
        if args.nuisance_weight > 0.0:
            nuisance_matrices.append(base.finite_difference_matrix(
                generator,
                point,
                local_search,
                args.epsilon,
                args.response_resolution,
                args.direction_batch,
                "lowfreq_rgb",
            ))
        print(
            "sample {} residual_fraction={:.6f}".format(
                sample_id,
                np.linalg.norm(residual)
                / max(np.linalg.norm(search_response), 1e-12),
            ),
            flush=True,
        )

    energy = sum(matrix.T @ matrix for matrix in residual_matrices)
    energy /= len(residual_matrices)
    mean_response = sum(residual_matrices) / len(residual_matrices)
    coherence = mean_response.T @ mean_response
    denominator = energy.copy()
    nuisance_trace_ratio = 0.0
    if nuisance_matrices:
        nuisance_energy = sum(
            matrix.T @ matrix for matrix in nuisance_matrices)
        nuisance_energy /= len(nuisance_matrices)
        energy_trace = max(float(np.trace(energy)), 1e-12)
        nuisance_trace = max(float(np.trace(nuisance_energy)), 1e-12)
        nuisance_energy *= energy_trace / nuisance_trace
        denominator += args.nuisance_weight * nuisance_energy
        nuisance_trace_ratio = float(np.trace(nuisance_energy) / energy_trace)
    ridge = max(float(np.trace(denominator)) / len(denominator), 1e-12) * 1e-4
    inverse_sqrt = base.inverse_sqrt_spd(
        denominator + ridge * np.eye(len(denominator)))
    operator = inverse_sqrt @ coherence @ inverse_sqrt
    operator = (operator + operator.T) / 2.0

    # The earlier experiment requested only the leading eight Stiefel columns.
    # Here the entire symmetric eigensystem is retained so every dimension of
    # the 384-dimensional remaining-rank span can be reviewed. Descending
    # eigenvalue order is the coherence-score order.
    scores, whitened_vectors = np.linalg.eigh(operator)
    score_order = np.argsort(scores)[::-1]
    scores = scores[score_order]
    whitened_vectors = whitened_vectors[:, score_order]
    coefficient_matrix = inverse_sqrt @ whitened_vectors
    candidate_count = coefficient_matrix.shape[1]
    if candidate_count != EXPECTED_SEARCH_DIMENSION:
        raise ValueError(
            "Expected 384 full-basis candidates, got {}".format(candidate_count))

    candidate_q = []
    for index in range(candidate_count):
        q = search_h @ coefficient_matrix[:, index]
        tangent_norms = [
            np.linalg.norm(base.inverse_chart_tangent(
                point, q, transform, args.alpha))
            for point in train_points
        ]
        q /= max(float(np.mean(tangent_norms)), 1e-12)
        candidate_q.append(q)
    candidate_q = np.column_stack(candidate_q)

    metric_rows = []
    for index in range(candidate_count):
        response_norms = [
            float(np.linalg.norm(matrix @ coefficient_matrix[:, index]))
            for matrix in residual_matrices
        ]
        local_cosines = []
        for point in train_points:
            tangent = base.inverse_chart_tangent(
                point, candidate_q[:, index], transform, args.alpha)
            tangent /= max(np.linalg.norm(tangent), 1e-12)
            local_cosines.append(float(np.max(np.abs(known_w.T @ tangent))))
        metric_rows.append({
            "candidate": index,
            "coherence_score": float(scores[index]),
            "mean_residual_response_norm": float(np.mean(response_norms)),
            "std_residual_response_norm": float(np.std(response_norms)),
            "max_abs_latent_cosine_with_known_mean": float(np.mean(local_cosines)),
        })

    heldout_points = base.sample_w(
        generator, args.heldout_seeds, args.trunc_psi, args.trunc_layers)
    heldout_known_response_cosines = [[] for _ in range(candidate_count)]
    heldout_known_by_semantic = [
        {name: [] for name, _ in base.KNOWN_SEMANTICS}
        for _ in range(candidate_count)
    ]
    for seed, point in zip(args.heldout_seeds, heldout_points):
        h0 = base.chart_forward(point, transform, args.alpha)
        heldout_directions = np.column_stack([
            base.inverse_chart_tangent(
                point, candidate_q[:, candidate], transform, args.alpha)
            for candidate in range(candidate_count)
        ])
        heldout_directions /= np.maximum(
            np.linalg.norm(heldout_directions, axis=0, keepdims=True), 1e-12)
        candidate_response = base.finite_difference_matrix(
            generator,
            point,
            heldout_directions,
            args.epsilon,
            args.response_resolution,
            args.direction_batch,
            args.feature_mode,
        )
        known_response = base.finite_difference_matrix(
            generator,
            point,
            known_w,
            args.epsilon,
            args.response_resolution,
            args.direction_batch,
            args.feature_mode,
        )
        candidate_response /= np.maximum(
            np.linalg.norm(candidate_response, axis=0, keepdims=True), 1e-12)
        known_response /= np.maximum(
            np.linalg.norm(known_response, axis=0, keepdims=True), 1e-12)
        response_cosines = np.abs(candidate_response.T @ known_response)
        for candidate in range(candidate_count):
            heldout_known_response_cosines[candidate].append(
                float(np.max(response_cosines[candidate])))
            for semantic_index, (name, _) in enumerate(base.KNOWN_SEMANTICS):
                heldout_known_by_semantic[candidate][name].append(
                    float(response_cosines[candidate, semantic_index]))

        for batch_start in range(0, candidate_count, args.candidates_per_grid):
            batch_stop = min(
                batch_start + args.candidates_per_grid, candidate_count)
            batch_index = batch_start // args.candidates_per_grid
            batch_name = "batch_{:03d}_candidates_{:03d}_{:03d}".format(
                batch_index, batch_start, batch_stop - 1)
            batch_dir = output_dir / batch_name
            image_dir = batch_dir / "images"
            image_dir.mkdir(parents=True, exist_ok=True)
            grid_rows = []

            for candidate in range(batch_start, batch_stop):
                q = candidate_q[:, candidate]
                start_tangent = base.inverse_chart_tangent(
                    point, q, transform, args.alpha)
                q_scaled = q / max(np.linalg.norm(start_tangent), 1e-12)
                images = []
                for value in args.lambdas:
                    edited = base.chart_inverse(
                        h0 + float(value) * q_scaled, transform, args.alpha)
                    image = base.decode_uint8(generator, edited)
                    images.append(image)
                    filename = (
                        "seed_{:03d}_candidate_{:03d}_lambda_{:+g}.png".format(
                            seed, candidate, value)
                        .replace("+", "p")
                        .replace("-", "m")
                    )
                    base.Image.fromarray(image).save(image_dir / filename)
                grid_rows.append((
                    "candidate_{:03d}".format(candidate), images))

            base.make_grid(
                grid_rows,
                args.lambdas,
                batch_dir / (
                    "heldout_seed_{:03d}_candidates_{:03d}_{:03d}.png".format(
                        seed, batch_start, batch_stop - 1)),
                "Ranked candidates {:03d}-{:03d} / held-out seed {}".format(
                    batch_start, batch_stop - 1, seed),
            )
            print(
                "rendered seed {} {}".format(seed, batch_name), flush=True)

    for candidate, values in enumerate(heldout_known_response_cosines):
        metric_rows[candidate][
            "heldout_max_abs_response_cosine_with_known_mean"
        ] = float(np.mean(values))
        metric_rows[candidate][
            "heldout_max_abs_response_cosine_with_known_max"
        ] = float(np.max(values))
        for name, _ in base.KNOWN_SEMANTICS:
            metric_rows[candidate][
                "heldout_abs_response_cosine_{}_mean".format(name)
            ] = float(np.mean(heldout_known_by_semantic[candidate][name]))

    np.savez_compressed(
        output_dir / "discovered_hilbert_directions.npz",
        candidate_q=candidate_q,
        coefficient_matrix=coefficient_matrix,
        coherence_scores=scores,
        whitened_operator_eigenvectors=whitened_vectors,
        search_h=search_h,
        known_w=known_w,
        search_ranks=np.asarray(search_ranks, dtype=np.int64),
        train_points=train_points,
        heldout_points=heldout_points,
        alpha=np.asarray(args.alpha),
    )
    with (output_dir / "candidate_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)

    config = {
        "experiment": "03_2_unknown_semantic_discovery",
        "parent_experiment": "03_unknown_semantic_discovery",
        "model": args.model,
        "search_scope": "only previously unexplored ranked SeFa directions",
        "search_rank_start_inclusive": SEARCH_RANK_START,
        "search_rank_stop_exclusive": SEARCH_RANK_STOP,
        "search_ranks": search_ranks,
        "search_dimension": len(search_ranks),
        "known_exclusion_ranks": list(base.KNOWN_RANKS),
        "known_ranks_overlapping_search": overlap,
        "known_response_residualization": True,
        "num_candidates": candidate_count,
        "candidate_order": "descending coherence score",
        "candidate_solver": "full symmetric eigendecomposition",
        "candidates_per_grid": args.candidates_per_grid,
        "batch_count": (
            candidate_count + args.candidates_per_grid - 1
        ) // args.candidates_per_grid,
        "train_seeds": args.train_seeds,
        "heldout_seeds": args.heldout_seeds,
        "alpha": args.alpha,
        "epsilon": args.epsilon,
        "response_resolution": args.response_resolution,
        "feature_mode": args.feature_mode,
        "nuisance_weight": args.nuisance_weight,
        "nuisance_feature_mode": (
            "lowfreq_rgb" if args.nuisance_weight > 0.0 else None),
        "nuisance_trace_ratio_after_matching": nuisance_trace_ratio,
        "direction_batch": args.direction_batch,
        "lambdas": args.lambdas,
        "trunc_psi": args.trunc_psi,
        "trunc_layers": args.trunc_layers,
        "random_seed": args.seed,
        "factorization_layers": [int(value) for value in layers],
        "individual_image_count": (
            len(args.heldout_seeds) * candidate_count * len(args.lambdas)),
        "grid_count": (
            len(args.heldout_seeds)
            * ((candidate_count + args.candidates_per_grid - 1)
               // args.candidates_per_grid)
        ),
        "interpretation_boundary": (
            "Candidates are anonymous broad-search transformations from ranks "
            "128-511. Human review determines whether any direction has a "
            "consistent semantic interpretation."
        ),
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(
        "Saved all 384 ranked candidates to {}".format(output_dir),
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Discover semantics under multichannel RGB quotient response metrics."""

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
import torch.nn.functional as functional


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE_EXPERIMENT = ROOT / "experiments_gdsa" / "03_unknown_semantic_discovery"
EYE_SOURCE = BASE_EXPERIMENT / "outputs_structural_penalty" / "discovered_hilbert_directions.npz"
KNOWN_SEMANTICS = (
    ("gender", 1),
    ("age", 3),
    ("pose", 7),
    ("glasses", 10),
    ("smile", 18),
)
DEFAULT_TRAIN_SEEDS = [11, 29, 47, 71, 89, 107]
DEFAULT_HELDOUT_SEEDS = [131, 149, 167, 191, 211, 233, 257, 281, 307, 331]
DEFAULT_LAMBDAS = [-12, -8, -4, 0, 4, 8, 12]
DEFAULT_RGB_WEIGHTS = [1.0, 3.0, 6.0]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="e4e_ffhq_encode")
    parser.add_argument(
        "--train-seeds", type=int, nargs="+", default=DEFAULT_TRAIN_SEEDS)
    parser.add_argument(
        "--heldout-seeds", type=int, nargs="+", default=DEFAULT_HELDOUT_SEEDS)
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument(
        "--rgb-weights", type=float, nargs="+", default=DEFAULT_RGB_WEIGHTS)
    parser.add_argument("--background-weight", type=float, default=2.0)
    parser.add_argument("--known-weight", type=float, default=3.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--response-resolution", type=int, default=64)
    parser.add_argument("--direction-batch", type=int, default=2)
    parser.add_argument(
        "--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    parser.add_argument("--trunc-psi", type=float, default=0.7)
    parser.add_argument("--trunc-layers", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--output-dir", default=str(HERE / "outputs"))
    args = parser.parse_args()
    if not args.train_seeds or not args.heldout_seeds:
        parser.error("train-seeds and heldout-seeds must be non-empty")
    if set(args.train_seeds).intersection(args.heldout_seeds):
        parser.error("train and heldout seeds must be disjoint")
    if args.num_candidates <= 0 or args.num_candidates > 512:
        parser.error("num-candidates must be in [1, 512]")
    if not args.rgb_weights or min(args.rgb_weights) < 0:
        parser.error("rgb-weights must be non-empty and non-negative")
    if args.background_weight < 0 or args.known_weight < 0:
        parser.error("penalty weights must be non-negative")
    if args.alpha < 0 or args.epsilon <= 0:
        parser.error("alpha must be non-negative and epsilon positive")
    if args.response_resolution < 16 or args.resolution <= 0:
        parser.error("response-resolution must be >=16 and resolution positive")
    if 0.0 not in args.lambdas:
        parser.error("lambdas must include zero")
    return args


def load_base_module():
    path = BASE_EXPERIMENT / "run.py"
    spec = importlib.util.spec_from_file_location("gdsa_exp03_rgb_quotient", path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load base experiment module: {}".format(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def edge_tensor(images):
    gray = (
        0.2989 * images[:, 0:1]
        + 0.5870 * images[:, 1:2]
        + 0.1140 * images[:, 2:3]
    )
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=gray.device,
        dtype=gray.dtype,
    )[None, None] / 8.0
    sobel_y = sobel_x.transpose(-1, -2)
    gx = functional.conv2d(gray, sobel_x, padding=1)
    gy = functional.conv2d(gray, sobel_y, padding=1)
    high = gray - functional.avg_pool2d(gray, 5, stride=1, padding=2)
    return torch.cat([gx, gy, high], dim=1)


def normalized_masked_features(tensor, mask):
    weighted = tensor * mask
    scale = torch.sqrt(torch.clamp(
        mask.square().sum() * tensor.shape[1], min=1.0))
    return weighted.flatten(1) / scale


def response_channels(images):
    edges = edge_tensor(images)
    height, width = images.shape[-2:]
    axis_y = torch.linspace(
        -1.0, 1.0, height, device=images.device, dtype=images.dtype)
    axis_x = torch.linspace(
        -1.0, 1.0, width, device=images.device, dtype=images.dtype)
    yy, xx = torch.meshgrid(axis_y, axis_x, indexing="ij")
    face_mask = torch.exp(-0.5 * ((xx / 0.62) ** 2 + (yy / 0.78) ** 2))[None, None]
    background_mask = (1.0 - face_mask).clamp(0.0, 1.0)

    structural = normalized_masked_features(edges, face_mask)
    background = normalized_masked_features(edges, background_mask)
    dc = images.mean(dim=(-2, -1)) / np.sqrt(3.0)

    low_rgb = functional.adaptive_avg_pool2d(images, (8, 8))
    low_gray = (
        0.2989 * low_rgb[:, 0:1]
        + 0.5870 * low_rgb[:, 1:2]
        + 0.1140 * low_rgb[:, 2:3]
    )
    low_luma = low_gray - low_gray.mean(dim=(-2, -1), keepdim=True)
    low_luma = low_luma.flatten(1) / np.sqrt(low_luma[0].numel())

    opponent = torch.stack([
        low_rgb[:, 0] - low_rgb[:, 1],
        low_rgb[:, 2] - low_rgb[:, 1],
    ], dim=1)
    opponent = opponent - opponent.mean(dim=(-2, -1), keepdim=True)
    chroma = opponent.flatten(1) / np.sqrt(opponent[0].numel())
    return {
        "structural": structural,
        "dc_rgb": dc,
        "low_luma": low_luma,
        "low_chroma": chroma,
        "background": background,
    }


@torch.no_grad()
def finite_difference_channels(
        base, generator, point, directions, epsilon, resolution, direction_batch):
    names = ("structural", "dc_rgb", "low_luma", "low_chroma", "background")
    parts = {name: [] for name in names}
    for start in range(0, directions.shape[1], direction_batch):
        block = directions[:, start:start + direction_batch].T
        paired = np.concatenate([
            point[None, :] + epsilon * block,
            point[None, :] - epsilon * block,
        ], axis=0)
        features = response_channels(base.synthesize(generator, paired, resolution))
        count = len(block)
        for name in names:
            derivative = (
                features[name][:count] - features[name][count:]
            ) / (2.0 * epsilon)
            parts[name].append(
                derivative.cpu().numpy().T.astype(np.float64))
    return {name: np.concatenate(blocks, axis=1)
            for name, blocks in parts.items()}


def trace_match(matrix, reference_trace):
    return matrix * (
        reference_trace / max(float(np.trace(matrix)), 1e-12))


def response_projection_gram(structural, exclusion_coefficients):
    exclusion = structural @ exclusion_coefficients
    gram = exclusion.T @ exclusion
    ridge = max(float(np.trace(gram)) / max(len(gram), 1), 1e-12) * 1e-8
    cross = exclusion.T @ structural
    return cross.T @ np.linalg.solve(
        gram + ridge * np.eye(len(gram)), cross)


def branch_name(weight):
    return "rgb_penalty_{:g}".format(weight).replace(".", "p")


def image_filename(seed, candidate, value):
    return (
        "seed_{:03d}_candidate_{:02d}_lambda_{:+g}.png".format(
            seed, candidate, value)
        .replace("+", "p").replace("-", "m")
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
    output.mkdir(parents=True, exist_ok=True)
    generator = load_generator(args.model).eval()
    if get_gan_type(generator) not in ("stylegan", "stylegan2", "psp_stylegan2"):
        raise ValueError("Expected a StyleGAN-family generator")
    dimension = int(generator.w_space_dim)
    if dimension != 512:
        raise ValueError("Expected 512-dimensional W space")

    transform = base.build_legendre_transform(dimension)
    layers, boundaries, eigenvalues = factorize_weight(generator, "all")
    order = np.argsort(np.real(eigenvalues))[::-1]
    ranked = np.real(boundaries)[order].astype(np.float64)
    ranked /= np.maximum(np.linalg.norm(ranked, axis=1, keepdims=True), 1e-12)
    search_w, _ = np.linalg.qr(ranked.T)
    known_w = ranked[[rank for _, rank in KNOWN_SEMANTICS]].T

    eye_q = None
    if EYE_SOURCE.is_file():
        with np.load(EYE_SOURCE, allow_pickle=False) as archive:
            eye_alpha = float(np.asarray(archive["alpha"]).reshape(()))
            if np.isclose(eye_alpha, args.alpha):
                eye_q = np.asarray(
                    archive["candidate_q"][:, 0], dtype=np.float64).copy()

    train_points = base.sample_w(
        generator, args.train_seeds, args.trunc_psi, args.trunc_layers)
    mean_point = train_points.mean(axis=0)
    scales = (
        np.ones(dimension) if args.alpha == 0.0
        else np.cosh(args.alpha * (transform @ mean_point))
    )
    search_h, _ = np.linalg.qr(scales[:, None] * transform @ search_w)

    channel_names = ("structural", "dc_rgb", "low_luma", "low_chroma", "background")
    grams = {name: np.zeros((dimension, dimension), dtype=np.float64)
             for name in channel_names}
    known_gram = np.zeros((dimension, dimension), dtype=np.float64)
    structural_sum = None
    for anchor_index, point in enumerate(train_points):
        local_search = np.column_stack([
            base.inverse_chart_tangent(
                point, search_h[:, j], transform, args.alpha)
            for j in range(dimension)
        ])
        responses = finite_difference_channels(
            base, generator, point, local_search, args.epsilon,
            args.response_resolution, args.direction_batch)
        if structural_sum is None:
            structural_sum = np.zeros_like(responses["structural"])
        structural_sum += responses["structural"]
        for name in channel_names:
            grams[name] += responses[name].T @ responses[name]

        exclusions = [known_w]
        if eye_q is not None:
            eye_tangent = base.inverse_chart_tangent(
                point, eye_q, transform, args.alpha)
            exclusions.append(eye_tangent[:, None])
        exclusion_directions = np.column_stack(exclusions)
        exclusion_coefficients = np.linalg.solve(
            local_search, exclusion_directions)
        known_gram += response_projection_gram(
            responses["structural"], exclusion_coefficients)
        print(
            "training anchor {} seed {} ready".format(
                anchor_index, args.train_seeds[anchor_index]),
            flush=True,
        )

    train_count = len(train_points)
    for name in channel_names:
        grams[name] /= train_count
    known_gram /= train_count
    mean_structural = structural_sum / train_count
    coherence = mean_structural.T @ mean_structural
    reference_trace = max(float(np.trace(grams["structural"])), 1e-12)

    heldout_points = base.sample_w(
        generator, args.heldout_seeds, args.trunc_psi, args.trunc_layers)
    saved_directions = {}
    all_metric_rows = []
    manifest_rows = []
    for rgb_weight in args.rgb_weights:
        name = branch_name(rgb_weight)
        branch_dir = output / name
        image_dir = branch_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)

        denominator = grams["structural"].copy()
        denominator += (2.0 * rgb_weight) * trace_match(
            grams["dc_rgb"], reference_trace)
        denominator += rgb_weight * trace_match(
            grams["low_luma"], reference_trace)
        denominator += (0.5 * rgb_weight) * trace_match(
            grams["low_chroma"], reference_trace)
        denominator += args.background_weight * trace_match(
            grams["background"], reference_trace)
        denominator += args.known_weight * trace_match(
            known_gram, reference_trace)
        ridge = max(float(np.trace(denominator)) / dimension, 1e-12) * 1e-4
        inverse_sqrt = base.inverse_sqrt_spd(
            denominator + ridge * np.eye(dimension))
        operator = inverse_sqrt @ coherence @ inverse_sqrt
        operator = (operator + operator.T) / 2.0
        scores, vectors = np.linalg.eigh(operator)
        indices = np.argsort(scores)[::-1][:args.num_candidates]
        scores = scores[indices]
        coefficients = inverse_sqrt @ vectors[:, indices]

        candidate_q = []
        for candidate in range(args.num_candidates):
            q = search_h @ coefficients[:, candidate]
            norms = [np.linalg.norm(base.inverse_chart_tangent(
                point, q, transform, args.alpha)) for point in train_points]
            q /= max(float(np.mean(norms)), 1e-12)
            candidate_q.append(q)
            all_metric_rows.append({
                "branch": name,
                "rgb_weight": rgb_weight,
                "candidate": candidate,
                "coherence_score": float(scores[candidate]),
            })
        candidate_q = np.column_stack(candidate_q)
        saved_directions[name] = candidate_q

        for seed, point in zip(args.heldout_seeds, heldout_points):
            h0 = base.chart_forward(point, transform, args.alpha)
            grid_rows = []
            for candidate in range(args.num_candidates):
                q = candidate_q[:, candidate].copy()
                tangent = base.inverse_chart_tangent(
                    point, q, transform, args.alpha)
                q /= max(np.linalg.norm(tangent), 1e-12)
                images = []
                for value in args.lambdas:
                    edited = base.chart_inverse(
                        h0 + float(value) * q, transform, args.alpha)
                    image = base.decode_uint8(
                        generator, edited, resolution=args.resolution)
                    images.append(image)
                    filename = image_filename(seed, candidate, value)
                    base.Image.fromarray(image).save(image_dir / filename)
                    manifest_rows.append({
                        "branch": name,
                        "rgb_weight": rgb_weight,
                        "seed": seed,
                        "candidate": candidate,
                        "lambda": value,
                        "image": str(Path(name) / "images" / filename),
                    })
                grid_rows.append(("candidate_{:02d}".format(candidate), images))
            base.make_grid(
                grid_rows,
                args.lambdas,
                branch_dir / "heldout_seed_{:03d}_candidates.png".format(seed),
                "RGB quotient {} / held-out seed {}".format(name, seed),
            )
            print("rendered {} seed {}".format(name, seed), flush=True)

    np.savez_compressed(
        output / "rgb_quotient_directions.npz",
        **saved_directions,
        search_h=search_h,
        train_points=train_points,
        heldout_points=heldout_points,
        alpha=np.asarray(args.alpha),
    )
    with (output / "candidate_scores.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_metric_rows[0]))
        writer.writeheader(); writer.writerows(all_metric_rows)
    with (output / "image_manifest.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader(); writer.writerows(manifest_rows)

    config = {
        "experiment": "08_rgb_quotient_semantic_discovery",
        "model": args.model,
        "framework": "Legendre Hilbert + sinh chart + response operator + generator Jacobian",
        "search_dimension": dimension,
        "known_ranks_retained": [rank for _, rank in KNOWN_SEMANTICS],
        "known_response_soft_penalty": True,
        "eye_response_soft_penalty": eye_q is not None,
        "train_seeds": args.train_seeds,
        "heldout_seeds": args.heldout_seeds,
        "num_candidates_per_branch": args.num_candidates,
        "rgb_weights": args.rgb_weights,
        "rgb_channel_weights": {
            "dc_rgb_multiplier": 2.0,
            "low_luma_multiplier": 1.0,
            "low_chroma_multiplier": 0.5,
        },
        "background_weight": args.background_weight,
        "known_weight": args.known_weight,
        "alpha": args.alpha,
        "epsilon": args.epsilon,
        "response_resolution": args.response_resolution,
        "direction_batch": args.direction_batch,
        "lambdas": args.lambdas,
        "trunc_psi": args.trunc_psi,
        "trunc_layers": args.trunc_layers,
        "resolution": args.resolution,
        "random_seed": args.seed,
        "factorization_layers": [int(x) for x in layers],
        "individual_image_count": len(manifest_rows),
        "grid_count": len(args.rgb_weights) * len(args.heldout_seeds),
        "interpretation_boundary": (
            "Candidates are anonymous response-operator directions. Human review "
            "is required before assigning any semantic label."
        ),
    }
    (output / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Saved RGB quotient discovery to {}".format(output), flush=True)


if __name__ == "__main__":
    main()

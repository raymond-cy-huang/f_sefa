"""Discover anonymous nose-region semantics with training-free response quotients."""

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
EYE_SOURCE = (
    BASE_EXPERIMENT
    / "outputs_structural_penalty"
    / "discovered_hilbert_directions.npz"
)
KNOWN_SEMANTICS = (
    ("gender", 1),
    ("age", 3),
    ("pose", 7),
    ("glasses", 10),
    ("smile", 18),
)
DEFAULT_TRAIN_SEEDS = [11, 29, 47, 71, 89, 107]
DEFAULT_SELECTION_SEEDS = [131, 149, 167, 191]
DEFAULT_HELDOUT_SEEDS = [211, 233, 257, 281, 307, 331, 349, 389]
DEFAULT_LAMBDAS = [-8, -4, 0, 4, 8]
BRANCHES = ("resefa_energy", "gdsa_coherence")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="e4e_ffhq_encode")
    parser.add_argument(
        "--train-seeds", type=int, nargs="+", default=DEFAULT_TRAIN_SEEDS)
    parser.add_argument(
        "--selection-seeds", type=int, nargs="+", default=DEFAULT_SELECTION_SEEDS)
    parser.add_argument(
        "--heldout-seeds", type=int, nargs="+", default=DEFAULT_HELDOUT_SEEDS)
    parser.add_argument("--search-dimension", type=int, default=512)
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--outside-weight", type=float, default=3.0)
    parser.add_argument("--rgb-weight", type=float, default=2.0)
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
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--output-dir", default=str(HERE / "outputs"))
    args = parser.parse_args()

    split_sets = [set(args.train_seeds), set(args.selection_seeds), set(args.heldout_seeds)]
    if any(not values for values in split_sets):
        parser.error("train, selection, and heldout seeds must be non-empty")
    if any(split_sets[i].intersection(split_sets[j])
           for i in range(3) for j in range(i + 1, 3)):
        parser.error("train, selection, and heldout seeds must be pairwise disjoint")
    if not 1 <= args.search_dimension <= 512:
        parser.error("search-dimension must be in [1, 512]")
    if not 1 <= args.num_candidates <= args.search_dimension:
        parser.error("num-candidates must be in [1, search-dimension]")
    if min(args.outside_weight, args.rgb_weight,
           args.background_weight, args.known_weight) < 0:
        parser.error("penalty weights must be non-negative")
    if args.alpha < 0 or args.epsilon <= 0:
        parser.error("alpha must be non-negative and epsilon positive")
    if args.response_resolution < 16 or args.resolution <= 0:
        parser.error("response-resolution must be >=16 and resolution positive")
    if args.direction_batch <= 0:
        parser.error("direction-batch must be positive")
    if 0.0 not in args.lambdas:
        parser.error("lambdas must include zero")
    return args


def refuse_nonempty_output(path: Path):
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(
            "Refusing to modify non-empty output directory: {}. "
            "Choose a new --output-dir for every run.".format(path))
    path.mkdir(parents=True, exist_ok=True)


def load_base_module():
    path = BASE_EXPERIMENT / "run.py"
    spec = importlib.util.spec_from_file_location("gdsa_exp03_nose_region", path)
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

    face = torch.exp(-0.5 * ((xx / 0.62) ** 2 + (yy / 0.78) ** 2))[None, None]
    nose = torch.exp(
        -0.5 * ((xx / 0.22) ** 2 + ((yy - 0.08) / 0.20) ** 2)
    )[None, None]
    outside = (face * (1.0 - nose)).clamp(0.0, 1.0)
    background = (1.0 - face).clamp(0.0, 1.0)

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
    low_chroma = opponent.flatten(1) / np.sqrt(opponent[0].numel())

    return {
        "nose": normalized_masked_features(edges, nose),
        "outside": normalized_masked_features(edges, outside),
        "full": normalized_masked_features(edges, face),
        "background": normalized_masked_features(edges, background),
        "dc_rgb": images.mean(dim=(-2, -1)) / np.sqrt(3.0),
        "low_luma": low_luma,
        "low_chroma": low_chroma,
    }


@torch.no_grad()
def finite_difference_channels(
        base, generator, point, directions, epsilon, resolution, direction_batch):
    names = (
        "nose", "outside", "full", "background",
        "dc_rgb", "low_luma", "low_chroma",
    )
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
            derivative = (features[name][:count] - features[name][count:]) / (
                2.0 * epsilon)
            parts[name].append(derivative.cpu().numpy().T.astype(np.float64))
    return {
        name: np.concatenate(blocks, axis=1)
        for name, blocks in parts.items()
    }


def trace_match(matrix, reference_trace):
    return matrix * (
        reference_trace / max(float(np.trace(matrix)), 1e-12))


def response_projection_gram(response, exclusion_coefficients):
    exclusion = response @ exclusion_coefficients
    gram = exclusion.T @ exclusion
    ridge = max(float(np.trace(gram)) / max(len(gram), 1), 1e-12) * 1e-8
    cross = exclusion.T @ response
    return cross.T @ np.linalg.solve(
        gram + ridge * np.eye(len(gram)), cross)


def unit_columns(matrix):
    return matrix / np.maximum(
        np.linalg.norm(matrix, axis=0, keepdims=True), 1e-12)


def image_filename(split, seed, branch, candidate, value):
    return (
        "{}_seed_{:05d}_{}_candidate_{:02d}_lambda_{:+g}.png".format(
            split, seed, branch, candidate, value)
        .replace("+", "p").replace("-", "m")
    )


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_split(
        base, generator, points, seeds, split, candidates, known_w, eye_q,
        transform, args):
    metric_rows = []
    response_cache = {branch: [] for branch in BRANCHES}
    for seed, point in zip(seeds, points):
        all_q = np.column_stack([candidates[branch] for branch in BRANCHES])
        local = np.column_stack([
            base.inverse_chart_tangent(point, all_q[:, index], transform, args.alpha)
            for index in range(all_q.shape[1])
        ])
        local = unit_columns(local)
        response = finite_difference_channels(
            base, generator, point, local, args.epsilon,
            args.response_resolution, args.direction_batch)

        exclusions = [known_w]
        labels = [name for name, _ in KNOWN_SEMANTICS]
        if eye_q is not None:
            eye_tangent = base.inverse_chart_tangent(
                point, eye_q, transform, args.alpha)
            exclusions.append(eye_tangent[:, None])
            labels.append("eye_candidate_00")
        exclusion_directions = unit_columns(np.column_stack(exclusions))
        exclusion_response = finite_difference_channels(
            base, generator, point, exclusion_directions, args.epsilon,
            args.response_resolution, args.direction_batch)["full"]
        exclusion_response = unit_columns(exclusion_response)

        offset = 0
        for branch in BRANCHES:
            count = candidates[branch].shape[1]
            nose = response["nose"][:, offset:offset + count]
            outside = response["outside"][:, offset:offset + count]
            full = response["full"][:, offset:offset + count]
            response_cache[branch].append(unit_columns(nose))
            full_unit = unit_columns(full)
            leakage = np.abs(full_unit.T @ exclusion_response)
            for candidate in range(count):
                nose_norm = float(np.linalg.norm(nose[:, candidate]))
                outside_norm = float(np.linalg.norm(outside[:, candidate]))
                row = {
                    "split": split,
                    "seed": seed,
                    "branch": branch,
                    "candidate": candidate,
                    "nose_response_norm": nose_norm,
                    "outside_response_norm": outside_norm,
                    "nose_to_outside_ratio": nose_norm / max(outside_norm, 1e-12),
                    "max_known_or_eye_response_cosine": float(
                        np.max(leakage[candidate])),
                }
                for label_index, label in enumerate(labels):
                    row["response_cosine_{}".format(label)] = float(
                        leakage[candidate, label_index])
                metric_rows.append(row)
            offset += count

    consistency_rows = []
    for branch in BRANCHES:
        stack = response_cache[branch]
        reference = unit_columns(sum(stack))
        for candidate in range(candidates[branch].shape[1]):
            signed = [float(matrix[:, candidate] @ reference[:, candidate])
                      for matrix in stack]
            consistency_rows.append({
                "split": split,
                "branch": branch,
                "candidate": candidate,
                "mean_response_pattern_cosine": float(np.mean(signed)),
                "min_response_pattern_cosine": float(np.min(signed)),
                "polarity_consistency_fraction": float(np.mean(
                    np.asarray(signed) >= 0.0)),
            })
    return metric_rows, consistency_rows


def render_split(base, generator, points, seeds, split, candidates, transform, args, output):
    manifest = []
    for branch in BRANCHES:
        branch_dir = output / split / branch
        image_dir = branch_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        for seed, point in zip(seeds, points):
            h0 = base.chart_forward(point, transform, args.alpha)
            grid_rows = []
            for candidate in range(candidates[branch].shape[1]):
                q = candidates[branch][:, candidate].copy()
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
                    filename = image_filename(
                        split, seed, branch, candidate, value)
                    base.Image.fromarray(image).save(image_dir / filename)
                    manifest.append({
                        "split": split,
                        "seed": seed,
                        "branch": branch,
                        "candidate": candidate,
                        "lambda": value,
                        "image": str(Path(split) / branch / "images" / filename),
                    })
                grid_rows.append(("candidate_{:02d}".format(candidate), images))
            base.make_grid(
                grid_rows,
                args.lambdas,
                branch_dir / "{}_seed_{:05d}_candidates.png".format(split, seed),
                "Experiment 09 {} / {} seed {}".format(branch, split, seed),
            )
            print("rendered {} {} seed {}".format(split, branch, seed), flush=True)
    return manifest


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
    refuse_nonempty_output(output)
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
    search_w, _ = np.linalg.qr(ranked[:args.search_dimension].T)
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
    search_dimension = search_h.shape[1]

    channel_names = (
        "nose", "outside", "full", "background",
        "dc_rgb", "low_luma", "low_chroma",
    )
    grams = {
        name: np.zeros((search_dimension, search_dimension), dtype=np.float64)
        for name in channel_names
    }
    known_gram = np.zeros((search_dimension, search_dimension), dtype=np.float64)
    nose_sum = None
    train_nose_responses = []
    for anchor_index, point in enumerate(train_points):
        local_search = np.column_stack([
            base.inverse_chart_tangent(
                point, search_h[:, j], transform, args.alpha)
            for j in range(search_dimension)
        ])
        responses = finite_difference_channels(
            base, generator, point, local_search, args.epsilon,
            args.response_resolution, args.direction_batch)
        train_nose_responses.append(responses["nose"])
        if nose_sum is None:
            nose_sum = np.zeros_like(responses["nose"])
        nose_sum += responses["nose"]
        for name in channel_names:
            grams[name] += responses[name].T @ responses[name]

        exclusions = [known_w]
        if eye_q is not None:
            exclusions.append(base.inverse_chart_tangent(
                point, eye_q, transform, args.alpha)[:, None])
        exclusion_directions = np.column_stack(exclusions)
        exclusion_coefficients = np.linalg.lstsq(
            local_search, exclusion_directions, rcond=None)[0]
        known_gram += response_projection_gram(
            responses["full"], exclusion_coefficients)
        print(
            "training anchor {} seed {} ready".format(
                anchor_index, args.train_seeds[anchor_index]),
            flush=True,
        )

    train_count = len(train_points)
    for name in channel_names:
        grams[name] /= train_count
    known_gram /= train_count
    mean_nose = nose_sum / train_count
    coherence = mean_nose.T @ mean_nose
    reference_trace = max(float(np.trace(grams["nose"])), 1e-12)

    common_penalty = args.outside_weight * trace_match(
        grams["outside"], reference_trace)
    common_penalty += args.background_weight * trace_match(
        grams["background"], reference_trace)
    common_penalty += args.rgb_weight * (
        2.0 * trace_match(grams["dc_rgb"], reference_trace)
        + trace_match(grams["low_luma"], reference_trace)
        + 0.5 * trace_match(grams["low_chroma"], reference_trace)
    )
    common_penalty += args.known_weight * trace_match(
        known_gram, reference_trace)

    numerators = {
        "resefa_energy": grams["nose"],
        "gdsa_coherence": coherence,
    }
    denominators = {
        "resefa_energy": common_penalty,
        "gdsa_coherence": grams["nose"] + common_penalty,
    }
    candidates = {}
    discovery_rows = []
    for branch in BRANCHES:
        denominator = denominators[branch]
        ridge = max(float(np.trace(denominator)) / search_dimension, 1e-12) * 1e-4
        inverse_sqrt = base.inverse_sqrt_spd(
            denominator + ridge * np.eye(search_dimension))
        operator = inverse_sqrt @ numerators[branch] @ inverse_sqrt
        operator = (operator + operator.T) / 2.0
        scores, vectors = np.linalg.eigh(operator)
        indices = np.argsort(scores)[::-1][:args.num_candidates]
        coefficients = inverse_sqrt @ vectors[:, indices]

        branch_candidates = []
        for candidate, coefficient in enumerate(coefficients.T):
            q = search_h @ coefficient
            norms = [np.linalg.norm(base.inverse_chart_tangent(
                point, q, transform, args.alpha)) for point in train_points]
            q /= max(float(np.mean(norms)), 1e-12)
            # The sign is fixed using training responses only.
            response_vectors = [matrix @ coefficient for matrix in train_nose_responses]
            mean_response = sum(response_vectors) / len(response_vectors)
            if float(response_vectors[0] @ mean_response) < 0.0:
                q = -q
            branch_candidates.append(q)
            discovery_rows.append({
                "branch": branch,
                "candidate": candidate,
                "generalized_eigenvalue": float(scores[indices[candidate]]),
                "mean_train_tangent_norm_before_scaling": float(np.mean(norms)),
            })
        candidates[branch] = np.column_stack(branch_candidates)

    selection_points = base.sample_w(
        generator, args.selection_seeds, args.trunc_psi, args.trunc_layers)
    heldout_points = base.sample_w(
        generator, args.heldout_seeds, args.trunc_psi, args.trunc_layers)
    metric_rows = []
    consistency_rows = []
    for split, points, seeds in (
        ("selection", selection_points, args.selection_seeds),
        ("heldout", heldout_points, args.heldout_seeds),
    ):
        rows, consistency = evaluate_split(
            base, generator, points, seeds, split, candidates, known_w, eye_q,
            transform, args)
        metric_rows.extend(rows)
        consistency_rows.extend(consistency)

    manifest_rows = []
    manifest_rows.extend(render_split(
        base, generator, selection_points, args.selection_seeds,
        "selection", candidates, transform, args, output))
    manifest_rows.extend(render_split(
        base, generator, heldout_points, args.heldout_seeds,
        "heldout", candidates, transform, args, output))

    np.savez_compressed(
        output / "nose_region_directions.npz",
        **candidates,
        search_h=search_h,
        train_points=train_points,
        selection_points=selection_points,
        heldout_points=heldout_points,
        alpha=np.asarray(args.alpha),
    )
    save_csv(output / "discovery_scores.csv", discovery_rows)
    save_csv(output / "per_seed_metrics.csv", metric_rows)
    save_csv(output / "response_consistency.csv", consistency_rows)
    save_csv(output / "image_manifest.csv", manifest_rows)

    config = {
        "experiment": "09_nose_region_semantic_discovery",
        "model": args.model,
        "paper_inspiration": "ReSeFa / Region-Based Semantic Factorization in GANs",
        "framework": "Legendre Hilbert + sinh chart + transported generator response",
        "branches": list(BRANCHES),
        "search_dimension": search_dimension,
        "train_seeds": args.train_seeds,
        "selection_seeds": args.selection_seeds,
        "heldout_seeds": args.heldout_seeds,
        "split_policy": "heldout is evaluation-only and never used for fitting, ordering, sign, or tuning",
        "num_candidates_per_branch": args.num_candidates,
        "roi": {
            "type": "fixed_soft_ellipse_on_aligned_ffhq",
            "center_normalized_xy": [0.0, 0.08],
            "sigma_normalized_xy": [0.22, 0.20],
        },
        "penalty_weights": {
            "outside": args.outside_weight,
            "rgb": args.rgb_weight,
            "background": args.background_weight,
            "known_and_eye": args.known_weight,
        },
        "known_semantics": [name for name, _ in KNOWN_SEMANTICS],
        "known_ranks": [rank for _, rank in KNOWN_SEMANTICS],
        "eye_candidate_00_penalized": eye_q is not None,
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
        "grid_count": len(BRANCHES) * (
            len(args.selection_seeds) + len(args.heldout_seeds)),
        "interpretation_boundary": (
            "All candidates remain anonymous. ROI locality is not proof of a nose-size "
            "or nose-shape semantic; landmark and nuisance validation is required."
        ),
        "immutability": "program refuses non-empty output directories",
    }
    (output / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Saved Experiment 09 to {}".format(output), flush=True)


if __name__ == "__main__":
    main()

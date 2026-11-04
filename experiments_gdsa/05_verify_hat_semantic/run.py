"""Search for a localized headwear direction and verify it on held-out faces."""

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
DEFAULT_ANCHOR_SEEDS = [131, 331, 211]
DEFAULT_HELDOUT_SEEDS = [149, 167, 191, 233, 257, 281, 349, 367, 389, 419]
DEFAULT_LAMBDAS = [-8, -6, -4, -2, 0, 2, 4, 6, 8]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="e4e_ffhq_encode")
    parser.add_argument(
        "--anchor-seeds", type=int, nargs="+", default=DEFAULT_ANCHOR_SEEDS)
    parser.add_argument(
        "--heldout-seeds", type=int, nargs="+", default=DEFAULT_HELDOUT_SEEDS)
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--response-resolution", type=int, default=64)
    parser.add_argument("--direction-batch", type=int, default=2)
    parser.add_argument("--face-protection-weight", type=float, default=6.0)
    parser.add_argument("--background-protection-weight", type=float, default=2.0)
    parser.add_argument("--nuisance-weight", type=float, default=3.0)
    parser.add_argument(
        "--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    parser.add_argument("--trunc-psi", type=float, default=0.7)
    parser.add_argument("--trunc-layers", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--output-dir", default=str(HERE / "outputs"))
    args = parser.parse_args()
    if not args.anchor_seeds or not args.heldout_seeds:
        parser.error("anchor-seeds and heldout-seeds must be non-empty")
    if set(args.anchor_seeds).intersection(args.heldout_seeds):
        parser.error("anchor and heldout seeds must be disjoint")
    if args.num_candidates <= 0 or args.num_candidates > 512:
        parser.error("num-candidates must be in [1, 512]")
    if args.response_resolution < 16 or args.resolution <= 0:
        parser.error("response-resolution must be >=16 and resolution positive")
    if args.epsilon <= 0 or args.alpha < 0:
        parser.error("epsilon must be positive and alpha non-negative")
    if min(args.face_protection_weight,
           args.background_protection_weight, args.nuisance_weight) < 0:
        parser.error("penalty weights must be non-negative")
    if 0.0 not in args.lambdas:
        parser.error("lambdas must include zero")
    return args


def load_base_module():
    path = BASE_EXPERIMENT / "run.py"
    spec = importlib.util.spec_from_file_location("gdsa_exp03_hat_base", path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load base experiment module: {}".format(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_region_masks(resolution, device, dtype):
    axis = torch.linspace(-1.0, 1.0, resolution, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")

    # FFHQ-aligned headwear prior. The soft upper cutoff includes crowns and
    # brims while excluding most eyes, nose, and mouth response.
    upper_gate = torch.sigmoid((-0.18 - yy) * 22.0)
    target = torch.exp(-0.5 * ((xx / 0.82) ** 2 + ((yy + 0.68) / 0.34) ** 2))
    target = (target * upper_gate).clamp(0.0, 1.0)

    lower_gate = torch.sigmoid((yy + 0.34) * 20.0)
    face = torch.exp(-0.5 * ((xx / 0.53) ** 2 + ((yy - 0.03) / 0.63) ** 2))
    face = (face * lower_gate * (1.0 - target)).clamp(0.0, 1.0)

    occupied = torch.maximum(target, face)
    background = (1.0 - occupied).clamp(0.0, 1.0)
    return {
        "target": target[None, None],
        "face": face[None, None],
        "background": background[None, None],
    }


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
    gradient_x = functional.conv2d(gray, sobel_x, padding=1)
    gradient_y = functional.conv2d(gray, sobel_y, padding=1)
    high_pass = gray - functional.avg_pool2d(gray, 5, stride=1, padding=2)
    return torch.cat([gradient_x, gradient_y, high_pass], dim=1)


def masked_edge_features(edges, mask):
    weighted = edges * mask
    scale = torch.sqrt(torch.clamp(mask.square().sum() * edges.shape[1], min=1.0))
    return weighted.flatten(1) / scale


def regional_features(images, masks):
    edges = edge_tensor(images)
    lowfreq = functional.adaptive_avg_pool2d(images, (8, 8))
    return {
        "target": masked_edge_features(edges, masks["target"]),
        "face": masked_edge_features(edges, masks["face"]),
        "background": masked_edge_features(edges, masks["background"]),
        "nuisance": lowfreq.flatten(1) / np.sqrt(lowfreq[0].numel()),
    }


@torch.no_grad()
def finite_difference_regions(
        base, generator, point, directions, epsilon, resolution, direction_batch):
    matrices = {name: [] for name in ("target", "face", "background", "nuisance")}
    device = next(generator.parameters()).device
    masks = build_region_masks(resolution, device, torch.float32)
    for start in range(0, directions.shape[1], direction_batch):
        block = directions[:, start:start + direction_batch].T
        plus = point[None, :] + epsilon * block
        minus = point[None, :] - epsilon * block
        paired = np.concatenate([plus, minus], axis=0)
        features = regional_features(
            base.synthesize(generator, paired, resolution), masks)
        count = len(block)
        for name, values in features.items():
            derivative = (values[:count] - values[count:]) / (2.0 * epsilon)
            matrices[name].append(
                derivative.cpu().numpy().T.astype(np.float64))
    return {name: np.concatenate(parts, axis=1)
            for name, parts in matrices.items()}


def trace_match(matrix, reference_trace):
    trace = max(float(np.trace(matrix)), 1e-12)
    return matrix * (reference_trace / trace)


def candidate_filename(seed, candidate, value, split):
    return (
        "{}_seed_{:03d}_candidate_{:02d}_lambda_{:+g}.png".format(
            split, seed, candidate, value)
        .replace("+", "p")
        .replace("-", "m")
    )


def save_mask_preview(base, output, resolution=256):
    masks = build_region_masks(resolution, torch.device("cpu"), torch.float32)
    red = masks["target"][0, 0]
    green = masks["face"][0, 0]
    blue = masks["background"][0, 0]
    image = torch.stack([red, green, blue], dim=-1).mul(255).byte().numpy()
    base.Image.fromarray(image).save(output / "region_masks_rgb.png")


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
    if dimension != 512:
        raise ValueError("Expected 512-dimensional W space, got {}".format(dimension))
    transform = base.build_legendre_transform(dimension)
    layers, boundaries, eigenvalues = factorize_weight(generator, "all")
    order = np.argsort(np.real(eigenvalues))[::-1]
    ranked = np.real(boundaries)[order].astype(np.float64)
    ranked /= np.maximum(np.linalg.norm(ranked, axis=1, keepdims=True), 1e-12)
    search_w, _ = np.linalg.qr(ranked.T)

    anchor_points = base.sample_w(
        generator, args.anchor_seeds, args.trunc_psi, args.trunc_layers)
    mean_point = anchor_points.mean(axis=0)
    mean_scales = (
        np.ones(dimension) if args.alpha == 0.0
        else np.cosh(args.alpha * (transform @ mean_point))
    )
    search_h, _ = np.linalg.qr(mean_scales[:, None] * transform @ search_w)

    target_sum = None
    grams = {name: np.zeros((dimension, dimension), dtype=np.float64)
             for name in ("target", "face", "background", "nuisance")}
    for anchor_index, point in enumerate(anchor_points):
        local_search = np.column_stack([
            base.inverse_chart_tangent(
                point, search_h[:, j], transform, args.alpha)
            for j in range(dimension)
        ])
        responses = finite_difference_regions(
            base, generator, point, local_search, args.epsilon,
            args.response_resolution, args.direction_batch)
        if target_sum is None:
            target_sum = np.zeros_like(responses["target"])
        target_sum += responses["target"]
        for name, matrix in responses.items():
            grams[name] += matrix.T @ matrix
        print(
            "anchor {} seed {} ready".format(
                anchor_index, args.anchor_seeds[anchor_index]),
            flush=True,
        )

    anchor_count = len(anchor_points)
    for name in grams:
        grams[name] /= anchor_count
    mean_target = target_sum / anchor_count
    coherence = mean_target.T @ mean_target
    reference_trace = max(float(np.trace(grams["target"])), 1e-12)
    denominator = grams["target"].copy()
    denominator += args.face_protection_weight * trace_match(
        grams["face"], reference_trace)
    denominator += args.background_protection_weight * trace_match(
        grams["background"], reference_trace)
    denominator += args.nuisance_weight * trace_match(
        grams["nuisance"], reference_trace)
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
        norms = [
            np.linalg.norm(base.inverse_chart_tangent(
                point, q, transform, args.alpha))
            for point in anchor_points
        ]
        q /= max(float(np.mean(norms)), 1e-12)
        candidate_q.append(q)
    candidate_q = np.column_stack(candidate_q)

    known_w = ranked[[rank for _, rank in KNOWN_SEMANTICS]].T
    eye_q = None
    if EYE_SOURCE.is_file():
        with np.load(EYE_SOURCE, allow_pickle=False) as archive:
            source_alpha = float(np.asarray(archive["alpha"]).reshape(()))
            if np.isclose(source_alpha, args.alpha):
                eye_q = np.asarray(
                    archive["candidate_q"][:, 0], dtype=np.float64).copy()
    metric_rows = []
    for candidate in range(args.num_candidates):
        coefficient = coefficients[:, candidate]
        target_energy = float(coefficient @ grams["target"] @ coefficient)
        face_energy = float(coefficient @ grams["face"] @ coefficient)
        background_energy = float(
            coefficient @ grams["background"] @ coefficient)
        nuisance_energy = float(
            coefficient @ grams["nuisance"] @ coefficient)
        local_known_cosines = []
        for point in anchor_points:
            tangent = base.inverse_chart_tangent(
                point, candidate_q[:, candidate], transform, args.alpha)
            tangent /= max(np.linalg.norm(tangent), 1e-12)
            local_known_cosines.append(float(np.max(np.abs(known_w.T @ tangent))))
        metric_rows.append({
            "candidate": candidate,
            "coherence_score": float(scores[candidate]),
            "anchor_target_energy": target_energy,
            "anchor_face_to_target_energy": face_energy / max(target_energy, 1e-12),
            "anchor_background_to_target_energy": (
                background_energy / max(target_energy, 1e-12)),
            "anchor_nuisance_to_target_energy": (
                nuisance_energy / max(target_energy, 1e-12)),
            "anchor_max_abs_latent_cosine_with_known_mean": (
                float(np.mean(local_known_cosines))),
        })

    heldout_points = base.sample_w(
        generator, args.heldout_seeds, args.trunc_psi, args.trunc_layers)
    all_points = [("anchor", seed, point) for seed, point in zip(
        args.anchor_seeds, anchor_points)]
    all_points += [("heldout", seed, point) for seed, point in zip(
        args.heldout_seeds, heldout_points)]
    heldout_region_ratios = [[] for _ in range(args.num_candidates)]
    heldout_known_leakage = [[] for _ in range(args.num_candidates)]
    heldout_eye_leakage = [[] for _ in range(args.num_candidates)]
    manifest_rows = []
    for split, seed, point in all_points:
        h0 = base.chart_forward(point, transform, args.alpha)
        local_directions = np.column_stack([
            base.inverse_chart_tangent(
                point, candidate_q[:, j], transform, args.alpha)
            for j in range(args.num_candidates)
        ])
        local_directions /= np.maximum(
            np.linalg.norm(local_directions, axis=0, keepdims=True), 1e-12)
        if split == "heldout":
            region_response = finite_difference_regions(
                base, generator, point, local_directions, args.epsilon,
                args.response_resolution, args.direction_batch)
            candidate_face_response = base.finite_difference_matrix(
                generator, point, local_directions, args.epsilon,
                args.response_resolution, args.direction_batch, "face_edges")
            known_face_response = base.finite_difference_matrix(
                generator, point, known_w, args.epsilon,
                args.response_resolution, args.direction_batch, "face_edges")
            candidate_face_response /= np.maximum(
                np.linalg.norm(candidate_face_response, axis=0, keepdims=True), 1e-12)
            known_face_response /= np.maximum(
                np.linalg.norm(known_face_response, axis=0, keepdims=True), 1e-12)
            leakage = np.abs(candidate_face_response.T @ known_face_response)
            eye_leakage = None
            if eye_q is not None:
                eye_tangent = base.inverse_chart_tangent(
                    point, eye_q, transform, args.alpha)
                eye_tangent /= max(np.linalg.norm(eye_tangent), 1e-12)
                eye_response = base.finite_difference_matrix(
                    generator, point, eye_tangent[:, None], args.epsilon,
                    args.response_resolution, 1, "face_edges")[:, 0]
                eye_response /= max(np.linalg.norm(eye_response), 1e-12)
                eye_leakage = np.abs(candidate_face_response.T @ eye_response)
            for candidate in range(args.num_candidates):
                target_norm = np.linalg.norm(region_response["target"][:, candidate])
                protected_norm = (
                    np.linalg.norm(region_response["face"][:, candidate])
                    + np.linalg.norm(region_response["background"][:, candidate])
                )
                heldout_region_ratios[candidate].append(
                    float(target_norm / max(protected_norm, 1e-12)))
                heldout_known_leakage[candidate].append(
                    float(np.max(leakage[candidate])))
                if eye_leakage is not None:
                    heldout_eye_leakage[candidate].append(
                        float(eye_leakage[candidate]))

        grid_rows = []
        for candidate in range(args.num_candidates):
            q = candidate_q[:, candidate].copy()
            q /= max(np.linalg.norm(base.inverse_chart_tangent(
                point, q, transform, args.alpha)), 1e-12)
            images = []
            for value in args.lambdas:
                edited = base.chart_inverse(
                    h0 + float(value) * q, transform, args.alpha)
                image = base.decode_uint8(
                    generator, edited, resolution=args.resolution)
                images.append(image)
                filename = candidate_filename(seed, candidate, value, split)
                base.Image.fromarray(image).save(image_dir / filename)
                manifest_rows.append({
                    "split": split,
                    "seed": seed,
                    "candidate": candidate,
                    "lambda": value,
                    "image": str(Path("images") / filename),
                })
            grid_rows.append(("candidate_{:02d}".format(candidate), images))
        base.make_grid(
            grid_rows,
            args.lambdas,
            output / "{}_seed_{:03d}_candidates.png".format(split, seed),
            "Hat-localized candidates / {} seed {}".format(split, seed),
        )
        print("rendered {} seed {}".format(split, seed), flush=True)

    for candidate in range(args.num_candidates):
        metric_rows[candidate]["heldout_target_to_protected_norm_mean"] = float(
            np.mean(heldout_region_ratios[candidate]))
        metric_rows[candidate]["heldout_target_to_protected_norm_min"] = float(
            np.min(heldout_region_ratios[candidate]))
        metric_rows[candidate]["heldout_known_response_leakage_mean"] = float(
            np.mean(heldout_known_leakage[candidate]))
        metric_rows[candidate]["heldout_known_response_leakage_max"] = float(
            np.max(heldout_known_leakage[candidate]))
        metric_rows[candidate]["heldout_eye_response_leakage_mean"] = (
            float(np.mean(heldout_eye_leakage[candidate]))
            if heldout_eye_leakage[candidate] else float("nan")
        )
        metric_rows[candidate]["heldout_eye_response_leakage_max"] = (
            float(np.max(heldout_eye_leakage[candidate]))
            if heldout_eye_leakage[candidate] else float("nan")
        )

    with (output / "candidate_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    with (output / "image_manifest.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    np.savez_compressed(
        output / "hat_candidate_directions.npz",
        candidate_q=candidate_q,
        coefficients=coefficients,
        coherence_scores=scores,
        search_h=search_h,
        anchor_points=anchor_points,
        heldout_points=heldout_points,
        alpha=np.asarray(args.alpha),
    )
    save_mask_preview(base, output)
    config = {
        "experiment": "05_verify_hat_semantic",
        "hypothesis": "a localized headwear factor is distributed across entangled latent directions",
        "model": args.model,
        "semantic_label_used_for_optimization": False,
        "face_parser_available": False,
        "target_region": "soft FFHQ-aligned upper-head ROI",
        "search_ranks": [0, 511],
        "search_dimension": dimension,
        "known_ranks_retained": [rank for _, rank in KNOWN_SEMANTICS],
        "known_semantics_for_leakage_only": [name for name, _ in KNOWN_SEMANTICS],
        "eye_discovery_direction_for_leakage_only": (
            str(EYE_SOURCE) if eye_q is not None else None),
        "anchor_seeds": args.anchor_seeds,
        "heldout_seeds": args.heldout_seeds,
        "num_candidates": args.num_candidates,
        "alpha": args.alpha,
        "epsilon": args.epsilon,
        "response_resolution": args.response_resolution,
        "direction_batch": args.direction_batch,
        "face_protection_weight": args.face_protection_weight,
        "background_protection_weight": args.background_protection_weight,
        "nuisance_weight": args.nuisance_weight,
        "lambdas": args.lambdas,
        "trunc_psi": args.trunc_psi,
        "trunc_layers": args.trunc_layers,
        "resolution": args.resolution,
        "random_seed": args.seed,
        "factorization_layers": [int(x) for x in layers],
        "individual_image_count": len(manifest_rows),
        "grid_count": len(all_points),
        "interpretation_boundary": (
            "ROI localization alone cannot distinguish hats from hair or head "
            "shape. A candidate is a verified hat semantic only if held-out "
            "visual review shows consistent hat appearance/disappearance while "
            "face identity, known semantics, background, and lighting remain stable."
        ),
    }
    (output / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Saved hat semantic verification to {}".format(output), flush=True)


if __name__ == "__main__":
    main()

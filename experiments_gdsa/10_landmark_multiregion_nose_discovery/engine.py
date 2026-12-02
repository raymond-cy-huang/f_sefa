"""Reusable landmark-aligned regional semantic discovery engine."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import dlib
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE_EXPERIMENT = ROOT / "experiments_gdsa" / "03_unknown_semantic_discovery"
EYE_SOURCE = BASE_EXPERIMENT / "outputs_structural_penalty" / "discovered_hilbert_directions.npz"
LANDMARK_MODEL = Path(
    "/home/rz/raymond_project/pixel2style2pixel/pretrained_models/"
    "shape_predictor_68_face_landmarks.dat"
)
KNOWN_SEMANTICS = (
    ("gender", 1), ("age", 3), ("pose", 7),
    ("glasses", 10), ("smile", 18),
)
DEFAULT_TRAIN_SEEDS = [11, 29, 47, 71, 89, 107]
DEFAULT_SELECTION_SEEDS = [131, 149, 167, 191]
DEFAULT_HELDOUT_SEEDS = [211, 233, 257, 281, 307, 331, 349, 389]
DEFAULT_LAMBDAS = [-8, -4, 0, 4, 8]
BRANCHES = ("regional_energy", "cross_identity_coherence")
REGION_INDICES = {
    "nose": tuple(range(27, 36)),
    "mouth": tuple(range(48, 68)),
    "eyes": tuple(range(36, 48)),
    "eyebrows": tuple(range(17, 27)),
}
REGION_EXPANSION = {
    "nose": (1.25, 1.20),
    "mouth": (1.18, 1.25),
    "eyes": (1.18, 1.45),
    "eyebrows": (1.15, 1.55),
}


def parse_args(default_experiment, default_target, default_output):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-name", default=default_experiment)
    parser.add_argument("--target-region", choices=sorted(REGION_INDICES), default=default_target)
    parser.add_argument("--model", default="e4e_ffhq_encode")
    parser.add_argument("--train-seeds", type=int, nargs="+", default=DEFAULT_TRAIN_SEEDS)
    parser.add_argument("--selection-seeds", type=int, nargs="+", default=DEFAULT_SELECTION_SEEDS)
    parser.add_argument("--heldout-seeds", type=int, nargs="+", default=DEFAULT_HELDOUT_SEEDS)
    parser.add_argument("--search-dimension", type=int, default=512)
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--outside-weight", type=float, default=2.0)
    parser.add_argument("--explicit-nuisance-weight", type=float, default=4.0)
    parser.add_argument("--rgb-weight", type=float, default=2.0)
    parser.add_argument("--background-weight", type=float, default=2.0)
    parser.add_argument("--known-weight", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--response-resolution", type=int, default=64)
    parser.add_argument("--direction-batch", type=int, default=2)
    parser.add_argument("--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    parser.add_argument("--trunc-psi", type=float, default=0.7)
    parser.add_argument("--trunc-layers", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--landmark-model", default=str(LANDMARK_MODEL))
    parser.add_argument("--output-dir", default=str(default_output))
    args = parser.parse_args()
    sets = [set(args.train_seeds), set(args.selection_seeds), set(args.heldout_seeds)]
    if any(not values for values in sets):
        parser.error("all three splits must be non-empty")
    if any(sets[i].intersection(sets[j]) for i in range(3) for j in range(i + 1, 3)):
        parser.error("splits must be pairwise disjoint")
    if not 1 <= args.search_dimension <= 512:
        parser.error("search-dimension must be in [1, 512]")
    if not 1 <= args.num_candidates <= args.search_dimension:
        parser.error("num-candidates must be in [1, search-dimension]")
    if min(args.outside_weight, args.explicit_nuisance_weight, args.rgb_weight,
           args.background_weight, args.known_weight) < 0:
        parser.error("weights must be non-negative")
    if args.alpha < 0 or args.epsilon <= 0 or args.direction_batch <= 0:
        parser.error("invalid alpha, epsilon, or batch")
    if 0.0 not in args.lambdas:
        parser.error("lambdas must include zero")
    return args


def refuse_nonempty_output(path):
    if path.exists() and any(path.iterdir()):
        raise FileExistsError("Refusing non-empty output directory: {}".format(path))
    path.mkdir(parents=True, exist_ok=True)


def load_base_module():
    path = BASE_EXPERIMENT / "run.py"
    spec = importlib.util.spec_from_file_location("gdsa_exp03_landmark_regions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def edge_tensor(images):
    gray = 0.2989 * images[:, 0:1] + 0.5870 * images[:, 1:2] + 0.1140 * images[:, 2:3]
    sx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=gray.device, dtype=gray.dtype)[None, None] / 8.0
    sy = sx.transpose(-1, -2)
    return torch.cat([
        functional.conv2d(gray, sx, padding=1),
        functional.conv2d(gray, sy, padding=1),
        gray - functional.avg_pool2d(gray, 5, stride=1, padding=2),
    ], dim=1)


def masked_features(tensor, mask):
    scale = torch.sqrt(torch.clamp(mask.square().sum() * tensor.shape[1], min=1.0))
    return (tensor * mask).flatten(1) / scale


def detect_landmarks(image, detector, predictor):
    detections = detector(image, 1)
    if not detections:
        raise RuntimeError("no face detected")
    rect = max(detections, key=lambda item: item.width() * item.height())
    shape = predictor(image, rect)
    return np.asarray([(shape.part(i).x, shape.part(i).y) for i in range(68)], dtype=np.float64)


def fallback_landmarks(size):
    # Used only when detection fails; coordinates approximate aligned FFHQ.
    template = np.zeros((68, 2), dtype=np.float64)
    center = size / 2.0
    template[:, 0] = center
    template[:, 1] = center
    groups = {
        range(17, 27): (-0.23, -0.20, 0.23, -0.20),
        range(27, 36): (-0.09, -0.06, 0.09, 0.18),
        range(36, 48): (-0.25, -0.11, 0.25, -0.06),
        range(48, 68): (-0.20, 0.24, 0.20, 0.38),
    }
    for indices, (x0, y0, x1, y1) in groups.items():
        values = list(indices)
        template[values, 0] = np.linspace(x0, x1, len(values)) * size + center
        template[values, 1] = np.linspace(y0, y1, len(values)) * size + center
    return template


def ellipse_mask(points, resolution, source_size, expansion):
    scaled = points * (resolution / float(source_size))
    low = scaled.min(axis=0)
    high = scaled.max(axis=0)
    center = 0.5 * (low + high)
    half = np.maximum(0.5 * (high - low), np.asarray([2.0, 2.0]))
    half *= np.asarray(expansion)
    yy, xx = np.mgrid[0:resolution, 0:resolution]
    dist = ((xx - center[0]) / half[0]) ** 2 + ((yy - center[1]) / half[1]) ** 2
    return np.exp(-0.5 * dist).astype(np.float32)


def build_masks(image, resolution, target_region, detector, predictor):
    source_size = image.shape[0]
    try:
        landmarks = detect_landmarks(image, detector, predictor)
        status = "detected"
    except Exception as error:
        landmarks = fallback_landmarks(source_size)
        status = "fallback:{}".format(type(error).__name__)
    region_masks = {}
    for region, indices in REGION_INDICES.items():
        region_masks[region] = ellipse_mask(
            landmarks[list(indices)], resolution, source_size, REGION_EXPANSION[region])
    face_points = landmarks[:27]
    face_low, face_high = face_points.min(axis=0), face_points.max(axis=0)
    center = 0.5 * (face_low + face_high) * resolution / source_size
    half = np.maximum(0.60 * (face_high - face_low) * resolution / source_size, [8.0, 10.0])
    yy, xx = np.mgrid[0:resolution, 0:resolution]
    face = np.exp(-0.5 * (((xx - center[0]) / half[0]) ** 2 + ((yy - center[1]) / half[1]) ** 2)).astype(np.float32)
    target = region_masks[target_region]
    nuisance = np.maximum.reduce([
        mask for name, mask in region_masks.items() if name != target_region
    ])
    outside = np.clip(face * (1.0 - target), 0.0, 1.0)
    background = np.clip(1.0 - face, 0.0, 1.0)
    return {
        "target": target, "explicit_nuisance": nuisance,
        "outside": outside, "face": face, "background": background,
    }, landmarks, status


def save_overlay(image, landmarks, target_region, path):
    canvas = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    colors = {"nose": "red", "mouth": "lime", "eyes": "cyan", "eyebrows": "yellow"}
    for region, indices in REGION_INDICES.items():
        pts = landmarks[list(indices)]
        low, high = pts.min(axis=0), pts.max(axis=0)
        draw.rectangle([tuple(low), tuple(high)], outline=colors[region], width=2)
        for x, y in pts:
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=colors[region])
    pts = landmarks[list(REGION_INDICES[target_region])]
    low, high = pts.min(axis=0), pts.max(axis=0)
    draw.rectangle([tuple(low - 3), tuple(high + 3)], outline="white", width=3)
    canvas.save(path)


def response_channels(images, masks):
    edges = edge_tensor(images)
    device, dtype = images.device, images.dtype
    tensors = {name: torch.as_tensor(mask, device=device, dtype=dtype)[None, None]
               for name, mask in masks.items()}
    low_rgb = functional.adaptive_avg_pool2d(images, (8, 8))
    low_gray = 0.2989 * low_rgb[:, 0:1] + 0.5870 * low_rgb[:, 1:2] + 0.1140 * low_rgb[:, 2:3]
    low_luma = low_gray - low_gray.mean(dim=(-2, -1), keepdim=True)
    opponent = torch.stack([low_rgb[:, 0] - low_rgb[:, 1], low_rgb[:, 2] - low_rgb[:, 1]], dim=1)
    opponent -= opponent.mean(dim=(-2, -1), keepdim=True)
    return {
        "target": masked_features(edges, tensors["target"]),
        "explicit_nuisance": masked_features(edges, tensors["explicit_nuisance"]),
        "outside": masked_features(edges, tensors["outside"]),
        "full": masked_features(edges, tensors["face"]),
        "background": masked_features(edges, tensors["background"]),
        "dc_rgb": images.mean(dim=(-2, -1)) / np.sqrt(3.0),
        "low_luma": low_luma.flatten(1) / np.sqrt(low_luma[0].numel()),
        "low_chroma": opponent.flatten(1) / np.sqrt(opponent[0].numel()),
    }


@torch.no_grad()
def finite_difference_channels(base, generator, point, directions, masks, epsilon, resolution, batch):
    names = ("target", "explicit_nuisance", "outside", "full", "background", "dc_rgb", "low_luma", "low_chroma")
    parts = {name: [] for name in names}
    for start in range(0, directions.shape[1], batch):
        block = directions[:, start:start + batch].T
        paired = np.concatenate([point[None] + epsilon * block, point[None] - epsilon * block])
        features = response_channels(base.synthesize(generator, paired, resolution), masks)
        count = len(block)
        for name in names:
            derivative = (features[name][:count] - features[name][count:]) / (2.0 * epsilon)
            parts[name].append(derivative.cpu().numpy().T.astype(np.float64))
    return {name: np.concatenate(values, axis=1) for name, values in parts.items()}


def trace_match(matrix, trace):
    return matrix * (trace / max(float(np.trace(matrix)), 1e-12))


def projection_gram(response, coefficients):
    exclusion = response @ coefficients
    gram = exclusion.T @ exclusion
    ridge = max(float(np.trace(gram)) / max(len(gram), 1), 1e-12) * 1e-8
    cross = exclusion.T @ response
    return cross.T @ np.linalg.solve(gram + ridge * np.eye(len(gram)), cross)


def unit_columns(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=0, keepdims=True), 1e-12)


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def prepare_split(base, generator, seeds, args, detector, predictor, output, split):
    points = base.sample_w(generator, seeds, args.trunc_psi, args.trunc_layers)
    mask_dir = output / "mask_overlays" / split
    mask_dir.mkdir(parents=True, exist_ok=True)
    masks, records = [], []
    for seed, point in zip(seeds, points):
        image = base.decode_uint8(generator, point, resolution=256)
        mask, landmarks, status = build_masks(
            image, args.response_resolution, args.target_region, detector, predictor)
        masks.append(mask)
        save_overlay(image, landmarks, args.target_region, mask_dir / "seed_{:05d}.png".format(seed))
        records.append({"split": split, "seed": seed, "landmark_status": status,
                        "overlay": str(Path("mask_overlays") / split / "seed_{:05d}.png".format(seed))})
    return points, masks, records


def evaluate(base, generator, points, masks_list, seeds, split, candidates,
             known_w, eye_q, transform, args):
    rows, caches = [], {branch: [] for branch in BRANCHES}
    for seed, point, masks in zip(seeds, points, masks_list):
        all_q = np.column_stack([candidates[name] for name in BRANCHES])
        local = unit_columns(np.column_stack([
            base.inverse_chart_tangent(point, all_q[:, j], transform, args.alpha)
            for j in range(all_q.shape[1])]))
        response = finite_difference_channels(
            base, generator, point, local, masks, args.epsilon,
            args.response_resolution, args.direction_batch)
        exclusion = [known_w]
        labels = [name for name, _ in KNOWN_SEMANTICS]
        if eye_q is not None:
            exclusion.append(base.inverse_chart_tangent(point, eye_q, transform, args.alpha)[:, None])
            labels.append("eye_candidate_00")
        excluded_response = finite_difference_channels(
            base, generator, point, unit_columns(np.column_stack(exclusion)), masks,
            args.epsilon, args.response_resolution, args.direction_batch)["full"]
        excluded_response = unit_columns(excluded_response)
        offset = 0
        for branch in BRANCHES:
            count = candidates[branch].shape[1]
            target = response["target"][:, offset:offset + count]
            outside = response["outside"][:, offset:offset + count]
            nuisance = response["explicit_nuisance"][:, offset:offset + count]
            full = unit_columns(response["full"][:, offset:offset + count])
            leakage = np.abs(full.T @ excluded_response)
            caches[branch].append(unit_columns(target))
            for candidate in range(count):
                target_norm = float(np.linalg.norm(target[:, candidate]))
                outside_norm = float(np.linalg.norm(outside[:, candidate]))
                nuisance_norm = float(np.linalg.norm(nuisance[:, candidate]))
                row = {
                    "split": split, "seed": seed, "branch": branch, "candidate": candidate,
                    "target_response_norm": target_norm,
                    "outside_response_norm": outside_norm,
                    "explicit_nuisance_response_norm": nuisance_norm,
                    "target_to_outside_ratio": target_norm / max(outside_norm, 1e-12),
                    "target_to_explicit_nuisance_ratio": target_norm / max(nuisance_norm, 1e-12),
                    "max_known_or_eye_response_cosine": float(np.max(leakage[candidate])),
                }
                for index, label in enumerate(labels):
                    row["response_cosine_{}".format(label)] = float(leakage[candidate, index])
                rows.append(row)
            offset += count
    consistency = []
    for branch in BRANCHES:
        reference = unit_columns(sum(caches[branch]))
        for candidate in range(candidates[branch].shape[1]):
            values = [float(matrix[:, candidate] @ reference[:, candidate]) for matrix in caches[branch]]
            consistency.append({
                "split": split, "branch": branch, "candidate": candidate,
                "mean_target_pattern_cosine": float(np.mean(values)),
                "min_target_pattern_cosine": float(np.min(values)),
                "polarity_consistency_fraction": float(np.mean(np.asarray(values) >= 0.0)),
            })
    return rows, consistency


def render(base, generator, points, seeds, split, candidates, transform, args, output):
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
                q /= max(np.linalg.norm(base.inverse_chart_tangent(point, q, transform, args.alpha)), 1e-12)
                images = []
                for value in args.lambdas:
                    edited = base.chart_inverse(h0 + float(value) * q, transform, args.alpha)
                    image = base.decode_uint8(generator, edited, resolution=args.resolution)
                    images.append(image)
                    filename = "seed_{:05d}_candidate_{:02d}_lambda_{:+g}.png".format(seed, candidate, value).replace("+", "p").replace("-", "m")
                    base.Image.fromarray(image).save(image_dir / filename)
                    manifest.append({"split": split, "seed": seed, "branch": branch,
                                     "candidate": candidate, "lambda": value,
                                     "image": str(Path(split) / branch / "images" / filename)})
                grid_rows.append(("candidate_{:02d}".format(candidate), images))
            base.make_grid(grid_rows, args.lambdas,
                branch_dir / "{}_seed_{:05d}_candidates.png".format(split, seed),
                "{} / {} / seed {}".format(args.experiment_name, branch, seed))
            print("rendered {} {} {}".format(split, branch, seed), flush=True)
    return manifest


def main(default_experiment, default_target, default_output):
    args = parse_args(default_experiment, default_target, default_output)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    base = load_base_module()
    from utils import factorize_weight, get_gan_type, load_generator
    output = Path(args.output_dir).resolve()
    refuse_nonempty_output(output)
    if not Path(args.landmark_model).is_file():
        raise FileNotFoundError(args.landmark_model)
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(args.landmark_model)
    generator = load_generator(args.model).eval()
    if get_gan_type(generator) not in ("stylegan", "stylegan2", "psp_stylegan2"):
        raise ValueError("StyleGAN-family generator required")
    dimension = int(generator.w_space_dim)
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
            if np.isclose(float(np.asarray(archive["alpha"]).reshape(())), args.alpha):
                eye_q = np.asarray(archive["candidate_q"][:, 0], dtype=np.float64)

    train_points, train_masks, mask_records = prepare_split(
        base, generator, args.train_seeds, args, detector, predictor, output, "train")
    selection_points, selection_masks, selection_records = prepare_split(
        base, generator, args.selection_seeds, args, detector, predictor, output, "selection")
    heldout_points, heldout_masks, heldout_records = prepare_split(
        base, generator, args.heldout_seeds, args, detector, predictor, output, "heldout")
    mask_records.extend(selection_records); mask_records.extend(heldout_records)

    mean_point = train_points.mean(axis=0)
    scales = np.ones(dimension) if args.alpha == 0.0 else np.cosh(args.alpha * (transform @ mean_point))
    search_h, _ = np.linalg.qr(scales[:, None] * transform @ search_w)
    k = search_h.shape[1]
    names = ("target", "explicit_nuisance", "outside", "full", "background", "dc_rgb", "low_luma", "low_chroma")
    grams = {name: np.zeros((k, k), dtype=np.float64) for name in names}
    known_gram = np.zeros((k, k), dtype=np.float64)
    target_sum, train_target = None, []
    for index, (point, masks) in enumerate(zip(train_points, train_masks)):
        local = np.column_stack([base.inverse_chart_tangent(point, search_h[:, j], transform, args.alpha) for j in range(k)])
        response = finite_difference_channels(base, generator, point, local, masks,
            args.epsilon, args.response_resolution, args.direction_batch)
        train_target.append(response["target"])
        target_sum = np.zeros_like(response["target"]) if target_sum is None else target_sum
        target_sum += response["target"]
        for name in names:
            grams[name] += response[name].T @ response[name]
        exclusions = [known_w]
        if eye_q is not None:
            exclusions.append(base.inverse_chart_tangent(point, eye_q, transform, args.alpha)[:, None])
        coefficients = np.linalg.lstsq(local, np.column_stack(exclusions), rcond=None)[0]
        known_gram += projection_gram(response["full"], coefficients)
        print("training anchor {} ready".format(index), flush=True)
    count = len(train_points)
    for name in names:
        grams[name] /= count
    known_gram /= count
    mean_target = target_sum / count
    coherence = mean_target.T @ mean_target
    reference_trace = max(float(np.trace(grams["target"])), 1e-12)
    penalty = args.outside_weight * trace_match(grams["outside"], reference_trace)
    penalty += args.explicit_nuisance_weight * trace_match(grams["explicit_nuisance"], reference_trace)
    penalty += args.background_weight * trace_match(grams["background"], reference_trace)
    penalty += args.rgb_weight * (2.0 * trace_match(grams["dc_rgb"], reference_trace)
        + trace_match(grams["low_luma"], reference_trace)
        + 0.5 * trace_match(grams["low_chroma"], reference_trace))
    penalty += args.known_weight * trace_match(known_gram, reference_trace)
    numerators = {"regional_energy": grams["target"], "cross_identity_coherence": coherence}
    denominators = {"regional_energy": penalty, "cross_identity_coherence": grams["target"] + penalty}
    candidates, discovery_rows = {}, []
    for branch in BRANCHES:
        denominator = denominators[branch]
        ridge = max(float(np.trace(denominator)) / k, 1e-12) * 1e-4
        inverse = base.inverse_sqrt_spd(denominator + ridge * np.eye(k))
        operator = inverse @ numerators[branch] @ inverse
        values, vectors = np.linalg.eigh((operator + operator.T) / 2.0)
        indices = np.argsort(values)[::-1][:args.num_candidates]
        coefficients = inverse @ vectors[:, indices]
        q_list = []
        for candidate, coefficient in enumerate(coefficients.T):
            q = search_h @ coefficient
            norms = [np.linalg.norm(base.inverse_chart_tangent(point, q, transform, args.alpha)) for point in train_points]
            q /= max(float(np.mean(norms)), 1e-12)
            responses = [matrix @ coefficient for matrix in train_target]
            if float(responses[0] @ (sum(responses) / len(responses))) < 0:
                q = -q
            q_list.append(q)
            discovery_rows.append({"branch": branch, "candidate": candidate,
                                   "generalized_eigenvalue": float(values[indices[candidate]])})
        candidates[branch] = np.column_stack(q_list)

    metric_rows, consistency_rows = [], []
    for split, points, masks, seeds in (
        ("selection", selection_points, selection_masks, args.selection_seeds),
        ("heldout", heldout_points, heldout_masks, args.heldout_seeds)):
        rows, consistency = evaluate(base, generator, points, masks, seeds, split,
            candidates, known_w, eye_q, transform, args)
        metric_rows.extend(rows); consistency_rows.extend(consistency)
    manifest = render(base, generator, selection_points, args.selection_seeds,
        "selection", candidates, transform, args, output)
    manifest.extend(render(base, generator, heldout_points, args.heldout_seeds,
        "heldout", candidates, transform, args, output))
    np.savez_compressed(output / "regional_directions.npz", **candidates,
        search_h=search_h, train_points=train_points,
        selection_points=selection_points, heldout_points=heldout_points,
        alpha=np.asarray(args.alpha))
    save_csv(output / "discovery_scores.csv", discovery_rows)
    save_csv(output / "per_seed_metrics.csv", metric_rows)
    save_csv(output / "response_consistency.csv", consistency_rows)
    save_csv(output / "mask_manifest.csv", mask_records)
    save_csv(output / "image_manifest.csv", manifest)
    config = {
        "experiment": args.experiment_name, "target_region": args.target_region,
        "model": args.model, "branches": list(BRANCHES),
        "search_dimension": k, "num_candidates_per_branch": args.num_candidates,
        "train_seeds": args.train_seeds, "selection_seeds": args.selection_seeds,
        "heldout_seeds": args.heldout_seeds,
        "landmark_model": args.landmark_model,
        "mask_policy": "center-image landmarks frozen for all finite differences",
        "penalty_weights": {"outside": args.outside_weight,
            "explicit_other_regions": args.explicit_nuisance_weight,
            "rgb": args.rgb_weight, "background": args.background_weight,
            "known_and_eye": args.known_weight},
        "alpha": args.alpha, "epsilon": args.epsilon,
        "response_resolution": args.response_resolution, "lambdas": args.lambdas,
        "resolution": args.resolution, "factorization_layers": [int(x) for x in layers],
        "individual_image_count": len(manifest),
        "interpretation_boundary": "Anonymous candidates only; geometry validation is separate.",
        "immutability": "refuses non-empty output directories",
    }
    (output / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print("saved {}".format(output), flush=True)


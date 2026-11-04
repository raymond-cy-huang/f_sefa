"""Render seed-367 neighbors selected by Hilbert and tangent-field terms."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE_EXPERIMENT = ROOT / "experiments_gdsa" / "03_unknown_semantic_discovery"
SOURCE_DIR = HERE / "outputs"
OUTPUT_DIR = HERE / "outputs_hilbert_neighbors_367"
REFERENCE_SEED = 367
LAMBDAS = [-8, -6, -4, -2, 0, 2, 4, 6, 8]
METHODS = ("sefa_glasses", "candidate_04", "candidate_06", "candidate_07")
EXCLUDED_SEEDS = {
    11, 29, 47, 71, 89, 107, 131, 149, 167, 191, 211, 233, 257, 281,
    307, 331, 349, 367, 389, 419, 431, 449, 467, 487, 509, 523, 547,
    563, 587, 601, 619, 641, 659, 683, 701, 862, 1216, 2122, 2741,
    3180, 3288, 3455, 5437, 6309, 6769, 6805, 6923, 7379, 7779,
    8582, 9292, 9387, 9411, 9836, 9934,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-stop", type=int, default=20000)
    parser.add_argument("--neighbor-count", type=int, default=20)
    parser.add_argument("--mapping-batch", type=int, default=256)
    parser.add_argument("--hilbert-weight", type=float, default=0.5)
    parser.add_argument("--field-weight", type=float, default=0.5)
    parser.add_argument("--trunc-psi", type=float, default=0.7)
    parser.add_argument("--trunc-layers", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args()
    if args.pool_stop <= 0 or args.neighbor_count <= 0 or args.mapping_batch <= 0:
        parser.error("pool-stop, neighbor-count, and mapping-batch must be positive")
    if args.hilbert_weight < 0 or args.field_weight < 0:
        parser.error("term weights must be non-negative")
    if args.hilbert_weight + args.field_weight <= 0:
        parser.error("at least one term weight must be positive")
    return args


def load_base_module():
    path = BASE_EXPERIMENT / "run.py"
    spec = __import__("importlib.util").util.spec_from_file_location(
        "gdsa_exp03_hilbert_neighbor", path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load base experiment module: {}".format(path))
    module = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def percentile_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks / max(len(values) - 1, 1)


@torch.no_grad()
def select_neighbors(generator, reference_w, transform, candidate_q, alpha, args):
    device = next(generator.parameters()).device
    dtype = torch.float32
    transform_tensor = torch.as_tensor(transform, dtype=dtype, device=device)
    q_rows = torch.as_tensor(
        candidate_q.T, dtype=dtype, device=device)
    reference = torch.as_tensor(reference_w, dtype=dtype, device=device)[None]
    reference_coordinate = reference @ transform_tensor.T
    reference_h = (
        reference_coordinate if alpha == 0.0
        else torch.sinh(alpha * reference_coordinate) / alpha
    )
    reference_scales = (
        torch.ones_like(reference_coordinate)
        if alpha == 0.0 else torch.cosh(alpha * reference_coordinate)
    )
    reference_tangents = (q_rows / reference_scales) @ transform_tensor
    reference_tangents /= torch.clamp(
        torch.linalg.vector_norm(reference_tangents, dim=1, keepdim=True),
        min=1e-12,
    )

    seeds = [
        seed for seed in range(args.pool_stop)
        if seed not in EXCLUDED_SEEDS and seed != REFERENCE_SEED
    ]
    rows = []
    for start in range(0, len(seeds), args.mapping_batch):
        seed_block = seeds[start:start + args.mapping_batch]
        z = torch.cat([
            torch.randn(
                1,
                generator.z_space_dim,
                generator=torch.Generator(device=device).manual_seed(int(seed)),
                device=device,
            )
            for seed in seed_block
        ])
        w = generator.mapping(z)["w"]
        w = generator.truncation(
            w,
            trunc_psi=args.trunc_psi,
            trunc_layers=args.trunc_layers,
        )
        if w.ndim == 3:
            w = w[:, 0, :]
        coordinate = w @ transform_tensor.T
        h = coordinate if alpha == 0.0 else torch.sinh(alpha * coordinate) / alpha
        hilbert_distance = torch.linalg.vector_norm(h - reference_h, dim=1)

        scales = (
            torch.ones_like(coordinate)
            if alpha == 0.0 else torch.cosh(alpha * coordinate)
        )
        transported = (
            q_rows[None, :, :] / scales[:, None, :]
        ) @ transform_tensor
        transported /= torch.clamp(
            torch.linalg.vector_norm(transported, dim=2, keepdim=True),
            min=1e-12,
        )
        field_distance = torch.sqrt(torch.mean(torch.sum(
            (transported - reference_tangents[None, :, :]).square(),
            dim=2,
        ), dim=1))
        h_values = hilbert_distance.detach().cpu().numpy()
        f_values = field_distance.detach().cpu().numpy()
        rows.extend((seed, float(hd), float(fd)) for seed, hd, fd in zip(
            seed_block, h_values, f_values))
        if start % (args.mapping_batch * 10) == 0:
            print(
                "mapped {} / {} Hilbert candidates".format(
                    min(start + len(seed_block), len(seeds)), len(seeds)),
                flush=True,
            )

    h_rank = percentile_ranks([row[1] for row in rows])
    f_rank = percentile_ranks([row[2] for row in rows])
    weight_sum = args.hilbert_weight + args.field_weight
    combined = (
        args.hilbert_weight * h_rank + args.field_weight * f_rank
    ) / weight_sum
    ranked = [
        (seed, hd, fd, float(hr), float(fr), float(score))
        for (seed, hd, fd), hr, fr, score in zip(rows, h_rank, f_rank, combined)
    ]
    ranked.sort(key=lambda row: (row[5], row[1], row[0]))
    return ranked[:args.neighbor_count]


def image_filename(seed, method, value):
    return (
        "seed_{:05d}_{}_lambda_{:+g}.png".format(seed, method, value)
        .replace("+", "p").replace("-", "m")
    )


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    base = load_base_module()
    from utils import get_gan_type, load_generator

    source_file = SOURCE_DIR / "verified_glasses_directions.npz"
    source_config = json.loads(
        (SOURCE_DIR / "experiment_config.json").read_text(encoding="utf-8"))
    with np.load(source_file, allow_pickle=False) as archive:
        candidate_q = np.asarray(archive["candidate_q"], dtype=np.float64)
        glasses_w = np.asarray(archive["glasses_w"], dtype=np.float64)
        alpha = float(np.asarray(archive["alpha"]).reshape(()))

    generator = load_generator(source_config["model"]).eval()
    if get_gan_type(generator) not in ("stylegan", "stylegan2", "psp_stylegan2"):
        raise ValueError("Expected a StyleGAN-family generator")
    transform = base.build_legendre_transform(int(generator.w_space_dim))
    reference_w = base.sample_w(
        generator, [REFERENCE_SEED], args.trunc_psi, args.trunc_layers)[0]
    neighbors = select_neighbors(
        generator, reference_w, transform, candidate_q, alpha, args)
    seeds = [row[0] for row in neighbors]
    points = base.sample_w(
        generator, seeds, args.trunc_psi, args.trunc_layers)

    output = Path(args.output_dir).resolve()
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for rank, (selection, point) in enumerate(zip(neighbors, points), start=1):
        seed, hd, fd, hr, fr, score = selection
        h0 = base.chart_forward(point, transform, alpha)
        grid_rows = []
        for method_index, method in enumerate(METHODS):
            images = []
            for value in LAMBDAS:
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
                name = image_filename(seed, method, value)
                base.Image.fromarray(image).save(image_dir / name)
                manifest.append({
                    "neighbor_rank": rank,
                    "seed": seed,
                    "hilbert_distance": hd,
                    "tangent_field_distance": fd,
                    "combined_rank_score": score,
                    "method": method,
                    "lambda": value,
                    "image": str(Path("images") / name),
                })
            grid_rows.append((method, images))
        base.make_grid(
            grid_rows,
            LAMBDAS,
            output / "hilbert_neighbor_{:02d}_seed_{:05d}.png".format(rank, seed),
            "Seed 367 Hilbert/field neighbor {:02d} / seed {}".format(rank, seed),
        )
        print(
            "rendered Hilbert neighbor {:02d} seed {} score {:.6f}".format(
                rank, seed, score),
            flush=True,
        )

    with (output / "image_manifest.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader(); writer.writerows(manifest)
    selection_fields = [
        "neighbor_rank", "seed", "hilbert_distance", "tangent_field_distance",
        "hilbert_percentile_rank", "field_percentile_rank", "combined_rank_score",
    ]
    with (output / "neighbor_selection.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=selection_fields)
        writer.writeheader()
        for rank, row in enumerate(neighbors, start=1):
            seed, hd, fd, hr, fr, score = row
            writer.writerow(dict(zip(selection_fields, [
                rank, seed, hd, fd, hr, fr, score])))
    config = {
        "experiment": "07_semantic_glasses_hilbert_neighbors_367",
        "purpose": "visual rendering only; neighborhood defined in current Hilbert framework",
        "reference_seed": REFERENCE_SEED,
        "pool_stop_exclusive": args.pool_stop,
        "selection_terms": {
            "hilbert_point": "L2 norm of chart_forward(w)-chart_forward(w_367)",
            "functional_tangent_field": (
                "mean normalized transported-tangent distance for candidates 04, 06, 07"),
        },
        "hilbert_weight": args.hilbert_weight,
        "field_weight": args.field_weight,
        "neighbors": [
            {"rank": i, "seed": row[0], "hilbert_distance": row[1],
             "tangent_field_distance": row[2], "combined_rank_score": row[5]}
            for i, row in enumerate(neighbors, start=1)
        ],
        "candidate_indices": [4, 6, 7],
        "candidate_reoptimized": False,
        "model": source_config["model"],
        "alpha": alpha,
        "lambdas": LAMBDAS,
        "trunc_psi": args.trunc_psi,
        "trunc_layers": args.trunc_layers,
        "individual_image_count": len(manifest),
        "grid_count": len(neighbors),
    }
    (output / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Saved Hilbert-neighbor renders to {}".format(output), flush=True)


if __name__ == "__main__":
    main()

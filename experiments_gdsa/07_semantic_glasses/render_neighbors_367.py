"""Find W-space neighbors of seed 367 and render fixed glasses candidates."""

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
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE_EXPERIMENT = ROOT / "experiments_gdsa" / "03_unknown_semantic_discovery"
DEFAULT_SOURCE_DIR = HERE / "outputs"
DEFAULT_OUTPUT_DIR = HERE / "outputs_neighbors_367"
REFERENCE_SEED = 367
DEFAULT_LAMBDAS = [-8, -6, -4, -2, 0, 2, 4, 6, 8]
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
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--reference-seed", type=int, default=REFERENCE_SEED)
    parser.add_argument("--pool-start", type=int, default=0)
    parser.add_argument("--pool-stop", type=int, default=20000)
    parser.add_argument("--neighbor-count", type=int, default=20)
    parser.add_argument("--mapping-batch", type=int, default=256)
    parser.add_argument(
        "--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    parser.add_argument("--trunc-psi", type=float, default=0.7)
    parser.add_argument("--trunc-layers", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()
    if args.pool_start < 0 or args.pool_stop <= args.pool_start:
        parser.error("pool range must be non-negative and non-empty")
    if args.neighbor_count <= 0 or args.mapping_batch <= 0:
        parser.error("neighbor-count and mapping-batch must be positive")
    if 0.0 not in args.lambdas:
        parser.error("lambdas must include zero")
    if args.resolution <= 0:
        parser.error("resolution must be positive")
    return args


def load_base_module():
    path = BASE_EXPERIMENT / "run.py"
    spec = importlib.util.spec_from_file_location(
        "gdsa_exp03_glasses_neighbor_render", path)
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


@torch.no_grad()
def find_w_neighbors(
        generator, reference_w, args):
    device = next(generator.parameters()).device
    reference = torch.as_tensor(
        reference_w, dtype=torch.float32, device=device)[None, :]
    candidates = [
        seed for seed in range(args.pool_start, args.pool_stop)
        if seed not in EXCLUDED_SEEDS and seed != args.reference_seed
    ]
    distances = []
    for start in range(0, len(candidates), args.mapping_batch):
        seed_block = candidates[start:start + args.mapping_batch]
        z = torch.cat([
            torch.randn(
                1,
                generator.z_space_dim,
                generator=torch.Generator(device=device).manual_seed(int(seed)),
                device=device,
            )
            for seed in seed_block
        ], dim=0)
        w = generator.mapping(z)["w"]
        w = generator.truncation(
            w,
            trunc_psi=args.trunc_psi,
            trunc_layers=args.trunc_layers,
        )
        if w.ndim == 3:
            w = w[:, 0, :]
        block_distances = torch.linalg.vector_norm(w - reference, dim=1)
        distances.extend(zip(
            seed_block,
            block_distances.detach().cpu().numpy().astype(np.float64).tolist(),
        ))
        if start % (args.mapping_batch * 10) == 0:
            print(
                "mapped {} / {} pool seeds".format(
                    min(start + len(seed_block), len(candidates)), len(candidates)),
                flush=True,
            )
    distances.sort(key=lambda item: (item[1], item[0]))
    return distances[:args.neighbor_count]


def filename(seed, method, value):
    return (
        "seed_{:05d}_{}_lambda_{:+g}.png".format(seed, method, value)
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
    transform = base.build_legendre_transform(int(generator.w_space_dim))
    reference_w = base.sample_w(
        generator, [args.reference_seed], args.trunc_psi, args.trunc_layers)[0]
    neighbors = find_w_neighbors(generator, reference_w, args)
    neighbor_seeds = [seed for seed, _ in neighbors]
    points = base.sample_w(
        generator, neighbor_seeds, args.trunc_psi, args.trunc_layers)

    output = Path(args.output_dir).resolve()
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for rank, ((seed, distance), point) in enumerate(zip(neighbors, points), start=1):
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
                    "neighbor_rank": rank,
                    "seed": seed,
                    "w_l2_distance_to_seed_367": distance,
                    "method": method,
                    "lambda": value,
                    "image": str(Path("images") / image_file),
                })
            grid_rows.append((method, images))
        base.make_grid(
            grid_rows,
            args.lambdas,
            output / "neighbor_{:02d}_seed_{:05d}_glasses_comparison.png".format(
                rank, seed),
            "Seed 367 W-neighbor {:02d} / seed {} / distance {:.5f}".format(
                rank, seed, distance),
        )
        print(
            "rendered neighbor {:02d} seed {} distance {:.6f}".format(
                rank, seed, distance),
            flush=True,
        )

    with (output / "image_manifest.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    with (output / "neighbor_selection.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["neighbor_rank", "seed", "w_l2_distance_to_seed_367"],
        )
        writer.writeheader()
        for rank, (seed, distance) in enumerate(neighbors, start=1):
            writer.writerow({
                "neighbor_rank": rank,
                "seed": seed,
                "w_l2_distance_to_seed_367": distance,
            })
    config = {
        "experiment": "07_semantic_glasses_neighbors_367",
        "purpose": "visual rendering on W-space nearest neighbors; no semantic evaluation",
        "reference_seed": args.reference_seed,
        "distance": "Euclidean L2 in truncated W space",
        "pool_start_inclusive": args.pool_start,
        "pool_stop_exclusive": args.pool_stop,
        "pool_size_before_exclusions": args.pool_stop - args.pool_start,
        "excluded_prior_seeds": sorted(EXCLUDED_SEEDS),
        "neighbors": [
            {"rank": rank, "seed": seed, "w_l2_distance": distance}
            for rank, (seed, distance) in enumerate(neighbors, start=1)
        ],
        "source_direction_file": str(source_file),
        "source_direction_sha256": file_sha256(source_file),
        "candidate_indices": candidate_indices.tolist(),
        "candidate_reoptimized": False,
        "model": source_config["model"],
        "alpha": alpha,
        "lambdas": args.lambdas,
        "trunc_psi": args.trunc_psi,
        "trunc_layers": args.trunc_layers,
        "resolution": args.resolution,
        "individual_image_count": len(manifest_rows),
        "grid_count": len(neighbors),
    }
    (output / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Saved seed 367 neighbor renders to {}".format(output), flush=True)


if __name__ == "__main__":
    main()

"""Validate Experiment 10 candidates with independent landmark geometry."""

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
import pandas as pd
import torch
from scipy.stats import spearmanr


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "experiments_gdsa" / "10_landmark_multiregion_nose_discovery" / "outputs"
ENGINE_PATH = ROOT / "experiments_gdsa" / "10_landmark_multiregion_nose_discovery" / "engine.py"
LANDMARK_MODEL = Path("/home/rz/raymond_project/pixel2style2pixel/pretrained_models/shape_predictor_68_face_landmarks.dat")
DEFAULT_SEEDS = [487, 509, 523, 547, 563, 587, 601, 619, 641, 659]
DEFAULT_LAMBDAS = [-6, -3, 0, 3, 6]


def load_engine():
    spec = importlib.util.spec_from_file_location("exp10_engine_for_validation", ENGINE_PATH)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default=str(SOURCE))
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    parser.add_argument("--candidates-per-branch", type=int, default=2)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--output-dir", default=str(HERE / "outputs"))
    args = parser.parse_args()
    if not args.seeds or 0.0 not in args.lambdas or args.candidates_per_branch <= 0:
        parser.error("invalid seeds, lambdas, or candidate count")
    return args


def save_csv(path, rows):
    if not rows: return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def dist(points, a, b):
    return float(np.linalg.norm(points[a] - points[b]))


def geometry(points):
    scale = max(dist(points, 39, 42), 1e-6)
    left_ear = (dist(points, 37, 41) + dist(points, 38, 40)) / (2.0 * max(dist(points, 36, 39), 1e-6))
    right_ear = (dist(points, 43, 47) + dist(points, 44, 46)) / (2.0 * max(dist(points, 42, 45), 1e-6))
    mouth_width = max(dist(points, 48, 54), 1e-6)
    mouth_aperture = (dist(points, 61, 67) + dist(points, 62, 66) + dist(points, 63, 65)) / (3.0 * mouth_width)
    return {
        "nose_width": dist(points, 31, 35) / scale,
        "nose_length": dist(points, 27, 33) / scale,
        "eye_aperture": 0.5 * (left_ear + right_ear),
        "mouth_aperture": mouth_aperture,
    }


def candidate_selection(source, count):
    metrics = pd.read_csv(source / "per_seed_metrics.csv")
    consistency = pd.read_csv(source / "response_consistency.csv")
    metrics = metrics[metrics.split == "selection"]
    consistency = consistency[consistency.split == "selection"]
    aggregate = metrics.groupby(["branch", "candidate"])[[
        "target_to_explicit_nuisance_ratio", "max_known_or_eye_response_cosine"
    ]].mean().reset_index()
    aggregate = aggregate.merge(consistency, on=["branch", "candidate"])
    aggregate["selection_score"] = (
        aggregate.target_to_explicit_nuisance_ratio
        * aggregate.mean_target_pattern_cosine
        / (1.0 + aggregate.max_known_or_eye_response_cosine)
    )
    selected = []
    for branch, group in aggregate.groupby("branch"):
        for _, row in group.sort_values("selection_score", ascending=False).head(count).iterrows():
            selected.append({"branch": branch, "candidate": int(row.candidate),
                             "selection_score": float(row.selection_score)})
    return selected


def main():
    args = parse_args(); os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    engine = load_engine(); source = Path(args.source_dir).resolve()
    output = Path(args.output_dir).resolve(); engine.refuse_nonempty_output(output)
    if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
    base = engine.load_base_module()
    from utils import load_generator
    generator = load_generator("e4e_ffhq_encode").eval()
    detector = dlib.get_frontal_face_detector(); predictor = dlib.shape_predictor(str(LANDMARK_MODEL))
    selected = candidate_selection(source, args.candidates_per_branch)
    with np.load(source / "regional_directions.npz", allow_pickle=False) as archive:
        alpha = float(np.asarray(archive["alpha"]).reshape(()))
        direction_map = {(row["branch"], row["candidate"]): np.asarray(archive[row["branch"]])[:, row["candidate"]].copy() for row in selected}
        search_h = np.asarray(archive["search_h"])
    transform = base.build_legendre_transform(search_h.shape[0])
    points = base.sample_w(generator, args.seeds, 0.7, 8)
    image_rows, measurement_rows = [], []
    for seed, point in zip(args.seeds, points):
        h0 = base.chart_forward(point, transform, alpha)
        grid_rows = []
        for row in selected:
            key = (row["branch"], row["candidate"]); q = direction_map[key]
            q /= max(np.linalg.norm(base.inverse_chart_tangent(point, q, transform, alpha)), 1e-12)
            images = []
            for value in args.lambdas:
                edited = base.chart_inverse(h0 + float(value) * q, transform, alpha)
                image = base.decode_uint8(generator, edited, resolution=args.resolution)
                images.append(image)
                folder = output / "images"; folder.mkdir(parents=True, exist_ok=True)
                filename = "seed_{:05d}_{}_candidate_{:02d}_lambda_{:+g}.png".format(seed, key[0], key[1], value).replace("+", "p").replace("-", "m")
                base.Image.fromarray(image).save(folder / filename)
                status = "detected"
                try:
                    points68 = engine.detect_landmarks(image, detector, predictor)
                    values = geometry(points68)
                except Exception as error:
                    status = "failed:{}".format(type(error).__name__)
                    values = {name: float("nan") for name in ("nose_width", "nose_length", "eye_aperture", "mouth_aperture")}
                measurement_rows.append({"seed": seed, "branch": key[0], "candidate": key[1],
                    "lambda": value, "landmark_status": status, **values, "image": str(Path("images") / filename)})
                image_rows.append({"seed": seed, "branch": key[0], "candidate": key[1], "lambda": value,
                                   "image": str(Path("images") / filename)})
            grid_rows.append(("{} candidate_{:02d}".format(key[0], key[1]), images))
        base.make_grid(grid_rows, args.lambdas, output / "seed_{:05d}_verification.png".format(seed),
                       "Experiment 11 / independent nose geometry / seed {}".format(seed))
    slopes = []
    data = pd.DataFrame(measurement_rows)
    metric_names = ["nose_width", "nose_length", "eye_aperture", "mouth_aperture"]
    for (branch, candidate, seed), group in data.groupby(["branch", "candidate", "seed"]):
        valid = group.dropna(subset=metric_names)
        for metric in metric_names:
            if len(valid) >= 3:
                x, y = valid["lambda"].to_numpy(), valid[metric].to_numpy()
                slope, intercept = np.polyfit(x, y, 1)
                prediction = slope * x + intercept
                ss_res = float(np.sum((y - prediction) ** 2)); ss_tot = float(np.sum((y - y.mean()) ** 2))
                rho = float(spearmanr(x, y).statistic)
                r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            else:
                slope = rho = r2 = float("nan")
            slopes.append({"branch": branch, "candidate": candidate, "seed": seed,
                           "metric": metric, "slope": slope, "spearman": rho, "r2": r2,
                           "valid_points": len(valid)})
    slope_df = pd.DataFrame(slopes)
    aggregate_rows = []
    for (branch, candidate, metric), group in slope_df.groupby(["branch", "candidate", "metric"]):
        valid = group.dropna(subset=["slope"])
        signs = np.sign(valid.slope.to_numpy())
        majority = 0.0 if not len(signs) else max(float(np.mean(signs >= 0)), float(np.mean(signs <= 0)))
        aggregate_rows.append({"branch": branch, "candidate": candidate, "metric": metric,
            "valid_seed_count": len(valid), "mean_abs_slope": float(valid.slope.abs().mean()) if len(valid) else float("nan"),
            "mean_abs_spearman": float(valid.spearman.abs().mean()) if len(valid) else float("nan"),
            "mean_r2": float(valid.r2.mean()) if len(valid) else float("nan"),
            "slope_sign_consistency": majority})
    save_csv(output / "selected_candidates.csv", selected)
    save_csv(output / "measurements.csv", measurement_rows)
    save_csv(output / "per_seed_slopes.csv", slopes)
    save_csv(output / "aggregate_geometry.csv", aggregate_rows)
    save_csv(output / "image_manifest.csv", image_rows)
    config = {"experiment": "11_verify_nose_geometry", "source": str(source),
        "selection_rule": "selection target/nuisance * pattern consistency / (1+known leakage)",
        "selected": selected, "seeds": args.seeds, "lambdas": args.lambdas,
        "interpretation_boundary": "Nose semantic requires monotonic nose geometry with lower eye/mouth nuisance."}
    (output / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print("saved {}".format(output), flush=True)


if __name__ == "__main__": main()


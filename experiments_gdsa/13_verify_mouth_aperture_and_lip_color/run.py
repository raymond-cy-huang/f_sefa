from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import dlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VALIDATOR = ROOT / "experiments_gdsa" / "11_verify_nose_geometry" / "run.py"
SOURCE = ROOT / "experiments_gdsa" / "12_landmark_multiregion_mouth_discovery" / "outputs"
MODEL = "/home/rz/raymond_project/pixel2style2pixel/pretrained_models/shape_predictor_68_face_landmarks.dat"


def load_validator():
    spec = importlib.util.spec_from_file_location("exp11_validator_for_mouth", VALIDATOR)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def save_csv(path, rows):
    if not rows: return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def add_lip_color(output, validator):
    detector = dlib.get_frontal_face_detector(); predictor = dlib.shape_predictor(MODEL)
    measurements = pd.read_csv(output / "measurements.csv")
    rows = []
    for _, row in measurements.iterrows():
        path = output / row.image
        image = np.asarray(Image.open(path).convert("RGB"))
        status = "detected"
        try:
            points = validator.load_engine().detect_landmarks(image, detector, predictor)
            mouth = points[48:68]
            low = np.maximum(np.floor(mouth.min(axis=0)).astype(int), 0)
            high = np.minimum(np.ceil(mouth.max(axis=0)).astype(int) + 1, [image.shape[1], image.shape[0]])
            crop = image[low[1]:high[1], low[0]:high[0]].astype(np.float64) / 255.0
            redness = float(np.mean(crop[..., 0] - 0.5 * (crop[..., 1] + crop[..., 2])))
            saturation = float(np.mean(crop.max(axis=2) - crop.min(axis=2)))
        except Exception as error:
            status = "failed:{}".format(type(error).__name__); redness = saturation = float("nan")
        rows.append({"seed": int(row.seed), "branch": row.branch, "candidate": int(row.candidate),
                     "lambda": float(row["lambda"]), "status": status,
                     "lip_redness": redness, "lip_saturation": saturation, "image": row.image})
    save_csv(output / "lip_color_measurements.csv", rows)
    data = pd.DataFrame(rows); slopes = []
    for (branch, candidate, seed), group in data.groupby(["branch", "candidate", "seed"]):
        valid = group.dropna(subset=["lip_redness", "lip_saturation"])
        for metric in ("lip_redness", "lip_saturation"):
            if len(valid) >= 3:
                x = valid["lambda"].to_numpy(); y = valid[metric].to_numpy()
                slope = float(np.polyfit(x, y, 1)[0]); rho = float(spearmanr(x, y).statistic)
            else: slope = rho = float("nan")
            slopes.append({"branch": branch, "candidate": candidate, "seed": seed,
                           "metric": metric, "slope": slope, "spearman": rho,
                           "valid_points": len(valid)})
    slope_df = pd.DataFrame(slopes); aggregate = []
    for (branch, candidate, metric), group in slope_df.groupby(["branch", "candidate", "metric"]):
        valid = group.dropna(subset=["slope"]); signs = np.sign(valid.slope.to_numpy())
        consistency = 0.0 if not len(signs) else max(float(np.mean(signs >= 0)), float(np.mean(signs <= 0)))
        aggregate.append({"branch": branch, "candidate": candidate, "metric": metric,
                          "valid_seed_count": len(valid),
                          "mean_abs_slope": float(valid.slope.abs().mean()) if len(valid) else float("nan"),
                          "mean_abs_spearman": float(valid.spearman.abs().mean()) if len(valid) else float("nan"),
                          "slope_sign_consistency": consistency})
    save_csv(output / "lip_color_slopes.csv", slopes)
    save_csv(output / "aggregate_lip_color.csv", aggregate)


if __name__ == "__main__":
    validator = load_validator()
    validator.HERE = HERE
    validator.SOURCE = SOURCE
    if len(sys.argv) == 1:
        sys.argv.extend(["--seeds", "563", "587", "601", "619", "641", "659", "683", "701", "524", "2097",
                         "--candidates-per-branch", "3"])
    validator.main()
    output = HERE / "outputs"
    add_lip_color(output, validator)
    config_path = output / "experiment_config.json"
    config = json.loads(config_path.read_text())
    config["experiment"] = "13_verify_mouth_aperture_and_lip_color"
    config["source"] = str(SOURCE)
    config["interpretation_boundary"] = "Mouth shape requires aperture monotonicity; appearance requires lip-redness monotonicity with low geometry nuisance."
    config_path.write_text(json.dumps(config, indent=2) + "\n")


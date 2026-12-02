import sys
from pathlib import Path


ENGINE_DIR = Path(__file__).resolve().parents[1] / "10_landmark_multiregion_nose_discovery"
sys.path.insert(0, str(ENGINE_DIR))
from engine import main


if __name__ == "__main__":
    main(
        default_experiment="12_landmark_multiregion_mouth_discovery",
        default_target="mouth",
        default_output=Path(__file__).resolve().parent / "outputs",
    )


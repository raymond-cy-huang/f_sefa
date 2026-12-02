from pathlib import Path

from engine import main


if __name__ == "__main__":
    main(
        default_experiment="10_landmark_multiregion_nose_discovery",
        default_target="nose",
        default_output=Path(__file__).resolve().parent / "outputs",
    )


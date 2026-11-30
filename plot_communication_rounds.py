from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np


LOG_DIR = Path("task/office_caltech10_c4/log")
OUTPUT_PATH = Path("office_communication_rounds.png")
EXPECTED_SEEDS = {2, 15, 333, 4388, 967}
ROUND_PATTERN = re.compile(r"INFO --------------Round (\d+)--------------")
METRIC_PATTERN = re.compile(r"\bmean_local_val_accuracy\s+([0-9]*\.?[0-9]+)")
SEED_PATTERN = re.compile(r"_S(\d+)_")


def read_validation_curve(path: Path) -> tuple[int, np.ndarray]:
    values: dict[int, float] = {}
    current_round: int | None = None

    with path.open(encoding="utf-8", errors="replace") as log_file:
        for line in log_file:
            if "--------------Initial Evaluation--------------" in line:
                current_round = 0
                continue

            round_match = ROUND_PATTERN.search(line)
            if round_match:
                current_round = int(round_match.group(1))
                continue

            metric_match = METRIC_PATTERN.search(line)
            if metric_match and current_round is not None:
                values[current_round] = float(metric_match.group(1))

    if set(values) != set(range(501)):
        raise ValueError(f"{path.name} does not contain validation metrics for rounds 0-500")

    seed_match = SEED_PATTERN.search(path.name)
    if seed_match is None:
        raise ValueError(f"Could not determine seed from {path.name}")

    return int(seed_match.group(1)), np.array([values[round_id] for round_id in range(501)])


def load_runs(pattern: str) -> np.ndarray:
    files = sorted(LOG_DIR.glob(pattern))
    curves = {}
    for path in files:
        seed, curve = read_validation_curve(path)
        if seed in curves:
            raise ValueError(f"Duplicate run found for seed {seed}: {path.name}")
        curves[seed] = curve

    if set(curves) != EXPECTED_SEEDS:
        raise ValueError(f"Expected seeds {sorted(EXPECTED_SEEDS)}, found {sorted(curves)}")

    return np.stack([curves[seed] for seed in sorted(EXPECTED_SEEDS)])


def main() -> None:
    paper_runs = load_runs("*fdse_paper*R500*PerRunLogger.log")
    adaptive_runs = load_runs("*fdse_adaptive_v4*R500*PerRunLogger.log")
    rounds = np.arange(501)

    fig, axis = plt.subplots(figsize=(7.0, 3.8), constrained_layout=True)
    methods = (
        (paper_runs, "FDSE reproduction", "#B64B4B"),
        (adaptive_runs, "Adaptive v4", "#287C78"),
    )

    for runs, label, color in methods:
        mean = runs.mean(axis=0) * 100
        std = runs.std(axis=0, ddof=1) * 100
        axis.plot(rounds, mean, label=label, color=color, linewidth=2)
        axis.fill_between(rounds, mean - std, mean + std, color=color, alpha=0.16, linewidth=0)

    axis.set_title("Office-Caltech10 Validation Accuracy by Communication Round")
    axis.set_xlabel("Communication round")
    axis.set_ylabel("Mean client validation accuracy (%)")
    axis.set_xlim(0, 500)
    axis.set_ylim(0, 100)
    axis.set_xticks(np.arange(0, 501, 100))
    axis.grid(True, color="#D9DEDF", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="lower right")

    fig.savefig(OUTPUT_PATH, dpi=300)
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
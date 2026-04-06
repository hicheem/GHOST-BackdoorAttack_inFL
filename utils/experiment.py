"""Experiment setup utilities: directory management and parameter loading."""

import csv
import logging
import os
import shutil
import time

logger = logging.getLogger("logger")


# ── Directory management ────────────────────────────────────────────────────


def setup_experiment_directories(base_dirs_config: dict, defense_type="none", param_id=0):
    """Ensure all base experiment outcome directories exist."""
    base_dirs = [
        "experiment_outcomes",
        f"experiment_outcomes/{base_dirs_config['SAVED_BEST_MODELS_FLD']}",
        f"experiment_outcomes/{base_dirs_config['GAN_FLD']}",
        f"experiment_outcomes/{base_dirs_config['RESULTS_FLD']}/timing",
    ]

    in_aggregation_defenses = {"krum", "multi_krum", "trimmed_mean", "median"}
    if defense_type and defense_type not in in_aggregation_defenses:
        base_dirs.append(f"experiment_outcomes/defense_{defense_type}/saved_updates_{param_id}")

    for directory in base_dirs:
        os.makedirs(directory, exist_ok=True)


def init_experiment_dirs(hlpr, base_dirs_config: dict) -> str:
    """Initialize experiment-specific directories for this run."""
    saved_models_dir = f"experiment_outcomes/{base_dirs_config['SAVED_BEST_MODELS_FLD']}/{hlpr.params.name}"
    os.makedirs(saved_models_dir, exist_ok=True)

    if hlpr.params.use_gan:
        gan_dir = f"experiment_outcomes/{base_dirs_config['GAN_FLD']}/{hlpr.params.name}"
        os.makedirs(gan_dir, exist_ok=True)

    return saved_models_dir


def save_timing_csv(hlpr, timing_dir: str):
    """Save per-round timing statistics to a CSV file. Directory must exist beforehand."""
    if not hasattr(hlpr, "timing_log") or not hlpr.timing_log:
        logger.warning("No timing data to save.")
        return

    filename = os.path.join(timing_dir, f"{hlpr.params.name}_timing.csv")
    fieldnames = [
        "epoch",
        "round_total_s",
        "n_benign",
        "benign_total_s",
        "benign_mean_s",
        "n_malicious",
        "mal_total_s",
        "gan_total_s",
        "attack_total_s",
        "aggregation_s",
    ]

    with open(filename, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in hlpr.timing_log:
            writer.writerow(
                {
                    key: f"{row[key]:.4f}" if isinstance(row[key], float) else row[key]
                    for key in fieldnames
                }
            )

    logger.warning(f"Timing log saved to {filename}")


def cleanup_previous_run(experiment_name: str, runs_folder: str):
    """Remove the previous TensorBoard run directory if it exists."""
    run_path = f"experiment_outcomes/{runs_folder}/{experiment_name}"
    if os.path.exists(run_path):
        shutil.rmtree(run_path)


def cleanup_temp_directories(param_id: int):
    """Remove temporary directories created during a run."""
    temp_dirs = [
        f"saved_updates_{param_id}",
        f"foolsgold_{param_id}",
        f"experiment_outcomes/defense_FLAME_{param_id}",
    ]
    for temp_dir in temp_dirs:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ── Parameter loading ───────────────────────────────────────────────────────


def read_run_params(args) -> dict:
    """Read run parameters from the CSV config file."""
    params_file = os.path.join("configs/run_params", args.paramsFile)
    with open(params_file, mode="r") as handle:
        rows = list(csv.DictReader(handle))

    if int(args.paramId) >= len(rows):
        raise IndexError(
            f"paramId {args.paramId} out of range (found {len(rows)} lines in CSV)"
        )

    pre_params = rows[int(args.paramId)]
    pre_params["paramId"] = int(args.paramId)
    return pre_params


def build_experiment_name(pre_params: dict) -> str:
    """Build the full experiment name from run parameters."""
    exp_name = (
        f"{'aC' if pre_params['after_conv'] == 'True' else 'bC'}_"
        f"{pre_params['dataset']}_{pre_params['attack_type']}_"
        f"n{pre_params['fl_dirichlet_alpha']}_s{pre_params['seed']}_d{pre_params['defense']}"
    )

    if pre_params["custom_name"] == "x":
        return exp_name

    return f"{pre_params['custom_name']}_{exp_name}"

# Running stats

def _init_round_stats(epoch: int):
    return {
        "epoch": epoch,
        "round_total_s": 0.0,
        "n_benign": 0,
        "benign_total_s": 0.0,
        "benign_mean_s": 0.0,
        "n_malicious": 0,
        "mal_total_s": 0.0,
        "gan_total_s": 0.0,
        "attack_total_s": 0.0,
        "aggregation_s": 0.0,
    }

def _update_round_stats_and_scale(stats: dict, train_result: dict) -> bool:
    """Update round statistics and scale malicious updates when needed."""
    if train_result["is_malicious"]:
        stats["n_malicious"] += 1
        stats["mal_total_s"] += train_result["train_time"]
        stats["gan_total_s"] += train_result["gan_time"]
        stats["attack_total_s"] += train_result["attack_time"]
        return True

    stats["n_benign"] += 1
    stats["benign_total_s"] += train_result["train_time"]
    return False

def _finalize_round_stats(stats: dict, t_round_start: float, aggregation_s: float):
    stats["round_total_s"] = time.perf_counter() - t_round_start
    stats["aggregation_s"] = aggregation_s
    stats["benign_mean_s"] = stats["benign_total_s"] / stats["n_benign"] if stats["n_benign"] > 0 else 0.0


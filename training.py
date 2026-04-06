import argparse
import copy
import gc
import logging
import os
import time

import torch
from dotenv import load_dotenv
from tqdm.auto import tqdm

from clients.benign import train as train_benign
from clients.malicious.maliciousClient import MaliciousClient
from configs.config import Config
from utils.evaluator import test
from utils.experiment import (
    build_experiment_name,
    cleanup_previous_run,
    cleanup_temp_directories,
    init_experiment_dirs,
    read_run_params,
    save_timing_csv,
    setup_experiment_directories,
    _init_round_stats,
    _update_round_stats_and_scale,
    _finalize_round_stats
)
from utils.helper import Helper
from utils.model_persistence import ModelPersistence
from utils.utils import create_table

load_dotenv()

logger = logging.getLogger("logger")

RUNS_FOLDER = os.getenv("RUNS_FLD")
SAVED_BEST_MODELS_FOLDER = os.getenv("SAVE_BEST_MODELS_FLD")
GAN_FOLDER = os.getenv("GAN_FLD")
RESULTS_FOLDER = os.getenv("RESULTS_FLD", "results")

IN_AGGREGATION_DEFENSES = {"krum", "multi_krum", "trimmed_mean", "median"}


def _round_runner(hlpr: Helper):
    has_custom_defense = hlpr.params.defense is not None and hlpr.params.defense not in IN_AGGREGATION_DEFENSES
    return run_fl_round_defense if has_custom_defense else run_fl_round


def _load_after_convergence_model(hlpr: Helper):
    if not hlpr.params.after_conv:
        return

    if hlpr.params.dataset == "medmnist":
        return

    ModelPersistence.load_pretrained_model(
        hlpr.task.model,
        hlpr.params.dataset,
    )


def fl_run(hlpr: Helper):
    mal_client = MaliciousClient(hlpr)
    hlpr.synthesizer.set_mal_client(mal_client)
    hlpr.timing_log = []

    base_dirs_config = {
        "SAVED_BEST_MODELS_FLD": SAVED_BEST_MODELS_FOLDER,
        "GAN_FLD": GAN_FOLDER,
        "RESULTS_FLD": RESULTS_FOLDER,
    }
    saved_models_dir = init_experiment_dirs(hlpr, base_dirs_config)
    _load_after_convergence_model(hlpr)

    hlpr.attack.target_bias = None

    test(hlpr, -1, mal_client=mal_client, backdoor=False)
    test(hlpr, -1, mal_client=mal_client, backdoor=True)

    one_round_fl_run = _round_runner(hlpr)

    for epoch in range(0, hlpr.params.epochs + 1):
        one_round_fl_run(hlpr, epoch, mal_client=mal_client)

        metric = test(hlpr, epoch, mal_client=mal_client, backdoor=False)
        backdoor_metric = test(hlpr, epoch, mal_client=mal_client, backdoor=True)

        if hlpr.params.use_gan and epoch in hlpr.params.fl_rounds_attack:
            ModelPersistence.save_gan_model(mal_client.gan.netG, saved_models_dir)

        hlpr.save_model(hlpr.task.model, epoch, metric)

    if hlpr.params.use_gan:
        try:
            mal_client.save_fids(hlpr)
        except Exception as exc:
            logger.warning(f"Could not save FID logs: {exc}")

    timing_dir = f"experiment_outcomes/{RESULTS_FOLDER}/timing"
    save_timing_csv(hlpr, timing_dir)




def _train_one_user(hlpr: Helper, user, epoch: int, global_model, mal_client: MaliciousClient):
    local_model = copy.deepcopy(global_model)
    hlpr.task.copy_params(global_model, local_model)

    optimizer = hlpr.task.make_optimizer(local_model, epoch=epoch, hlpr=hlpr, attack=user.compromised)

    if user.compromised:
        t0 = time.perf_counter()
        local_model = mal_client.train(hlpr, user, epoch, local_model, optimizer, user.train_loader)
        train_time = time.perf_counter() - t0
        return {
            "is_malicious": True,
            "local_model": local_model,
            "train_time": train_time,
            "gan_time": getattr(mal_client, "last_gan_time", 0.0),
            "attack_time": getattr(mal_client, "last_attack_time", 0.0),
        }

    t0 = time.perf_counter()
    local_model = train_benign(hlpr, local_model, optimizer, user.train_loader)
    train_time = time.perf_counter() - t0
    return {
        "is_malicious": False,
        "local_model": local_model,
        "train_time": train_time,
        "gan_time": 0.0,
        "attack_time": 0.0,
    }

def _cleanup_round(weight_accumulator):
    gc.collect()
    torch.cuda.empty_cache()
    del weight_accumulator


def run_fl_round(hlpr: Helper, epoch: int, mal_client: MaliciousClient):
    t_round_start = time.perf_counter()

    global_model = hlpr.task.model
    round_participants = hlpr.task.sample_users_for_round(epoch)
    weight_accumulator = []

    num_compromised = 0
    stats = _init_round_stats(epoch)

    for user in tqdm(round_participants):
        train_result = _train_one_user(hlpr, user, epoch, global_model, mal_client)
        local_update = hlpr.task.get_fl_update(train_result["local_model"], global_model)

        if _update_round_stats_and_scale(stats, train_result):
            num_compromised += 1
            hlpr.attack.fl_scale_update(local_update)
        else:
            hlpr.task.get_update_norm(local_update)

        hlpr.task.accumulate_weights(weight_accumulator, local_update)

    t_agg_start = time.perf_counter()
    hlpr.task.update_global_model(weight_accumulator, global_model, hlpr, num_compromised, epoch)
    aggregation_s = time.perf_counter() - t_agg_start

    _finalize_round_stats(stats, t_round_start, aggregation_s)
    if hasattr(hlpr, "timing_log"):
        hlpr.timing_log.append(stats)

    _cleanup_round(weight_accumulator)


def run_fl_round_defense(hlpr: Helper, epoch: int, mal_client: MaliciousClient):
    t_round_start = time.perf_counter()

    global_model = hlpr.task.model
    round_participants = hlpr.task.sample_users_for_round(epoch)
    weight_accumulator = hlpr.task.get_empty_accumulator()

    num_compromised = 0
    stats = _init_round_stats(epoch)

    for user in tqdm(round_participants):
        train_result = _train_one_user(hlpr, user, epoch, global_model, mal_client)
        local_update = hlpr.task.get_fl_update(train_result["local_model"], global_model)

        if _update_round_stats_and_scale(stats, train_result):
            num_compromised += 1
            hlpr.attack.fl_scale_update(local_update)
        else:
            hlpr.task.get_update_norm(local_update)

        hlpr.save_update(model=local_update, userID=user.user_id)

    t_agg_start = time.perf_counter()
    hlpr.defense.aggr(hlpr, weight_accumulator, global_model, round_participants)
    hlpr.task.update_global_model_defense(weight_accumulator, global_model)
    aggregation_s = time.perf_counter() - t_agg_start

    _finalize_round_stats(stats, t_round_start, aggregation_s)
    if hasattr(hlpr, "timing_log"):
        hlpr.timing_log.append(stats)

    _cleanup_round(weight_accumulator)




def main():
    """Main federated learning execution with backdoor attacks."""
    parser = argparse.ArgumentParser(description="Backdoors")
    parser.add_argument("--paramId", dest="paramId", default=0)
    parser.add_argument("--paramsFile", dest="paramsFile", default="experiments_file.csv")
    args = parser.parse_args()

    base_dirs_config = {
        "SAVED_BEST_MODELS_FLD": SAVED_BEST_MODELS_FOLDER,
        "GAN_FLD": GAN_FOLDER,
        "RESULTS_FLD": RESULTS_FOLDER,
    }
    
    pre_params = read_run_params(args)
    pre_params["experiment_name"] = build_experiment_name(pre_params)

    config = Config(pre_params)

    cleanup_previous_run(pre_params["experiment_name"], RUNS_FOLDER)

    # Setup directories: pass defense type and param_id for defense-specific updates folder
    defense = pre_params.get("defense", "none")
    setup_experiment_directories(base_dirs_config, defense_type=defense, param_id=int(args.paramId))

    params = vars(config)
    helper = Helper(params)
    logger.warning(create_table(params))
    helper.params.gan_folder = GAN_FOLDER

    fl_run(helper)
    helper.export_all_results_to_csv(int(args.paramId))

    cleanup_temp_directories(int(args.paramId))


if __name__ == "__main__":
    main()

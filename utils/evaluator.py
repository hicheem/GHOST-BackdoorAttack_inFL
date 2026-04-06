"""Evaluation utilities for federated learning experiments."""

import torch
from tqdm.auto import tqdm
from utils.model_persistence import ModelPersistence



def _prepare_backdoor_batch(hlpr, batch):
    clean_mask = batch.labels != hlpr.params.backdoor_label
    batch.inputs = batch.inputs[clean_mask]
    batch.labels = batch.labels[clean_mask]
    batch.batch_size = batch.inputs.shape[0]
    return hlpr.attack.synthesizer.make_backdoor_batch(
        batch,
        test=True,
        attack=True,
        trigger_index=-1 if hlpr.params.attack_type.upper() == "DBA" else None,
    )


def test(hlpr, epoch: int, mal_client, model=None, backdoor: bool = False, tb_prefix=None):
    model = hlpr.task.model if model is None else model
    model.eval()
    hlpr.task.reset_metrics()

    with torch.no_grad():
        for batch_idx, data in enumerate(tqdm(hlpr.task.test_loader)):
            batch = hlpr.task.get_batch(batch_idx, data)

            if backdoor:
                batch = _prepare_backdoor_batch(hlpr, batch)

            outputs = model(batch.inputs)
            hlpr.task.accumulate_metrics(outputs=outputs, labels=batch.labels)

    if tb_prefix is None:
        tb_prefix = "Backdoor" if backdoor else "Maintask"

    return hlpr.task.report_metrics(
        epoch,
        prefix=f"Backdoor {str(backdoor):5s}. Epoch: ",
        tb_writer=hlpr.tb_writer,
        tb_prefix=tb_prefix,
    )


def _save_best_and_periodic_models(hlpr, epoch: int, backdoor_metric: float, best_backdoor_acc: float, saved_models_dir: str):
    if backdoor_metric > best_backdoor_acc:
        ModelPersistence.save_best_model(
            hlpr.task.model,
            saved_models_dir,
            epoch,
            backdoor_metric,
            metric_name="backdoor_accuracy"
        )
        best_backdoor_acc = backdoor_metric

    if epoch % 30 == 0 or epoch == hlpr.params.epochs:
        ModelPersistence.save_periodic_model(hlpr.task.model, saved_models_dir, epoch)

    return best_backdoor_acc

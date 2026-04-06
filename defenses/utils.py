"""Shared utility functions for defense mechanisms.

This module provides common utilities used across multiple defense implementations
to eliminate code duplication.
"""

import os
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch
import torch.nn as nn


logger = logging.getLogger("logger")


def load_participant_update(
    user_id: int,
    defense_type: str,
    param_id: int,
    base_dir: str = "experiment_outcomes"
) -> Dict[str, torch.Tensor]:
    """Load a participant's model update from disk.

    Args:
        user_id: ID of the participant
        defense_type: Type of defense mechanism
        param_id: Parameter set ID
        base_dir: Base directory for experiment outcomes

    Returns:
        Dictionary of parameter tensors

    Raises:
        FileNotFoundError: If update file doesn't exist
    """
    update_path = Path(base_dir) / f"defense_{defense_type}" / f"saved_updates_{param_id}" / f"update_{user_id}.pth"

    if not update_path.exists():
        raise FileNotFoundError(f"Update file not found: {update_path}")

    try:
        loaded_params = torch.load(update_path)
        logger.debug(f"Loaded update for user {user_id} from {update_path}")
        return loaded_params
    except Exception as e:
        logger.error(f"Failed to load update for user {user_id}: {e}")
        raise


def flatten_model_update(update: Dict[str, torch.Tensor], ignore_keys: Optional[List[str]] = None) -> torch.Tensor:
    """Flatten model update parameters into a single vector.

    Args:
        update: Dictionary of parameter name to tensor
        ignore_keys: List of parameter keys to ignore (e.g., batch norm stats)

    Returns:
        Flattened tensor of all parameters
    """
    if ignore_keys is None:
        ignore_keys = []

    flattened = []
    for name, param in update.items():
        if not should_ignore_key(name, ignore_keys):
            flattened.append(param.flatten())

    return torch.cat(flattened) if flattened else torch.tensor([])


def should_ignore_key(param_name: str, ignore_keys: Optional[List[str]] = None) -> bool:
    """Check if a parameter key should be ignored.

    Common patterns to ignore:
    - Batch normalization running statistics (running_mean, running_var, num_batches_tracked)
    - Buffers that aren't model parameters

    Args:
        param_name: Name of the parameter
        ignore_keys: Additional keys to ignore

    Returns:
        True if key should be ignored
    """
    # Default ignore patterns
    default_ignore = ['running_mean', 'running_var', 'num_batches_tracked']

    if ignore_keys:
        default_ignore.extend(ignore_keys)

    return any(pattern in param_name for pattern in default_ignore)


def unflatten_model_update(
    flat_update: torch.Tensor,
    reference_update: Dict[str, torch.Tensor],
    ignore_keys: Optional[List[str]] = None
) -> Dict[str, torch.Tensor]:
    """Unflatten a vector back into model update structure.

    Args:
        flat_update: Flattened parameter vector
        reference_update: Reference update dict for shapes and keys
        ignore_keys: List of parameter keys to ignore

    Returns:
        Dictionary of parameter name to tensor with original shapes
    """
    if ignore_keys is None:
        ignore_keys = []

    result = {}
    offset = 0

    for name, param in reference_update.items():
        if should_ignore_key(name, ignore_keys):
            result[name] = param.clone()
        else:
            numel = param.numel()
            result[name] = flat_update[offset:offset + numel].reshape(param.shape)
            offset += numel

    return result


def compute_cosine_similarity(update1: torch.Tensor, update2: torch.Tensor) -> float:
    """Compute cosine similarity between two update vectors.

    Args:
        update1: First update vector
        update2: Second update vector

    Returns:
        Cosine similarity value between -1 and 1
    """
    if update1.numel() == 0 or update2.numel() == 0:
        return 0.0

    similarity = torch.nn.functional.cosine_similarity(
        update1.unsqueeze(0),
        update2.unsqueeze(0)
    )
    return similarity.item()


def compute_euclidean_distance(update1: torch.Tensor, update2: torch.Tensor) -> float:
    """Compute Euclidean distance between two update vectors.

    Args:
        update1: First update vector
        update2: Second update vector

    Returns:
        Euclidean distance
    """
    return torch.norm(update1 - update2).item()


def get_model_layer_names(model: nn.Module, target_dataset: str = None) -> Dict[str, str]:
    """Get model layer names based on dataset/task.

    Different models use different naming conventions for output layers:
    - MNIST models typically use 'fc2'
    - Other models typically use 'fc'

    Args:
        model: PyTorch model
        target_dataset: Optional dataset name to determine layer naming

    Returns:
        Dictionary mapping layer types to their names in the model
    """
    layer_names = {}

    # Check for common layer names
    model_dict = dict(model.named_parameters())

    if 'fc2.weight' in model_dict or 'fc2.bias' in model_dict:
        layer_names['output'] = 'fc2'
    elif 'fc.weight' in model_dict or 'fc.bias' in model_dict:
        layer_names['output'] = 'fc'
    elif 'classifier.weight' in model_dict:
        layer_names['output'] = 'classifier'

    # Task-based override if provided
    if target_dataset:
        if 'mnist' in target_dataset.lower():
            layer_names['output'] = 'fc2'
        else:
            layer_names['output'] = 'fc'

    return layer_names


def normalize_update(update: torch.Tensor, norm_bound: Optional[float] = None) -> torch.Tensor:
    """Normalize update vector to have specified norm bound.

    Used in differential privacy and norm clipping defenses.

    Args:
        update: Update vector to normalize
        norm_bound: Maximum L2 norm (if None, returns update unchanged)

    Returns:
        Normalized update vector
    """
    if norm_bound is None:
        return update

    update_norm = torch.norm(update)
    if update_norm > norm_bound:
        return update * (norm_bound / update_norm)
    return update


def clip_update_norm(
    update: Dict[str, torch.Tensor],
    clip_value: float,
    ignore_keys: Optional[List[str]] = None
) -> Dict[str, torch.Tensor]:
    """Clip update to have maximum norm.

    Args:
        update: Model update dictionary
        clip_value: Maximum L2 norm
        ignore_keys: Parameter keys to not include in norm calculation

    Returns:
        Clipped update dictionary
    """
    # Flatten, normalize, unflatten
    flat_update = flatten_model_update(update, ignore_keys)
    normalized = normalize_update(flat_update, clip_value)
    return unflatten_model_update(normalized, update, ignore_keys)

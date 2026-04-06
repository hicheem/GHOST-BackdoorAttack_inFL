"""Model persistence utility to unify model save/load operations.

This module provides a centralized interface for saving and loading PyTorch models,
replacing the 45+ scattered torch.save/torch.load calls throughout the codebase.
"""

import os
import logging
from pathlib import Path
from typing import Optional, Union, Dict, Any

import torch
import torch.nn as nn


logger = logging.getLogger("logger")


class ModelPersistence:
    """Centralized model saving and loading utilities."""

    @staticmethod
    def save_model(
        model: nn.Module,
        filepath: Union[str, Path],
        create_dir: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save a PyTorch model to disk.

        Args:
            model: PyTorch model to save
            filepath: Path where to save the model
            create_dir: If True, create parent directories if they don't exist
            metadata: Optional metadata dict to save alongside model

        Raises:
            IOError: If unable to create directory or save model
        """
        filepath = Path(filepath)

        if create_dir:
            filepath.parent.mkdir(parents=True, exist_ok=True)

        try:
            if metadata:
                save_dict = {
                    'model_state_dict': model.state_dict(),
                    'metadata': metadata
                }
                torch.save(save_dict, filepath)
            else:
                torch.save(model.state_dict(), filepath)

            logger.info(f"Model saved to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save model to {filepath}: {e}")
            raise

    @staticmethod
    def load_model(
        model: nn.Module,
        filepath: Union[str, Path],
        strict: bool = True,
        device: Optional[torch.device] = None,
    ) -> nn.Module:
        """Load model weights from disk.

        Args:
            model: PyTorch model to load weights into
            filepath: Path to saved model file
            strict: Whether to strictly enforce that keys match
            device: Device to load model to (if None, uses current device)

        Returns:
            Model with loaded weights

        Raises:
            FileNotFoundError: If model file doesn't exist
            RuntimeError: If unable to load model weights
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")

        try:
            if device:
                state_dict = torch.load(filepath, map_location=device)
            else:
                state_dict = torch.load(filepath)

            # Handle case where metadata was saved
            if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
                state_dict = state_dict['model_state_dict']

            model.load_state_dict(state_dict, strict=strict)
            logger.info(f"Model loaded from {filepath}")
            return model

        except Exception as e:
            logger.error(f"Failed to load model from {filepath}: {e}")
            raise

    @staticmethod
    def get_experiment_path(
        base_folder: str,
        experiment_name: str,
        filename: str,
        create_dir: bool = True,
    ) -> Path:
        """Generate standardized path for experiment artifacts.

        Args:
            base_folder: Base directory for experiments
            experiment_name: Name of the experiment
            filename: Name of the file
            create_dir: If True, create directory if it doesn't exist

        Returns:
            Path object for the file
        """
        path = Path("experiment_outcomes") / base_folder / experiment_name

        if create_dir:
            path.mkdir(parents=True, exist_ok=True)

        return path / filename

    @staticmethod
    def save_best_model(
        model: nn.Module,
        saved_models_dir: Union[str, Path],
        epoch: int,
        metric: float,
        metric_name: str = "accuracy",
    ) -> Path:
        """Save model as best model.

        Args:
            model: Model to save
            saved_models_dir: Directory to save model
            epoch: Current epoch
            metric: Metric value
            metric_name: Name of metric

        Returns:
            Path where model was saved
        """
        filepath = Path(saved_models_dir) / "best_model.pth"

        metadata = {
            'epoch': epoch,
            metric_name: metric,
        }

        ModelPersistence.save_model(model, filepath, metadata=metadata)
        logger.warning(f"New best {metric_name}: {metric} at epoch {epoch}")

        return filepath

    @staticmethod
    def save_periodic_model(
        model: nn.Module,
        saved_models_dir: Union[str, Path],
        epoch: int,
    ) -> Path:
        """Save model at periodic checkpoint.

        Args:
            model: Model to save
            saved_models_dir: Directory to save model
            epoch: Current epoch

        Returns:
            Path where model was saved
        """
        filepath = Path(saved_models_dir) / f"model_epoch_{epoch}.pth"
        ModelPersistence.save_model(model, filepath)
        return filepath

    @staticmethod
    def load_pretrained_model(
        model: nn.Module,
        dataset: str,
        pretrained_dir: str = "pretrained_models/model",
    ) -> bool:
        """Load pretrained model for specific dataset.

        Args:
            model: Model to load weights into
            dataset: Dataset name
            pretrained_dir: Directory containing pretrained models

        Returns:
            True if model was loaded successfully, False otherwise
        """
        # Skip medmnist - no pretrained models
        if dataset == "medmnist":
            return False

        # Fixed paths for some datasets
        fixed_paths = {
            "mnist": f"{pretrained_dir}/clean_model_mnist_n025.pth",
            "gtsrb": f"{pretrained_dir}/clean_model_gtsrb_n025.pth",
            "cifar10": f"{pretrained_dir}/clean_model_cifar10_n025.pth",
            "octmnist": f"{pretrained_dir}/clean_model_octmnist_n025.pth",
            "organamnist": f"{pretrained_dir}/clean_model_organamnist_n025.pth",
            "pathmnist": f"{pretrained_dir}/clean_model_pathmnist_n025.pth",
            "bloodmnist": f"{pretrained_dir}/clean_model_bloodmnist_n025.pth",
        }

        if dataset in fixed_paths:
            filepath = fixed_paths[dataset]
        else:
            logger.warning(f"No pretrained model available for dataset: {dataset}")
            return False

        try:
            ModelPersistence.load_model(model, filepath)
            return True
        except (FileNotFoundError, RuntimeError) as e:
            logger.warning(f"Could not load pretrained model: {e}")
            return False

    @staticmethod
    def save_gan_model(
        gan_generator: nn.Module,
        saved_models_dir: Union[str, Path],
        filename: str = "gan_model.pth",
    ) -> Path:
        """Save GAN generator model.

        Args:
            gan_generator: GAN generator model
            saved_models_dir: Directory to save model
            filename: Name of file to save

        Returns:
            Path where model was saved
        """
        filepath = Path(saved_models_dir) / filename
        ModelPersistence.save_model(gan_generator, filepath)
        return filepath

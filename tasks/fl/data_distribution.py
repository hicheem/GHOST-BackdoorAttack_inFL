"""Common data distribution utilities for federated learning tasks.

This module provides reusable data sampling methods to eliminate duplication
across dataset-specific federated learning task implementations.
"""

import random
from collections import defaultdict
from typing import Dict, List

import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import SubsetRandomSampler


class DirichletDataSamplingMixin:
    """Mixin class providing Dirichlet distribution sampling for FL tasks.

    This mixin can be added to any FederatedLearningTask subclass to provide
    consistent data sampling functionality across datasets.
    """

    def sample_dirichlet_train_data(
        self,
        no_participants: int,
        alpha: float = 0.9,
        train_dataset: Dataset = None
    ) -> Dict[int, List[int]]:
        """Sample training data indices using Dirichlet distribution.

        Creates non-IID data distribution across participants by sampling
        from a Dirichlet distribution for each class.

        Args:
            no_participants: Number of FL participants
            alpha: Dirichlet distribution parameter (lower = more non-IID)
            train_dataset: Dataset to sample from (uses self.train_dataset if None)

        Returns:
            Dictionary mapping participant ID to list of data indices
        """
        if train_dataset is None:
            train_dataset = self.train_dataset

        # Build class-to-indices mapping
        class_indices = defaultdict(list)
        for ind, (_, label) in enumerate(train_dataset):
            class_indices[label].append(ind)

        # Get class size (assume first class is representative)
        first_class = min(class_indices.keys())
        class_size = len(class_indices[first_class])
        no_classes = len(class_indices)

        # Initialize participant data lists
        per_participant_list = defaultdict(list)

        # Sample data for each class using Dirichlet distribution
        for class_id in range(no_classes):
            # Shuffle indices for this class
            random.shuffle(class_indices[class_id])

            # Sample from Dirichlet to determine how many images each participant gets
            sampled_probabilities = class_size * np.random.dirichlet(
                np.array(no_participants * [alpha])
            )

            # Distribute images to participants based on sampled probabilities
            for user_id in range(no_participants):
                no_imgs = int(round(sampled_probabilities[user_id]))
                sampled_list = class_indices[class_id][:min(len(class_indices[class_id]), no_imgs)]
                per_participant_list[user_id].extend(sampled_list)
                # Remove assigned images from available pool
                class_indices[class_id] = class_indices[class_id][min(len(class_indices[class_id]), no_imgs):]

        return per_participant_list

    def get_train_loader(self, indices: List[int], batch_size: int = None) -> DataLoader:
        """Create training DataLoader for given indices (Dirichlet sampling).

        Args:
            indices: List of dataset indices for this participant
            batch_size: Batch size (uses self.params.batch_size if None)

        Returns:
            DataLoader for the specified indices
        """
        if batch_size is None:
            batch_size = self.params.batch_size

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            sampler=SubsetRandomSampler(indices)
        )
        return train_loader

    def get_train_loader_equal_split(
        self,
        all_indices: List[int],
        participant_id: int,
        batch_size: int = None
    ) -> DataLoader:
        """Create training DataLoader with equal data split (non-Dirichlet).

        Args:
            all_indices: All available dataset indices (should be shuffled)
            participant_id: ID of this participant (0-indexed)
            batch_size: Batch size (uses self.params.batch_size if None)

        Returns:
            DataLoader for the participant's data slice
        """
        if batch_size is None:
            batch_size = self.params.batch_size

        total_participants = self.params.fl_total_participants
        data_len = int(len(self.train_dataset) / total_participants)

        # Get this participant's slice of indices
        start_idx = participant_id * data_len
        end_idx = (participant_id + 1) * data_len
        sub_indices = all_indices[start_idx:end_idx]

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            sampler=SubsetRandomSampler(sub_indices)
        )
        return train_loader

    def create_federated_loaders(
        self,
        use_dirichlet: bool = True,
        alpha: float = 0.9
    ) -> List[DataLoader]:
        """Create training loaders for all FL participants.

        This is a convenience method that handles both Dirichlet and equal split
        data distributions.

        Args:
            use_dirichlet: If True, use Dirichlet sampling; else equal split
            alpha: Dirichlet alpha parameter (only used if use_dirichlet=True)

        Returns:
            List of DataLoaders, one per participant
        """
        no_participants = self.params.fl_total_participants

        if use_dirichlet:
            # Use Dirichlet distribution for non-IID data
            indices_per_participant = self.sample_dirichlet_train_data(
                no_participants,
                alpha=alpha
            )
            train_loaders = [
                self.get_train_loader(indices)
                for participant_id, indices in indices_per_participant.items()
            ]
            # Store for potential later use
            if hasattr(self, 'indices_per_participant'):
                self.indices_per_participant = indices_per_participant
        else:
            # Use equal split
            all_indices = list(range(len(self.train_dataset)))
            random.shuffle(all_indices)
            train_loaders = [
                self.get_train_loader_equal_split(all_indices, participant_id)
                for participant_id in range(no_participants)
            ]

        return train_loaders

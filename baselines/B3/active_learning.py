import torch
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin_min
from tqdm import tqdm
from config import Config
from dataset import DataManager


class ActiveLearner:
    def __init__(self, config: Config, data_manager: DataManager, model):
        """
        Args:
            config: Configuration object.
            data_manager: Instance of DataManager (handles labeled/unlabeled state).
            model: The Classifier (used for embeddings and uncertainty inference).
            device: 'cuda' or 'cpu'.
        """
        self.config = config
        self.device = config.DEVICE
        self.dm = data_manager
        self.model = model

    def _get_pool_embeddings(self):
        """
        Internal helper: Extracts embeddings for all samples currently in the Pool.
        Returns:
            embeddings (np.array): Shape (num_pool_samples, hidden_dim)
            indices (list): The original global indices corresponding to these embeddings.
        """
        self.model.eval()
        self.model.to(self.device)

        # Create a temporary loader for the pool
        pool_loader = self.dm.get_loader(split='pool', batch_size=self.config.INFERENCE_BATCH_SIZE, shuffle=False)
        all_embeddings = []
        all_indices = []

        with torch.no_grad():
            for batch in tqdm(pool_loader, desc="Embeddings", leave=False):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                indices = batch['index'].tolist()

                # Use the custom get_embeddings method from your Classifier
                embs = self.model.get_embeddings(input_ids, attention_mask)

                all_embeddings.append(embs.cpu().numpy())
                all_indices.extend(indices)

        if len(all_embeddings) == 0:
            return np.array([]), []

        return np.concatenate(all_embeddings, axis=0), all_indices

    def seed_with_clustering(self):
        """
        Stage 1: Clustering Initialization.
        1. Extract embeddings for the unlabeled pool.
        2. Run K-Means.
        3. Select the sample closest to each cluster center.
        4. Move these samples to the Labeled set.
        """
        embeddings, pool_indices = self._get_pool_embeddings()

        if len(pool_indices) == 0:
            return

        num_labels = self.dm.get_num_labels()
        k = self.config.K_MEANS_FACTOR * num_labels

        # Ensure we don't ask for more clusters than data points
        k = min(k, len(pool_indices))
        kmeans = MiniBatchKMeans(
            n_clusters=k,
            random_state=self.config.SEED, 
            batch_size=1024,
            n_init="auto"
        )
        kmeans.fit(embeddings)

        # Find the sample closest to each centroid
        closest_indices_local, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, embeddings)

        # Map back to global DataFrame indices
        selected_global_indices = [pool_indices[i] for i in closest_indices_local]

        # Remove duplicates if any (though unlikely with unique centroids)
        selected_global_indices = list(set(selected_global_indices))

        # Move to labeled set
        self.dm.move_to_labeled(selected_global_indices)
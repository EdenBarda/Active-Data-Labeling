import torch
import torch.nn.functional as F
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy import sparse
from scipy.sparse.linalg import bicgstab
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin_min
from tqdm import tqdm
from config import Config
from dataset import DataManager, prefetch_batches
from sklearn.semi_supervised import LabelPropagation
from sklearn.calibration import IsotonicRegression
from sklearn.neighbors import NearestNeighbors


def _solve_label_propagation(transition_matrix, labels, max_iter):
    labeled_mask = labels != -1
    classes = np.unique(labels[labeled_mask])
    distributions = np.zeros((len(labels), len(classes)), dtype=np.float64)

    labeled_positions = np.flatnonzero(labeled_mask)
    labeled_classes = np.searchsorted(classes, labels[labeled_mask])
    distributions[labeled_positions, labeled_classes] = 1.0

    unlabeled_positions = np.flatnonzero(~labeled_mask)
    if len(unlabeled_positions) > 0:
        system_matrix = (
            sparse.eye(len(unlabeled_positions), format='csr')
            - transition_matrix[unlabeled_positions][:, unlabeled_positions]
        )
        boundary = (
            transition_matrix[unlabeled_positions][:, labeled_positions]
            @ distributions[labeled_positions]
        )

        propagated = np.empty_like(boundary)
        for class_idx in range(len(classes)):
            propagated[:, class_idx], info = bicgstab(
                system_matrix,
                boundary[:, class_idx],
                rtol=1e-8,
                atol=1e-10,
                maxiter=max_iter,
            )
            if info != 0 or not np.isfinite(propagated[:, class_idx]).all():
                raise RuntimeError(f"Label propagation solver failed with status {info}")

        distributions[unlabeled_positions] = np.maximum(propagated, 0.0)

    normalizer = distributions.sum(axis=1, keepdims=True)
    normalizer[normalizer == 0] = 1
    distributions /= normalizer
    transduction = classes[np.argmax(distributions, axis=1)]
    return distributions, transduction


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
        self.model = model.to(self.device)
        self._cached_entropies = None
        self._all_batches = None

    def _get_pool_embeddings(self):
        """
        Internal helper: Extracts embeddings for all samples currently in the Pool.
        Returns:
            embeddings (np.array): Shape (num_pool_samples, hidden_dim)
            indices (list): The original global indices corresponding to these embeddings.
        """
        self.model.eval()

        # Create a temporary loader for the pool
        pool_loader = self.dm.get_loader(split='pool', batch_size=self.config.INFERENCE_BATCH_SIZE, shuffle=False)
        all_embeddings = []
        all_indices = []
        cache_all_batches = len(self.dm.pool_indices) == len(self.dm.df)
        cached_batches = [] if cache_all_batches else None

        with torch.inference_mode():
            batches = prefetch_batches(
                pool_loader,
                self.device,
                ('input_ids', 'attention_mask'),
            )
            for batch in tqdm(batches, total=len(pool_loader), desc="Embeddings", leave=False):
                if cache_all_batches:
                    cached_batches.append(batch)

                input_ids = batch['input_ids']
                attention_mask = batch['attention_mask']
                embs = self.model.get_embeddings(input_ids, attention_mask)

                all_embeddings.append(embs)
                all_indices.append(batch['index'])

        if len(all_embeddings) == 0:
            return np.array([]), []

        embeddings_matrix = torch.cat(all_embeddings, dim=0).cpu().numpy()
        indices_list = torch.cat(all_indices).cpu().tolist()

        if cache_all_batches:
            self._all_batches = cached_batches
        
        return embeddings_matrix, indices_list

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

    def query_uncertainty_batch(self, n_samples):
        """
        Selects the top N most uncertain (Highest Entropy) samples from the pool.
        """     
        if len(self.dm.pool_indices) == 0:
            return 0

        self.model.eval()

        pool_loader = self.dm.get_loader(split='pool', batch_size=self.config.INFERENCE_BATCH_SIZE, shuffle=False)
        all_entropies = []
        all_indices = []

        with torch.inference_mode():
            for batch in tqdm(pool_loader, desc="Entropy Scan", leave=False):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)

                outputs = self.model(input_ids, attention_mask)
                log_probs = F.log_softmax(outputs.logits, dim=-1)
                probs = torch.exp(log_probs)
                entropy = -(probs * log_probs).sum(dim=-1)

                all_entropies.append(entropy)
                all_indices.append(batch['index'])

        # Sort by Entropy Descending (Highest = Most Uncertain)
        entropies_list = torch.cat(all_entropies).cpu().tolist()
        indices_list = torch.cat(all_indices).cpu().tolist()

        pool_scores = list(zip(indices_list, entropies_list))
        pool_scores.sort(key=lambda x: x[1], reverse=True)

        # Select top N
        selected_data = pool_scores[:n_samples]
        selected_indices = [x[0] for x in selected_data]

        # Label them (Move to Train/Val)
        self.dm.move_to_labeled(selected_indices)
        return len(selected_indices)
    
    def propagate_labels_from_clusters(self):
        """
        Uses sklearn's LabelPropagation to propagate labels from the labeled set.
        Includes Monotonic Calibration (Isotonic Regression) on the validation set 
        to ensure the configured threshold maps to true empirical confidence.
        """
        if len(self.dm.pool_indices) == 0:
            return []

        self.model.eval()

        # 1. Extract embeddings for the ENTIRE dataset (labeled + pool)
        all_loader = self._all_batches
        if all_loader is None:
            all_loader = self.dm.get_loader(
                split='all',
                batch_size=self.config.INFERENCE_BATCH_SIZE,
                shuffle=False,
            )
        all_embeddings = []
        all_entropies = []
        all_indices = []

        with torch.inference_mode():
            batches = prefetch_batches(
                all_loader,
                self.device,
                ('input_ids', 'attention_mask'),
            )
            for batch in tqdm(batches, total=len(all_loader), desc="Global Embeddings for Propagation", leave=False):
                input_ids = batch['input_ids']
                attention_mask = batch['attention_mask']

                embs, logits = self.model.get_embeddings(
                    input_ids,
                    attention_mask,
                    return_logits=True,
                )
                log_probs = F.log_softmax(logits, dim=-1)
                entropies = -(torch.exp(log_probs) * log_probs).sum(dim=-1)
                
                all_embeddings.append(embs)
                all_entropies.append(entropies)
                all_indices.append(batch['index'])

        X = torch.cat(all_embeddings, dim=0).cpu().numpy()
        entropies_array = torch.cat(all_entropies).cpu().numpy()
        all_indices_list = torch.cat(all_indices).cpu().tolist()
        self._cached_entropies = dict(zip(all_indices_list, entropies_array))

        # Both propagation passes use the same samples and KNN parameters.
        # Reuse the graph while returning copies because sklearn normalizes it in place.
        nn_fit = NearestNeighbors(n_neighbors=self.config.N_NEIGHBORS, n_jobs=-1).fit(X)
        affinity_matrix = nn_fit.kneighbors_graph(
            nn_fit._fit_X,
            self.config.N_NEIGHBORS,
            mode='connectivity',
        )
        kernel = lambda _x, _y: affinity_matrix.copy()

        graph_builder = LabelPropagation(kernel=kernel)
        graph_builder.X_ = X
        graph_matrix = graph_builder._build_graph().tocsr()
        row_sums = np.asarray(graph_matrix.sum(axis=1)).ravel()
        inverse_row_sums = np.divide(
            1.0,
            row_sums,
            out=np.ones_like(row_sums),
            where=row_sums != 0,
        )
        transition_matrix = sparse.diags(inverse_row_sums) @ graph_matrix

        # Map global indices to their array positions
        index_to_pos = {global_idx: pos for pos, global_idx in enumerate(all_indices_list)}
        
        # --- 2. Calibration Pass (Isotonic Regression) ---
        # We must hide the validation set from LP during this pass to get its raw confidence
        val_indices = self.dm.val_indices
        train_and_done = self.dm.train_indices
        calibrator = None

        y = np.full(shape=(len(all_indices_list),), fill_value=-1, dtype=int)
        labeled_indices = self.dm.train_indices + self.dm.val_indices

        for idx in labeled_indices:
            if idx in index_to_pos:
                y[index_to_pos[idx]] = self.dm.index_to_label[idx]

        if len(val_indices) > 0:
            y_calib = np.full(shape=(len(all_indices_list),), fill_value=-1, dtype=int)
            for idx in train_and_done:
                if idx in index_to_pos:
                    y_calib[index_to_pos[idx]] = self.dm.index_to_label[idx]

            with ThreadPoolExecutor(max_workers=2) as executor:
                calib_future = executor.submit(
                    _solve_label_propagation,
                    transition_matrix,
                    y_calib,
                    self.config.LP_MAX_ITER,
                )
                model_future = executor.submit(
                    _solve_label_propagation,
                    transition_matrix,
                    y,
                    self.config.LP_MAX_ITER,
                )
                try:
                    calib_distributions, _ = calib_future.result()
                    label_distributions, pseudo_labels = model_future.result()
                except RuntimeError:
                    lp_calib = LabelPropagation(
                        kernel=kernel,
                        max_iter=self.config.LP_MAX_ITER,
                    ).fit(X, y_calib)
                    lp_model = LabelPropagation(
                        kernel=kernel,
                        max_iter=self.config.LP_MAX_ITER,
                    ).fit(X, y)
                    calib_distributions = lp_calib.label_distributions_
                    label_distributions = lp_model.label_distributions_
                    pseudo_labels = lp_model.transduction_

            val_positions = [index_to_pos[idx] for idx in val_indices if idx in index_to_pos]
            
            if val_positions:
                val_dists = calib_distributions[val_positions]
                val_max_probs = np.max(val_dists, axis=1)
                val_preds = np.argmax(val_dists, axis=1)
                
                val_true_labels = [self.dm.index_to_label[idx] for idx in val_indices if idx in index_to_pos]
                val_correct = (val_preds == np.array(val_true_labels)).astype(int)
                
                # Fit Monotonic Calibrator mapping LP max_prob to 0/1 correctness
                calibrator = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
                try:
                    calibrator.fit(val_max_probs, val_correct)
                except Exception as e:
                    # Fallback in case the validation set lacks variance (e.g. all confidences are identical)
                    print(f"Calibration fitting skipped: {e}")
                    calibrator = None
        else:
            try:
                label_distributions, pseudo_labels = _solve_label_propagation(
                    transition_matrix,
                    y,
                    self.config.LP_MAX_ITER,
                )
            except RuntimeError:
                lp_model = LabelPropagation(
                    kernel=kernel,
                    max_iter=self.config.LP_MAX_ITER,
                ).fit(X, y)
                label_distributions = lp_model.label_distributions_
                pseudo_labels = lp_model.transduction_
       
        # --- 3. Filter with Calibrated Confidence ---
        pool_indices = [idx for idx in self.dm.pool_indices if idx in index_to_pos]
        pool_positions = np.fromiter(
            (index_to_pos[idx] for idx in pool_indices),
            dtype=np.intp,
            count=len(pool_indices),
        )
        raw_max_probs = np.max(label_distributions[pool_positions], axis=1)
        calibrated_probs = calibrator.predict(raw_max_probs) if calibrator is not None else raw_max_probs
        accepted_mask = calibrated_probs > self.config.THRESHOLD
        accepted_indices = [idx for idx, accepted in zip(pool_indices, accepted_mask) if accepted]

        for pool_idx, pos, accepted in zip(pool_indices, pool_positions, accepted_mask):
            if accepted:
                self.dm.index_to_label[pool_idx] = pseudo_labels[pos]

        return accepted_indices
    
    def query_density_weighted(self, n_samples):
        """
        Active learning sampling based on Density-Weighted Uncertainty.
        Combines model uncertainty (Entropy) with Graph Centrality (Node Degree)
        using the embeddings to represent the graph structure.
        """
        if len(self.dm.pool_indices) == 0:
            return 0
            
        # Ensure we don't ask for more samples than available in the pool
        n_samples = min(n_samples, len(self.dm.pool_indices))

        self.model.eval()

        all_indices_list = list(self.dm.pool_indices)

        if self._cached_entropies is not None:
            entropies_array = np.fromiter(
                (self._cached_entropies[idx] for idx in all_indices_list),
                dtype=np.float32,
                count=len(all_indices_list),
            )
            self._cached_entropies = None
        else:
            pool_loader = self.dm.get_loader(
                split='pool',
                batch_size=self.config.INFERENCE_BATCH_SIZE,
                shuffle=False,
            )
            all_entropies = []

            with torch.inference_mode():
                batches = prefetch_batches(
                    pool_loader,
                    self.device,
                    ('input_ids', 'attention_mask'),
                )
                for batch in tqdm(batches, total=len(pool_loader), desc="Density-Weighted Scan", leave=False):
                    input_ids = batch['input_ids']
                    attention_mask = batch['attention_mask']

                    outputs = self.model(input_ids, attention_mask)
                    log_probs = F.log_softmax(outputs.logits, dim=-1)
                    probs = torch.exp(log_probs)
                    batch_entropies = -(probs * log_probs).sum(dim=-1)
                    all_entropies.append(batch_entropies)

            entropies_array = torch.cat(all_entropies).cpu().numpy()

        # 2. Calculate Graph Density (Node Degree)
        # A directed KNN graph has exactly n_neighbors outgoing edges per sample,
        # so every node degree is the same constant.
        n_neighbors = min(self.config.N_NEIGHBORS, len(all_indices_list) - 1)
        node_degrees = np.full(
            len(all_indices_list),
            n_neighbors if n_neighbors > 0 else 1,
            dtype=np.float64,
        )

        # 3. Calculate Final Acquisition Score: Uncertainty x Density
        scores = entropies_array * node_degrees

        # 4. Select top N samples
        # Sort indices by score descending and take the top n_samples
        top_local_indices = np.argsort(scores)[::-1][:n_samples]
        selected_global_indices = [all_indices_list[i] for i in top_local_indices]

        # 5. Move to labeled set (Oracle)
        self.dm.move_to_labeled(selected_global_indices)
        
        return len(selected_global_indices)

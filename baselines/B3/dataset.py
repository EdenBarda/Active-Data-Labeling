import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DataCollatorWithPadding
from sklearn.model_selection import train_test_split
from config import Config
from models import get_tokenizer

def prefetch_batches(loader, device, device_keys):
    if not str(device).startswith('cuda'):
        yield from loader
        return

    iterator = iter(loader)
    copy_stream = torch.cuda.Stream(device=device)

    def copy_to_device(batch):
        copied = dict(batch)
        with torch.cuda.stream(copy_stream):
            for key in device_keys:
                copied[key] = batch[key].to(device, non_blocking=True)
        return copied

    try:
        next_batch = copy_to_device(next(iterator))
    except StopIteration:
        return

    while True:
        torch.cuda.current_stream(device).wait_stream(copy_stream)
        current_batch = next_batch
        for key in device_keys:
            current_batch[key].record_stream(torch.cuda.current_stream(device))

        try:
            next_batch = copy_to_device(next(iterator))
        except StopIteration:
            next_batch = None

        yield current_batch
        if next_batch is None:
            break
        
class TextDataset(Dataset):
    """
    Wraps pre-computed tokens and labels for PyTorch.
    """
    def __init__(self, tokens, indices=None, labels=None):
        if indices is None:
            self.indices = []
        else:
            self.indices = indices if isinstance(indices, list) else indices.tolist()

        if labels is None:
            self.labels = []
        else:
            self.labels = [int(l) for l in (labels.tolist() if hasattr(labels, 'tolist') else labels)]

        # tokens is the dictionary returned by tokenizer (input_ids, attention_mask)
        self.tokens = tokens

    def __getitem__(self, idx):
        # Map the dataset index (0..N) to the global dataframe index
        real_idx = self.indices[idx]
        item = {key: torch.tensor(val[real_idx]) for key, val in self.tokens.items()}

        # Default to -1 (common ignore_index) if no label is present for this index
        label_val = -1
        if idx < len(self.labels):
            label_val = self.labels[idx]

        item['labels'] = torch.tensor(label_val, dtype=torch.long)
        item['index'] = real_idx  # Useful for tracking which row this is
        return item

    def __len__(self):
        return len(self.indices)


class DataManager:
    def __init__(self, config: Config):
        self.config = config
        self.df = None
        self.tokens = None

        # Indices tracking
        self.pool_indices = []  # Unlabeled (Available for AL)
        self.train_indices = []  # Labeled (Training set)
        self.val_indices = []  # Labeled (Validation set)
        self.done_indices = []  # For tracking samples that have been labeled by LLM and are not usefull anymore

        # Mapping global index -> label (ground truth or oracle)
        self.index_to_label = {}

        self._load_data()
                                      
    def _load_data(self):
        """
        Loads CSV, cleans it, tokenizes everything upfront.
        """
        filepath = f"{self.config.DATA_DIR}/{self.config.DATA_PATH}" if not self.config.DATA_PATH.startswith(
            self.config.DATA_DIR) else self.config.DATA_PATH

        df = pd.read_csv(filepath)
        df = df.dropna(subset=['input'])
        df['probabilities'] = None
        df['model_pred'] = None
        df['labeled_by'] = None  # 'Oracle' and 'Classifier'

        # Prepare labels
        labels_cat = df[self.config.LLM_MODEL].astype('category').cat
        df['label'] = labels_cat.codes

        # Store absolute truth for evaluation
        self.num_labels = len(df['label'].unique())
        tokenizer = get_tokenizer()
        self.tokens = tokenizer(
            df['input'].tolist(),
            truncation=True,
            padding=False,
            max_length=self.config.MAX_LENGTH,
        )

        # Initial State: Everything is in the pool
        self.pool_indices = df.index.tolist()
        self.df = df

        # Map indices to their ground truth (simulating the Oracle)
        self.index_to_label = df['label'].to_dict()

    def get_auto_labeled_indices(self):
        """
        Returns the global indices of samples that were auto-labeled by the model.
        """
        return self.df[self.df['labeled_by'] == 'Classifier'].index.tolist()

    def remove_from_pool(self, indices: list):
        """
        Removes indices from the pool (used for Auto-Labeling).
        Tags them as 'Classifier'.
        """
        # 1. Remove from pool list
        self.pool_indices = list(set(self.pool_indices) - set(indices))
        
        # 2. Tag them in the DataFrame (CRITICAL for evaluation)
        self.df.loc[indices, 'labeled_by'] = 'Classifier'

    def get_token_dict(self):
        return self.tokens

    def get_num_labels(self):
        return self.num_labels

    def move_to_labeled(self, indices: list):
        """
        Moves indices from Pool -> Train/Val.
        Splits according to Config.TRAIN_SPLIT_RATIO.
        """
        # Remove from pool
        self.pool_indices = list(set(self.pool_indices) - set(indices))

        # Get labels (Simulate asking LLM/Oracle)
        labels = [self.index_to_label[i] for i in indices]

        # Update DataFrame metadata (optional, for debugging/logging)
        for _, idx in enumerate(indices):
            self.df.at[idx, 'labeled_by'] = 'Oracle'

        # Split new data into Train and Val
        if len(indices) <= 1:
            # Just dump the single sample into the training set
            new_train = indices
            new_val = []
        else:
            # Split new data into Train and Val
            new_train, new_val, _, _ = train_test_split(
                indices, labels,
                train_size=self.config.TRAIN_SPLIT_RATIO,
                random_state=self.config.SEED
            )

        # Extend our internal lists
        self.done_indices.extend(self.train_indices)
        self.done_indices.extend(self.val_indices)
        self.train_indices = new_train
        self.val_indices = new_val
        
    def get_dataset(self, split='train'):
            """
            Returns a TextDataset for the requested split.
            Uses the global dataframe to fetch ground truth labels for simulation.
            """
            if split == 'train':
                indices = self.train_indices
            elif split == 'val':
                indices = self.val_indices
            elif split == 'pool':
                indices = self.pool_indices
            elif split == 'all':
                indices = self.df.index.tolist()
            else:
                raise ValueError(f"Unknown split: {split}")

            labels = self.df.loc[indices, 'label'].tolist()

            return TextDataset(self.tokens, indices, labels)

    def get_loader(self, split='train', batch_size=None, shuffle=True):
        """
        Helper to get a DataLoader directly.
        """
        dataset = self.get_dataset(split)

        if batch_size is None:
            # Default to config sizes
            if split == 'train':
                batch_size = self.config.CLASSIFIER_BATCH_SIZE
            else:
                batch_size = self.config.CLASSIFIER_EVAL_BATCH_SIZE

        tokenizer = get_tokenizer()
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.config.NUM_WORKERS,
            collate_fn=data_collator,
            pin_memory=True
        )
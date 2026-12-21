import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import recall_score
from tqdm import tqdm

from config import Config
from dataset import prefetch_batches
from models import Classifier

class Trainer:
    def __init__(self, config: Config):
        self.config = config
        self.device = config.DEVICE

    def train_classifier(self, model: Classifier, train_loader: DataLoader, val_loader: DataLoader = None):
        """
        Trains the ModernBERT Classifier.
        """
        if next(model.parameters()).device != torch.device(self.device):
            model.to(self.device)
        model.train()

        # Optimizer & Scheduler
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config.CLASSIFIER_LR,
            weight_decay=self.config.CLASSIFIER_WEIGHT_DECAY,
        )

        total_steps = len(train_loader) * self.config.CLASSIFIER_MAX_EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=total_steps
        )

        # Early Stopping variables
        best_val = -1.0
        patience_counter = 0
        best_model_state = None

        scaler = torch.amp.GradScaler('cuda', enabled=self.config.USE_FP16)

        for _ in tqdm(range(self.config.CLASSIFIER_MAX_EPOCHS), desc="Classifier Training", leave=False):
            # Training Loop
            model.train()

            batches = prefetch_batches(
                train_loader,
                self.device,
                ('input_ids', 'attention_mask', 'labels'),
            )
            for batch in batches:
                input_ids = batch['input_ids']
                attention_mask = batch['attention_mask']
                labels = batch['labels']

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast('cuda', enabled=self.config.USE_FP16):
                    outputs = model(input_ids, attention_mask, labels=labels)
                    loss = outputs.loss

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

            # Validation Loop
            if val_loader is not None and len(val_loader) > 0:
                val = self.evaluate_classifier(model, val_loader)

                # Check for improvement
                if val > best_val:
                    best_val = val
                    patience_counter = 0
                    best_model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1

                if patience_counter >= self.config.CLASSIFIER_PATIENCE:
                    break
            else:
                # If no validation set (e.g., extremely small initial set), just save latest
                best_model_state = model.state_dict()

        # Load best model back
        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        return model

    def evaluate_classifier(self, model, val_loader):
        """Helper to compute score to evaluate the classifier."""
        model.eval()
        all_preds = []
        all_labels = []

        with torch.inference_mode():
            batches = prefetch_batches(
                val_loader,
                self.device,
                ('input_ids', 'attention_mask', 'labels'),
            )
            for batch in batches:
                input_ids = batch['input_ids']
                attention_mask = batch['attention_mask']
                labels = batch['labels']

                outputs = model(input_ids, attention_mask)
                preds = torch.argmax(outputs.logits, dim=-1)

                all_preds.append(preds)
                all_labels.append(labels)

        # Move to CPU at the very end
        preds_np = torch.cat(all_preds).cpu().numpy()
        labels_np = torch.cat(all_labels).cpu().numpy()

        score = recall_score(labels_np, preds_np, average='macro', zero_division=0)
        return score

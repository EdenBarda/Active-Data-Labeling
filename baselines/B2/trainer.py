import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import recall_score
from tqdm import tqdm

from config import Config
from models import Classifier

class Trainer:
    def __init__(self, config: Config):
        self.config = config
        self.device = config.DEVICE

    def train_classifier(self, model: Classifier, train_loader: DataLoader, val_loader: DataLoader = None):
        """
        Trains the ModernBERT Classifier.
        """
        model.to(self.device)
        model.train()

        # Optimizer & Scheduler
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config.CLASSIFIER_LR,
            weight_decay=self.config.CLASSIFIER_WEIGHT_DECAY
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
            total_loss = 0

            for batch in train_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                optimizer.zero_grad()

                with torch.amp.autocast('cuda', enabled=self.config.USE_FP16):
                    outputs = model(input_ids, attention_mask, labels=labels)
                    loss = outputs.loss

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                total_loss += loss.item()

            # Validation Loop
            if val_loader is not None and len(val_loader) > 0:
                val = self.evaluate_classifier(model, val_loader)

                # Check for improvement
                if val > best_val:
                    best_val = val
                    patience_counter = 0
                    best_model_state = model.state_dict()  # Save best weights in memory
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

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                outputs = model(input_ids, attention_mask)
                logits = outputs.logits
                preds = torch.argmax(logits, dim=-1)

                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        score = recall_score(all_labels, all_preds, average='macro', zero_division=0)
        return score

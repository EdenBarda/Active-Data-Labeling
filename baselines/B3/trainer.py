import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.isotonic import IsotonicRegression
from transformers import get_linear_schedule_with_warmup, DataCollatorWithPadding
from sklearn.metrics import recall_score
from tqdm import tqdm

from config import Config
from models import Classifier, get_tokenizer, Router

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

    def train_router(self, model: Classifier, router: Router, val_dataset):
        """
        Trains the Router.
        1. Run the (frozen) Classifier on the Validation Set.
        2. Generate training data for Router:
           - Input: Logits from Classifier.
           - Label: 1 if Classifier prediction == True Label, 0 otherwise.
           - + Synthetic data.
        3. Train the Router MLP.
        """
        model.eval()
        model.to(self.device)
        router.to(self.device)

        tokenizer = get_tokenizer()
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        # 1. Generate Router Training Data
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.INFERENCE_BATCH_SIZE,
            shuffle=False,
            collate_fn=data_collator)

        router_inputs = []  # Logits
        router_labels = []  # 1 if correct, 0 if wrong

        # Add real validation data
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Generating Router Data", leave=False):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                # Get Logits
                outputs = model(input_ids, attention_mask)
                logits = outputs.logits  # (batch, num_classes)

                # Calculate Correctness
                preds = torch.argmax(logits, dim=-1)
                is_correct = (preds == labels).float()  # (batch,)
                probs = torch.softmax(logits, dim=-1)

                router_inputs.append(probs)
                router_labels.append(is_correct)

        X_train = torch.cat(router_inputs, dim=0)  # (N, num_classes)
        y_train = torch.cat(router_labels, dim=0).unsqueeze(1)  # (N, 1)

        # 2. Add Synthetic Data
        num_classes = X_train.shape[1]

        synthetic_X = []
        synthetic_y = []

        # Case A: Perfect confidence (1.0 at index i) -> Success
        for i in range(num_classes):
            prob = torch.zeros(num_classes)
            prob[i] = 1.0
            synthetic_X.append(prob)
            synthetic_y.append(1.0)

        # Case B: Uniform distribution (1/N) -> Failure
        prob = torch.ones(num_classes) / num_classes
        synthetic_X.append(prob)
        synthetic_y.append(0.0)

        X_syn = torch.stack(synthetic_X).to(self.device)
        y_syn = torch.tensor(synthetic_y).unsqueeze(1).to(self.device)

        # Combine
        X_train = torch.cat([X_train, X_syn], dim=0)
        y_train = torch.cat([y_train, y_syn], dim=0)

        # 3. Train Loop
        perm = torch.randperm(len(X_train))
        split_idx = int(len(X_train) * 0.8)
        train_idx, val_idx = perm[:split_idx], perm[split_idx:]

        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_val, y_val = X_train[val_idx], y_train[val_idx]

        optimizer = optim.Adam(router.parameters(), lr=self.config.ROUTER_LR)
        criterion = nn.BCELoss()  # Since we have Sigmoid in Router model

        best_loss = float('inf')
        patience_counter = 0

        for _ in range(self.config.ROUTER_MAX_EPOCHS):
            router.train()
            optimizer.zero_grad()

            outputs = router(X_tr)
            loss = criterion(outputs, y_tr)
            loss.backward()
            optimizer.step()

            # Validation
            router.eval()
            with torch.no_grad():
                val_outputs = router(X_val)
                val_loss = criterion(val_outputs, y_val)

            if val_loss.item() < best_loss - 1e-6:
                best_loss = val_loss.item()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.config.ROUTER_PATIENCE:
                    break

        # --- Calibration Step ---
        # 1. Get raw predictions on the VALIDATION set again
        # We use the same val set used for early stopping
        router.eval()
        with torch.no_grad():
            raw_scores = router(X_val).cpu().numpy().flatten()
            true_labels = y_val.cpu().numpy().flatten()

        # 2. Fit Isotonic Regression
        # y_min=0, y_max=1 ensures we stay in probability bounds
        iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
        iso_reg.fit(raw_scores, true_labels)

        # 3. Attach to Router
        router.calibrator = iso_reg        
        return router
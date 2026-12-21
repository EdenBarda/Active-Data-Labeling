import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ModernBertForSequenceClassification, AutoTokenizer
from fvcore.nn import FlopCountAnalysis

# Cache tokenizer to avoid reloading
_tokenizer = None


def get_tokenizer(model_name="answerdotai/ModernBERT-base"):
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
    return _tokenizer


class Classifier(nn.Module):
    def __init__(self, model_name, num_labels):
        super(Classifier, self).__init__()
        
        self.total_flops = 0.0  
        self._flops_cache = {}  

        id2label = {i: f"LABEL_{i}" for i in range(num_labels)}
        label2id = {v: k for k, v in id2label.items()}

        self.model = ModernBertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            label2id=label2id,
            id2label=id2label,
            output_hidden_states=False,
            reference_compile=False
        )
        self.config = self.model.config

    def _get_gflops(self, seq_len):
        """Dynamically calculate and cache GFLOPs for a given sequence length."""
        if seq_len not in self._flops_cache:
            device = next(self.parameters()).device
            dummy_input = torch.randint(0, self.config.vocab_size, (1, seq_len)).to(device)
            dummy_mask = torch.ones((1, seq_len), dtype=torch.long).to(device)
            
            # Save the current training mode and switch to eval for clean FLOP tracing
            was_training = self.model.training
            self.model.eval()
            
            with torch.no_grad():
                flops = FlopCountAnalysis(self.model, (dummy_input, dummy_mask))
                flops.unsupported_ops_warnings(False)
                
                import logging
                logging.getLogger("fvcore").setLevel(logging.ERROR) # Suppress fvcore spam
                
                self._flops_cache[seq_len] = flops.total() / 1e9
            
            # Restore the model to its original mode (train or eval)
            self.model.train(was_training)
            
        return self._flops_cache[seq_len]

    def forward(self, input_ids, attention_mask, labels=None):
        batch_size, seq_len = input_ids.shape
        batch_gflops = self._get_gflops(seq_len) * batch_size
        
        if self.training:
            # Training takes approx 3x FLOPs (Forward + Backward + Optimizer step)
            self.total_flops += batch_gflops * 3
        else:
            self.total_flops += batch_gflops

        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

    def get_embeddings(self, input_ids, attention_mask, normalize=True, pooling='mean', return_logits=False):
        batch_size, seq_len = input_ids.shape
        batch_gflops = self._get_gflops(seq_len) * batch_size
        self.total_flops += batch_gflops

        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )

        last_hidden_state = outputs.hidden_states[-1]

        if pooling == 'cls':
            embeddings = last_hidden_state[:, 0, :]
        elif pooling == 'mean':
            input_mask = attention_mask.unsqueeze(-1).bool()
            sum_embeddings = torch.sum(last_hidden_state.masked_fill(~input_mask, 0.0), 1)
            sum_mask = torch.clamp(input_mask.sum(1), min=1e-9)
            embeddings = sum_embeddings / sum_mask
        elif pooling == 'max':
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).bool()
            last_hidden_state[~input_mask_expanded] = -1e9
            embeddings = torch.max(last_hidden_state, 1)[0]
        else:
            raise ValueError(f"Unknown pooling strategy: {pooling}")
        
        if normalize:
            embeddings = F.normalize(embeddings, p=2, dim=1)

        if return_logits:
            return embeddings, outputs.logits
        return embeddings

    def save_pretrained(self, path):
        self.model.save_pretrained(path)

    @classmethod
    def from_pretrained(cls, path, num_labels):
        instance = cls("answerdotai/ModernBERT-base", num_labels)
        instance.model = ModernBertForSequenceClassification.from_pretrained(
            path,
            reference_compile=False
        )
        return instance


class Router(nn.Module):
    """
    Binary classifier to decide between Model (1) and Oracle (0).
    Input: Logits from the Classifier.
    """

    def __init__(self, input_dim, hidden_dim=64):
        """
        Args:
            input_dim: Should match num_labels (size of logits vector)
            hidden_dim: Size of internal hidden layer
        """
        super(Router, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            # Output Sigmoid probabilities to align with BCELoss in training and for easier interpretation.
            nn.Sigmoid()
        )
        self.calibrator = None

    def forward(self, x):
        return self.model(x)
    
    def predict_calibrated(self, x):
        """
        Returns calibrated probabilities.
        """
        # Get raw scores (on CPU/Numpy for sklearn)
        raw_scores = self.forward(x).detach().cpu().numpy().flatten()
        
        if self.calibrator is None:
            return torch.tensor(raw_scores, device=x.device)
            
        # Apply Isotonic Regression mapping
        calibrated_probs = self.calibrator.predict(raw_scores)
        return torch.tensor(calibrated_probs, device=x.device, dtype=torch.float32)
import torch
import torch.nn as nn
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
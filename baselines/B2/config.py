import torch
from dataclasses import dataclass
from transformers import logging as transformers_logging
transformers_logging.set_verbosity_error()

@dataclass
class Config:
    # 1. Paths & Environment
    DATA_DIR: str = "data"
    INFO_PATH: str = "data/info.csv"
    LLM_MODEL: str = "GPT-5-mini"  # Options: 'GPT-5', 'GPT-5-mini', 'Qwen2.5-72B-Instruct-AWQ', 'Qwen3.8-27B'
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    SEED: int = 42
    NUM_WORKERS: int = 0

    # 2. Model Architecture
    MODEL_NAME: str = "answerdotai/ModernBERT-base"
    MAX_LENGTH: int = 256 # Tokenizer settings

    # 3. Classifier Training
    CLASSIFIER_MAX_EPOCHS: int = 100
    CLASSIFIER_BATCH_SIZE: int = 256
    CLASSIFIER_EVAL_BATCH_SIZE: int = 256
    CLASSIFIER_LR: float = 1e-5
    CLASSIFIER_WEIGHT_DECAY: float = 0.0
    CLASSIFIER_PATIENCE: int = 10  # early_stopping
    USE_FP16: bool = True
    INFERENCE_BATCH_SIZE: int = 1024
    MAX_ITERATIONS: int = 30
    TRAIN_SPLIT_RATIO: float = 0.85
    INITIAL_SAMPLE_SIZE: int = 500
    TARGET_ACCURACY: float = 0.90
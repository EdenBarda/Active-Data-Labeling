import torch
from dataclasses import dataclass
from transformers import logging as transformers_logging
transformers_logging.set_verbosity_error()

@dataclass
class Config:
    # 1. Paths & Environment
    INFO_PATH: str = "data/info.csv"
    LLM_MODEL: str = "GPT-5-mini"  # Options: 'GPT-5', 'GPT-5-mini', 'Qwen2.5-72B-Instruct-AWQ', 'Qwen3.8-27B'
    DATA_DIR: str = "data"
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
    CLASSIFIER_PATIENCE: int = 5  # early_stopping
    USE_FP16: bool = True
    THRESHOLD: float = 0.8
    LP_MAX_ITER: int = 50000
    INFERENCE_BATCH_SIZE: int = 1024

    # 4. Active Learning & Clustering
    MAX_ITERATIONS: int = 5 
    K_MEANS_FACTOR: int = 300
    TRAIN_SPLIT_RATIO: float = 0.9
    N_NEIGHBORS: int = 15
    ACTIVE_LEARNING_PATIENCE: int = 4   # Number of consecutive iterations to wait
    ACTIVE_LEARNING_MINIMUM: int = 250   # Minimum new tags required to reset patience
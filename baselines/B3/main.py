import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
import copy
from evaluator import evaluate_whole_system
from tqdm import tqdm
from config import Config
from dataset import DataManager
from models import Classifier, Router
from active_learning import ActiveLearner
from trainer import Trainer
import argparse
import random
import numpy as np
import pandas as pd

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

def run_pipeline(data_file: str, config: Config, cost_of_llm: float):
    set_seed(config.SEED)
    config.DATA_PATH = data_file

    data_manager = DataManager(config)
    num_labels = data_manager.get_num_labels()

    # Initialize Model & Components
    model = Classifier(config.MODEL_NAME, num_labels)
    router = Router(input_dim=num_labels, hidden_dim=config.ROUTER_HIDDEN_DIM)
    al_agent = ActiveLearner(config, data_manager, model)
    trainer = Trainer(config)
    auto_labeled_per_iteration = []

    # --- Warm-up Traning ---
    # a. Clustering Selection
    al_agent.seed_with_clustering()

    # b. Train on Warm-up data
    train_loader = data_manager.get_loader('train')
    val_loader = data_manager.get_loader('val')
    model = trainer.train_classifier(model, train_loader, val_loader)

    # c. save basic model
    base_model_state = copy.deepcopy(model.state_dict())

    # --- Iterative Active Learning Loop ---
    for _ in tqdm(range(config.MAX_ITERATIONS), desc="Active Learning Loop", leave=False):
        
        # --- Clustering Sampling (Oracle) ---
        # Calculate expected K to check if we will exhaust the pool
        k = config.K_MEANS_FACTOR * num_labels
        
        # Limit to available pool and check for early stop
        if k >= len(data_manager.pool_indices):
            al_agent.seed_with_clustering()
            break
        else:
            al_agent.seed_with_clustering()
        # -------------------------------------------------

        # Train Classifer
        # Reset to the basic state before Active learning
        model.load_state_dict(base_model_state)

        # Train on the new train-set
        train_loader = data_manager.get_loader('train')
        val_loader = data_manager.get_loader('val')
        model = trainer.train_classifier(model, train_loader, val_loader)

        # Train Router
        val_dataset = data_manager.get_dataset('val')
        router = trainer.train_router(model, router, val_dataset) # Handles the freezing and synthetic data generation.

        # Labeling with Classifier (Auto-Labeling)
        pool_loader = data_manager.get_loader('pool', batch_size=config.INFERENCE_BATCH_SIZE, shuffle=False)
        
        accepted_indices = []
        
        model.eval()
        router.eval()
        model.to(config.DEVICE)
        router.to(config.DEVICE)
        
        with torch.no_grad():
            for batch in tqdm(pool_loader, desc="Auto-Labeling Inference", leave=False):
                input_ids = batch['input_ids'].to(config.DEVICE)
                attention_mask = batch['attention_mask'].to(config.DEVICE)
                indices = batch['index'].tolist()
                
                # Model Probabilities
                outputs = model(input_ids, attention_mask)
                probs = torch.softmax(outputs.logits, dim=-1)
                
                # Router Scores (Calibrated)
                router_scores = router.predict_calibrated(probs)
                
                # router_scores can be a scalar if batch=1, ensure iterable
                if router_scores.dim() == 0: router_scores = router_scores.unsqueeze(0)
                
                # Filter by router threshold
                for i, score in enumerate(router_scores):
                    if score.item() > config.ROUTER_THRESHOLD:
                        accepted_indices.append(indices[i])
        
        # Track the count for this iteration
        auto_labeled_per_iteration.append(len(accepted_indices))

        # Remove accepted samples from Pool
        if accepted_indices:
            data_manager.remove_from_pool(accepted_indices)

    if len(data_manager.pool_indices) > 0:
        # LLM do the rest
        data_manager.move_to_labeled(data_manager.pool_indices)

    # Capture total operational FLOPs before benchmarking
    cumulative_flops = model.total_flops

    # --- Evaluation ---
    coverage, accuracy, recall = evaluate_whole_system(data_manager, model, config)

    all_data = len(data_manager.df)
    n_auto = len(data_manager.get_auto_labeled_indices())
    n_llm = all_data - n_auto

    if n_auto > 0:
        flops = cumulative_flops / n_auto
    else:
        flops = 0.0

    fr = 1.0 - ((n_llm * cost_of_llm + n_auto * flops) / (all_data * cost_of_llm))

    return coverage, accuracy, recall, fr

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set hyperparameters from bash script")
    parser.add_argument("--router_threshold", type=float, default=0.95, help="Router threshold value")
    parser.add_argument("--test", action="store_true", help="Run in test mode")
    args = parser.parse_args()

    N_RUNS = 3
    val_tasks = [f"val_{i:02}" for i in range(1, 11)]
    test_tasks = [f"test_{i:02}" for i in range(1, 46)]
    config = Config(ROUTER_THRESHOLD=args.router_threshold)

    llm_cost_col_map = {
        "GPT-5": "AvgGFLOPs GPT-5",
        "GPT-5-mini": "AvgGFLOPs GPT-5-mini",
        "Qwen2.5-72B": "AvgGFLOPs Qwen2.5-72B-Instruct-AWQ",
        "Qwen2.5-72B-Instruct-AWQ": "AvgGFLOPs Qwen2.5-72B-Instruct-AWQ",
        "Qwen3.8-27B": "AvgGFLOPs Qwen3.8-27B",
    }
    info_df = pd.read_csv(config.INFO_PATH)
    llm_cost_col = llm_cost_col_map[config.LLM_MODEL]

    parameters_text = (
        f"n={N_RUNS}, k={config.K_MEANS_FACTOR}, split={config.TRAIN_SPLIT_RATIO}, "
        f"iterations={config.MAX_ITERATIONS}. router: threshold={config.ROUTER_THRESHOLD}, "
        f"patience={config.ROUTER_PATIENCE}, lr={config.ROUTER_LR}, hidden dim={config.ROUTER_HIDDEN_DIM}. "
        f"classifier: lr={config.CLASSIFIER_LR}, patience={config.CLASSIFIER_PATIENCE}:"
    )
    print(parameters_text)

    task_cov_means, task_cov_stds = [], []
    task_acc_means, task_acc_stds = [], []
    task_rec_means, task_rec_stds = [], []
    task_fr_means, task_fr_stds = [], []

    base_seed = config.SEED
    tasks = test_tasks

    for task in tasks:
        cost_of_llm = float(info_df.loc[info_df["ID"] == task, llm_cost_col].iloc[0])

        cov_runs, acc_runs, rec_runs, fr_runs = [], [], [], []

        for run in tqdm(range(N_RUNS), desc="Runs", leave=False):
            run_config = copy.deepcopy(config)
            run_config.SEED = base_seed + run

            filename = f"{task}.csv"
            coverage, accuracy, recall, fr = run_pipeline(filename, run_config, cost_of_llm)

            cov_runs.append(coverage)
            acc_runs.append(accuracy)
            rec_runs.append(recall)
            fr_runs.append(fr)

        ddof = 1 if N_RUNS > 1 else 0
        cov_m, cov_s = np.mean(cov_runs), np.std(cov_runs, ddof=ddof)
        acc_m, acc_s = np.mean(acc_runs), np.std(acc_runs, ddof=ddof)
        rec_m, rec_s = np.mean(rec_runs), np.std(rec_runs, ddof=ddof)
        fr_m, fr_s = np.mean(fr_runs), np.std(fr_runs, ddof=ddof)

        task_cov_means.append(cov_m); task_cov_stds.append(cov_s)
        task_acc_means.append(acc_m); task_acc_stds.append(acc_s)
        task_rec_means.append(rec_m); task_rec_stds.append(rec_s)
        task_fr_means.append(fr_m);   task_fr_stds.append(fr_s)

        task_text = (
            f"{task}: "
            f"Cov: {cov_m:.2%} ± {cov_s:.2%}, "
            f"Acc: {acc_m:.2%} ± {acc_s:.2%}, "
            f"Macro-Recall: {rec_m:.2%} ± {rec_s:.2%}, "
            f"FR: {fr_m:.1%} ± {fr_s:.1%}"
        )
        print(task_text)

    task_ddof = 1 if len(tasks) > 1 else 0
    results_text = (
        f"\nResults Over all Tasks (Inter-task Mean ± SD | Intra-task SD):\n"
        f"Cov:          {np.mean(task_cov_means):.1%} ± {np.std(task_cov_means, ddof=task_ddof):.1%} | ± {np.mean(task_cov_stds):.1%}\n"
        f"Acc:          {np.mean(task_acc_means):.1%} ± {np.std(task_acc_means, ddof=task_ddof):.1%} | ± {np.mean(task_acc_stds):.1%}\n"
        f"Macro-Recall: {np.mean(task_rec_means):.1%} ± {np.std(task_rec_means, ddof=task_ddof):.1%} | ± {np.mean(task_rec_stds):.1%}\n"
        f"FR:       {np.mean(task_fr_means):.1%} ± {np.std(task_fr_means, ddof=task_ddof):.1%} | ± {np.mean(task_fr_stds):.1%}\n"
    )
    print(results_text)
import torch
from sklearn.metrics import accuracy_score, recall_score
from transformers import DataCollatorWithPadding
from dataset import prefetch_batches
from models import get_tokenizer

def evaluate_whole_system(data_manager, model, config):
    """
    Evaluates the Hybrid System on the ENTIRE dataset.
    """
    # 1. Setup Ground Truth for EVERY sample
    # We start by assuming the system is perfect (copy ground truth)
    # This covers all the 'Oracle' samples automatically.
    all_true_labels = data_manager.df['label'].to_numpy()
    system_preds = all_true_labels.copy() 

    # 2. Update predictions for 'Auto-Labeled' samples
    # For these samples, the system used the Model, so we must insert the Model's actual predictions.
    auto_indices = data_manager.get_auto_labeled_indices()
    
    if len(auto_indices) > 0:       
        # Create a dataset/loader for just the auto-labeled part
        # We rely on the DataManager to fetch the tokens for these indices
        dataset_auto = data_manager.get_dataset('all') # Start with all
        dataset_auto.indices = auto_indices            # Filter to just auto
        # We need the labels just for the DataLoader format, though we won't use them for inference
        dataset_auto.labels = data_manager.df.loc[auto_indices, 'label'].tolist()

        tokenizer = get_tokenizer()
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        loader = torch.utils.data.DataLoader(
            dataset_auto, 
            batch_size=config.INFERENCE_BATCH_SIZE, 
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            collate_fn=data_collator
        )

        model.eval()
        if next(model.parameters()).device != torch.device(config.DEVICE):
            model.to(config.DEVICE)
        
        auto_preds_list = []
        
        with torch.inference_mode():
            batches = prefetch_batches(
                loader,
                config.DEVICE,
                ('input_ids', 'attention_mask'),
            )
            for batch in batches:
                input_ids = batch['input_ids']
                attention_mask = batch['attention_mask']
                
                outputs = model(input_ids, attention_mask)
                preds = torch.argmax(outputs.logits, dim=-1)
                auto_preds_list.append(preds) # Append tensor
        
        if len(auto_indices) > 0:
            # Concat and transfer once
            system_preds[auto_indices] = torch.cat(auto_preds_list).cpu().numpy()

    # --- Metrics Calculation ---
    
    # Coverage: Percentage of samples NOT sent to Oracle
    total_samples = len(data_manager.df)

    if total_samples > 0:
        coverage = len(auto_indices) / total_samples
        accuracy = accuracy_score(all_true_labels, system_preds)
        recall = recall_score(all_true_labels, system_preds, average='macro', zero_division=0)
    else:
        coverage = 0.0
        accuracy = 0.0
        recall = 0.0

    return coverage, accuracy, recall

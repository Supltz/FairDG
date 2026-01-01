import argparse
import json
import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from datasets import JigsawDataset, CelebADataset, AffectNetDataset
from metrics import (
    compute_eod_eo,
    compute_pareto_front,
    normalize_pareto,
    select_global_criterion
)
from models import (
    ConditionalResNet18,
    ConditionalSwinBase,
    ConditionalSentenceBERTClassifier
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_test_loader(dataset_name, config):
    if dataset_name == "celeba":
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        dataset = CelebADataset(
            config["csv_path"],
            config["image_root"],
            "test",
            transform
        )
    elif dataset_name == "affectnet":
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        dataset = AffectNetDataset(
            config["csv_path"],
            config["image_root"],
            "test",
            transform
        )
    elif dataset_name == "jigsaw":
        dataset = JigsawDataset(config["csv_path"], "test")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=False
    )


def build_model(dataset_name, num_classes):
    if dataset_name == "celeba":
        return ConditionalResNet18(num_classes)
    if dataset_name == "affectnet":
        return ConditionalSwinBase(num_classes)
    if dataset_name == "jigsaw":
        return ConditionalSentenceBERTClassifier(num_classes)
    raise ValueError(f"Unknown dataset: {dataset_name}")


def evaluate(model, loader, num_classes, group_col, lambda_val, desc):
    model.eval()
    total_correct = 0
    total = 0
    group_values = loader.dataset.df[group_col].tolist()
    group_list = sorted({str(g) for g in group_values})
    cond_counts = {}
    pred_counts = {}
    sample_idx = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, leave=False):
            if isinstance(batch, dict):
                logits = model(
                    batch["input_ids"].to(DEVICE),
                    batch["attention_mask"].to(DEVICE),
                    lambda_val
                )
                labels = batch["label"].to(DEVICE)
            else:
                inputs, labels = batch
                logits = model(inputs.to(DEVICE), lambda_val)
                labels = labels.to(DEVICE)

            preds = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total += labels.size(0)

            batch_groups = group_values[sample_idx:sample_idx + labels.size(0)]
            sample_idx += labels.size(0)
            for label, pred, group in zip(labels, preds, batch_groups):
                label_idx = int(label.item())
                pred_idx = int(pred.item())
                group_key = str(group)
                cond_counts.setdefault(label_idx, {}).setdefault(group_key, 0)
                pred_counts.setdefault(label_idx, {}).setdefault(group_key, {})
                cond_counts[label_idx][group_key] += 1
                pred_counts[label_idx][group_key][pred_idx] = (
                    pred_counts[label_idx][group_key].get(pred_idx, 0) + 1
                )

    eod, eo = compute_eod_eo(cond_counts, pred_counts, group_list, num_classes)
    return {
        "Accuracy": total_correct / total if total else 0.0,
        "total_samples": total,
        "eod": eod,
        "eo": eo,
        "group_column": group_col,
        "groups": group_list
    }

def build_lambda_grid():
    return [i / 100.0 for i in range(1, 100)]



def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["celeba", "affectnet", "jigsaw"]
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to model checkpoint; defaults to {dataset}_best.pt"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size from config.yaml"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to save test results JSON"
    )
    args = parser.parse_args()

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)[args.dataset]

    if args.batch_size is not None:
        config["batch_size"] = args.batch_size

    checkpoint_path = args.checkpoint or f"{args.dataset}_best.pt"
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = build_model(args.dataset, config["num_classes"]).to(DEVICE)
    state = torch.load(checkpoint_path, map_location=DEVICE)
    if any(key.startswith("module.") for key in state.keys()):
        state = {
            key.replace("module.", "", 1): value
            for key, value in state.items()
        }
    model.load_state_dict(state)

    group_col = {
            "celeba": "gender_x_age",
            "affectnet": "race",
            "jigsaw": "gender_related_terms"
        }[args.dataset]
    loader = build_test_loader(args.dataset, config)
    if not hasattr(loader.dataset, "df"):
        raise ValueError("Dataset does not expose a dataframe for group lookup.")
    if group_col not in loader.dataset.df.columns:
        raise ValueError(
            f"Group column '{group_col}' not found in dataset. "
            f"Available: {list(loader.dataset.df.columns)}"
        )
    lambda_grid = build_lambda_grid()
    all_results = []
    for lambda_val in lambda_grid:
        desc = f"{args.dataset.upper()} | lambda={lambda_val:.2f}"
        metrics = evaluate(
            model,
            loader,
            config["num_classes"],
            group_col,
            lambda_val,
            desc
        )
        all_results.append(
            {
                "lambda": lambda_val,
                **metrics
            }
        )

    solutions_eod = [
        {
            "lambda": r["lambda"],
            "V": r["eod"],
            "U": r["Accuracy"]
        }
        for r in all_results
    ]
    solutions_eo = [
        {
            "lambda": r["lambda"],
            "V": r["eo"],
            "U": r["Accuracy"]
        }
        for r in all_results
    ]
    pareto_eod = compute_pareto_front(solutions_eod)
    pareto_eo = compute_pareto_front(solutions_eo)
    pareto_eod_norm = normalize_pareto(pareto_eod)
    pareto_eo_norm = normalize_pareto(pareto_eo)
    selected_eod = select_global_criterion(pareto_eod_norm)
    selected_eo = select_global_criterion(pareto_eo_norm)

    results_by_lambda = {r["lambda"]: r for r in all_results}
    best_selected = None
    if selected_eod is not None:
        best_selected = selected_eod
    if selected_eo is not None:
        if best_selected is None or selected_eo["U"] > best_selected["U"]:
            best_selected = selected_eo
    selected_point = None
    if best_selected is not None:
        selected_metrics = results_by_lambda.get(best_selected["lambda"])
        if selected_metrics is not None:
            selected_point = {
                "Accuracy": selected_metrics["Accuracy"],
                "eod": selected_metrics["eod"],
                "eo": selected_metrics["eo"]
            }

    output_path = args.output or f"{args.dataset}_test_results.json"
    with open(output_path, "w") as f:
        json.dump(
            {
                "dataset": args.dataset,
                "checkpoint": checkpoint_path,
                "selected_point": selected_point
            },
            f,
            indent=2
        )



if __name__ == "__main__":
    main()

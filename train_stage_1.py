import argparse
import time
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import wandb

from datasets import (
    JigsawDataset,
    CelebADataset,
    AffectNetDataset
)
from models import (
    build_resnet18,
    build_swin_base,
    SentenceBERTClassifier
)


def pick_cuda_device():
    if not torch.cuda.is_available():
        return torch.device("cpu"), []
    device_count = torch.cuda.device_count()
    free_mem = []
    for idx in range(device_count):
        free_bytes, _total = torch.cuda.mem_get_info(idx)
        free_mem.append((free_bytes, idx))
    free_mem.sort(reverse=True)
    best_idx = free_mem[0][1]
    device_ids = [best_idx] + [i for i in range(device_count) if i != best_idx]
    return torch.device(f"cuda:{best_idx}"), device_ids


def build_model(dataset_name, num_classes):
    if dataset_name == "celeba":
        return build_resnet18(num_classes)
    if dataset_name == "affectnet":
        return build_swin_base(num_classes)
    if dataset_name == "jigsaw":
        return SentenceBERTClassifier(num_classes)
    raise ValueError(f"Unknown dataset: {dataset_name}")


def save_checkpoint(model, path):
    module = model.module if isinstance(model, nn.DataParallel) else model
    torch.save(module.state_dict(), path)


def train_encoder(
    model,
    loader,
    optimizer,
    config,
    device,
    label_key,
    run_name,
    checkpoint_path
):
    criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")
    patience = int(config.get("patience", 5))
    min_delta = float(config.get("min_delta", 0.0))
    patience_counter = 0

    wandb.init(
        project="fairness-benchmarks",
        name=run_name,
        config=config
    )

    for epoch in range(1, config["epochs"] + 1):
        start_time = time.time()
        model.train()
        train_loss = 0.0
        total = 0

        for batch in tqdm(loader, desc="Train", leave=False):
            optimizer.zero_grad()
            if isinstance(batch, dict):
                outputs = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device)
                )
                labels = batch[label_key].to(device)
            else:
                if len(batch) < 3:
                    raise ValueError("Batch missing domain/sensitive labels.")
                inputs = batch[0].to(device)
                labels = batch[2] if label_key == "domain" else batch[3]
                labels = labels.to(device)
                outputs = model(inputs)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        train_loss = train_loss / total if total else 0.0
        epoch_time = time.time() - start_time

        wandb.log({
            "epoch": epoch,
            "train/loss": train_loss,
            "epoch_time": epoch_time
        })

        print(
            f"[{run_name} | Epoch {epoch}] "
            f"Train Loss: {train_loss:.4f}"
        )

        if train_loss < best_loss - min_delta:
            best_loss = train_loss
            patience_counter = 0
            save_checkpoint(model, checkpoint_path)
            wandb.save(checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    wandb.finish()


# =========================================================
# Main entry
# =========================================================

def main(dataset_name):
    with open("config.yaml", "r") as f:
        base_config = yaml.safe_load(f)[dataset_name]
    stage1 = base_config.get("stage1", {})
    config = {**base_config, **stage1}
    for key in ("learning_rate", "momentum", "weight_decay"):
        if key in config:
            config[key] = float(config[key])

    domain_cols = {
        "celeba": "hairstyle",
        "affectnet": "age_regroup",
        "jigsaw": "toxicity_type"
    }
    sensitive_cols = {
        "celeba": "gender_x_age",
        "affectnet": "race",
        "jigsaw": "gender_related_terms"
    }

    device, device_ids = pick_cuda_device()
    if device.type == "cuda":
        print(f"Using device {device} (available GPUs: {len(device_ids)})")
    else:
        print("Using CPU")

    # -------------------- Dataset & Loader --------------------
    if dataset_name == "celeba":
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        train_dataset = CelebADataset(
            config["csv_path"],
            config["image_root"],
            "train",
            transform,
            include_domain=True,
            domain_col=domain_cols[dataset_name],
            include_sensitive=True,
            sensitive_col=sensitive_cols[dataset_name]
        )
    elif dataset_name == "affectnet":
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        train_dataset = AffectNetDataset(
            config["csv_path"],
            config["image_root"],
            "train",
            transform,
            include_domain=True,
            domain_col=domain_cols[dataset_name],
            include_sensitive=True,
            sensitive_col=sensitive_cols[dataset_name]
        )
    elif dataset_name == "jigsaw":
        train_dataset = JigsawDataset(
            config["csv_path"],
            "train",
            augment=False,
            include_domain=True,
            domain_col=domain_cols[dataset_name],
            include_sensitive=True,
            sensitive_col=sensitive_cols[dataset_name]
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    loader = DataLoader(
        train_dataset,
        batch_size=config.get("batch_size", base_config["batch_size"]),
        shuffle=True
    )

    num_domains = len(train_dataset.domain_map)
    num_sensitive = len(train_dataset.sensitive_map)

    # -------------------- Domain Encoder --------------------
    domain_model = build_model(dataset_name, num_domains).to(device)
    if device.type == "cuda" and len(device_ids) > 1:
        domain_model = nn.DataParallel(
            domain_model,
            device_ids=device_ids,
            output_device=device_ids[0]
        )

    domain_optimizer = torch.optim.SGD(
        domain_model.parameters(),
        lr=config["learning_rate"],
        momentum=config["momentum"],
        weight_decay=config["weight_decay"]
    )

    train_encoder(
        domain_model,
        loader,
        domain_optimizer,
        config,
        device,
        "domain",
        f"{dataset_name}-domain-encoder",
        f"{dataset_name}_domain_encoder.pt"
    )

    # -------------------- Sensitive Encoder --------------------
    sensitive_model = build_model(dataset_name, num_sensitive).to(device)
    if device.type == "cuda" and len(device_ids) > 1:
        sensitive_model = nn.DataParallel(
            sensitive_model,
            device_ids=device_ids,
            output_device=device_ids[0]
        )

    sensitive_optimizer = torch.optim.SGD(
        sensitive_model.parameters(),
        lr=config["learning_rate"],
        momentum=config["momentum"],
        weight_decay=config["weight_decay"]
    )

    train_encoder(
        sensitive_model,
        loader,
        sensitive_optimizer,
        config,
        device,
        "sensitive",
        f"{dataset_name}-sensitive-encoder",
        f"{dataset_name}_sensitive_encoder.pt"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["celeba", "affectnet", "jigsaw"]
    )
    args = parser.parse_args()

    main(args.dataset)

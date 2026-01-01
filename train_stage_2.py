import argparse
import os
import random
import time
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm
import wandb

from datasets import (
    JigsawDataset,
    CelebADataset,
    AffectNetDataset
)
from surrogates import (
    conditional_distance_correlation,
    conditional_distance_correlation_joint
)
from models import (
    build_resnet18,
    build_swin_base,
    SentenceBERTClassifier,
    ConditionalResNet18,
    ConditionalSwinBase,
    ConditionalSentenceBERTClassifier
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


def build_sample_weights(dataset_name, dataset, alpha=1.0):
    if dataset_name == "jigsaw":
        labels = dataset.df["toxic_severity"].map(dataset.LABEL_MAP).to_numpy()
    elif dataset_name == "celeba":
        labels = dataset.df["haircolor"].map(dataset.LABEL_MAP).to_numpy()
    elif dataset_name == "affectnet":
        labels = dataset.df["expression"].map(dataset.LABEL_MAP).to_numpy()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    counts = torch.bincount(torch.tensor(labels, dtype=torch.long)).float()
    counts = torch.clamp(counts, min=1.0)
    class_weights = 1.0 / (counts ** alpha)
    sample_weights = class_weights[torch.tensor(labels, dtype=torch.long)]
    return sample_weights


def get_classifier_module(model):
    module = model.module if isinstance(model, nn.DataParallel) else model
    if hasattr(module, "base"):
        module = module.base
    if hasattr(module, "fc"):
        return module.fc
    if hasattr(module, "head"):
        return module.head
    if hasattr(module, "classifier"):
        return module.classifier
    raise ValueError("No classifier module found for feature capture.")


def register_feature_hook(model):
    feature_store = {}
    classifier = get_classifier_module(model)

    def hook(_, inputs, __):
        if isinstance(model, nn.DataParallel):
            feature_store[str(inputs[0].device)] = inputs[0]
        else:
            feature_store["value"] = inputs[0]

    handle = classifier.register_forward_hook(hook)
    return feature_store, handle


def gather_features(feature_store, device, device_ids):
    if "value" in feature_store:
        return feature_store["value"]
    if not device_ids:
        return None
    features = []
    for dev_id in device_ids:
        key = f"cuda:{dev_id}" if device.type == "cuda" else "cpu"
        feat = feature_store.get(key)
        if feat is not None:
            features.append(feat.to(device))
    if features:
        return torch.cat(features, dim=0)
    return None


def build_model(dataset_name, num_classes):
    if dataset_name == "celeba":
        return ConditionalResNet18(num_classes)
    if dataset_name == "affectnet":
        return ConditionalSwinBase(num_classes)
    if dataset_name == "jigsaw":
        return ConditionalSentenceBERTClassifier(num_classes)
    raise ValueError(f"Unknown dataset: {dataset_name}")


def build_encoder(dataset_name, num_classes):
    if dataset_name == "celeba":
        return build_resnet18(num_classes)
    if dataset_name == "affectnet":
        return build_swin_base(num_classes)
    if dataset_name == "jigsaw":
        return SentenceBERTClassifier(num_classes)
    raise ValueError(f"Unknown dataset: {dataset_name}")


def sample_lambda(config, device):
    lam_min = float(config.get("lambda_min", 0.0))
    lam_max = float(config.get("lambda_max", 1.0))
    lam_step = float(config.get("lambda_step", 0.01))
    if lam_step <= 0:
        return torch.tensor(lam_min, device=device)
    steps = int(round((lam_max - lam_min) / lam_step))
    steps = max(steps, 0)
    idx = torch.randint(0, steps + 1, (1,), device=device)
    return (lam_min + idx * lam_step).clamp(lam_min, lam_max)


def load_checkpoint(model, checkpoint_path, device):
    state = torch.load(checkpoint_path, map_location=device)
    if any(key.startswith("module.") for key in state.keys()):
        state = {
            key.replace("module.", "", 1): value
            for key, value in state.items()
        }
    model.load_state_dict(state)


# =========================================================
# Training + Validation
# =========================================================
def train_and_validate(
    model,
    loaders,
    optimizer,
    config,
    dataset_name,
    device,
    device_ids,
    domain_encoder,
    sensitive_encoder,
    gamma
):
    criterion = nn.CrossEntropyLoss()
    best_val_loss = float("inf")
    patience_counter = 0
    min_delta = float(config.get("min_delta", 0.0))
    feature_store, hook_handle = (None, None)
    domain_store, domain_handle = (None, None)
    sensitive_store, sensitive_handle = (None, None)
    use_sensitive_dcor = bool(config.get("use_sensitive_dcor", False))
    if gamma > 0 or use_sensitive_dcor:
        feature_store, hook_handle = register_feature_hook(model)
    if gamma > 0:
        if domain_encoder is None:
            raise ValueError("Domain encoder is required when gamma > 0.")
        domain_store, domain_handle = register_feature_hook(domain_encoder)
        domain_encoder.eval()
        for param in domain_encoder.parameters():
            param.requires_grad = False
    if use_sensitive_dcor:
        if sensitive_encoder is None:
            raise ValueError("Sensitive encoder is required when use_sensitive_dcor is true.")
        sensitive_store, sensitive_handle = register_feature_hook(sensitive_encoder)
        sensitive_encoder.eval()
        for param in sensitive_encoder.parameters():
            param.requires_grad = False

    for epoch in range(1, config["epochs"] + 1):
        start_time = time.time()
        print(f"Starting epoch {epoch}/{config['epochs']}...")

        # -------------------- TRAIN --------------------
        model.train()
        train_loss, train_dcor_domain, train_dcor_sensitive, train_total = 0, 0, 0, 0

        for batch in tqdm(loaders["train"], desc="Train", leave=False):
            optimizer.zero_grad()
            lambda_val = sample_lambda(config, device)
            lambda_scalar = float(lambda_val.item())

            is_text = isinstance(batch, dict)
            if is_text:  # Jigsaw
                if gamma > 0 or use_sensitive_dcor:
                    feature_store.clear()
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                outputs = model(input_ids, attention_mask, lambda_scalar)
                labels = batch["label"].to(device)
                sensitive_labels = batch.get("sensitive")
                if sensitive_labels is not None:
                    sensitive_labels = sensitive_labels.to(device)
            else:
                if len(batch) < 2:
                    raise ValueError("Batch does not include labels.")
                inputs, labels = batch[0], batch[1]
                if gamma > 0 or use_sensitive_dcor:
                    feature_store.clear()
                outputs = model(inputs.to(device), lambda_scalar)
                labels = labels.to(device)
                sensitive_labels = batch[3].to(device) if len(batch) > 3 else None

            ce_loss = criterion(outputs, labels)
            dcor_domain = torch.tensor(0.0, device=device)
            dcor_sensitive = torch.tensor(0.0, device=device)
            if gamma > 0 or use_sensitive_dcor:
                features = gather_features(feature_store, device, device_ids)
                if features is None:
                    raise ValueError("Failed to capture penultimate features.")
                if gamma > 0:
                    domain_store.clear()
                    with torch.no_grad():
                        if is_text:
                            domain_encoder(input_ids, attention_mask)
                        else:
                            domain_encoder(inputs.to(device))
                    domain_features = gather_features(domain_store, device, None)
                    if domain_features is None:
                        raise ValueError("Failed to capture domain features.")
                    feat_norm = nn.functional.normalize(features, p=2, dim=1)
                    domain_norm = nn.functional.normalize(
                        domain_features.detach(), p=2, dim=1
                    )
                    dcor_domain = conditional_distance_correlation(
                        feat_norm, domain_norm, labels
                    )
                if use_sensitive_dcor and lambda_scalar > 0:
                    if sensitive_labels is None:
                        raise ValueError("Sensitive labels are required for sensitive dcor.")
                    sensitive_store.clear()
                    with torch.no_grad():
                        if is_text:
                            sensitive_encoder(input_ids, attention_mask)
                        else:
                            sensitive_encoder(inputs.to(device))
                    sensitive_features = gather_features(
                        sensitive_store, device, None
                    )
                    if sensitive_features is None:
                        raise ValueError("Failed to capture sensitive features.")
                    feat_norm = nn.functional.normalize(features, p=2, dim=1)
                    sensitive_norm = nn.functional.normalize(
                        sensitive_features.detach(), p=2, dim=1
                    )
                    dcor_sensitive = conditional_distance_correlation_joint(
                        feat_norm,
                        sensitive_norm,
                        labels,
                        sensitive_labels
                    )
            loss = (1.0 - lambda_val) * ce_loss + gamma * dcor_domain + lambda_val * dcor_sensitive
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            train_dcor_domain += dcor_domain.item() * labels.size(0)
            train_dcor_sensitive += dcor_sensitive.item() * labels.size(0)
            train_total += labels.size(0)

        train_loss /= train_total
        train_dcor_domain /= train_total
        train_dcor_sensitive /= train_total

        # -------------------- VALID --------------------
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0

        eval_lambda = float(config.get("eval_lambda", 0.5))
        with torch.no_grad():
            for batch in tqdm(loaders["val"], desc="Val", leave=False):
                if isinstance(batch, dict):
                    outputs = model(
                        batch["input_ids"].to(device),
                        batch["attention_mask"].to(device),
                        eval_lambda
                    )
                    labels = batch["label"].to(device)
                else:
                    inputs, labels = batch
                    outputs = model(inputs.to(device), eval_lambda)
                    labels = labels.to(device)

                loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
                preds = outputs.argmax(1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        overall_acc = val_correct / val_total if val_total else 0.0

        epoch_time = time.time() - start_time

        # -------------------- W&B LOGGING --------------------
        wandb.log({
            "epoch": epoch,
            "train/loss": train_loss,
            "train/dcor_domain": train_dcor_domain,
            "train/dcor_sensitive": train_dcor_sensitive,
            "val/loss": val_loss,
            "val/overall_accuracy": overall_acc,
            "epoch_time": epoch_time
        })

        print(
            f"[{dataset_name.upper()} | Epoch {epoch}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}, "
            f"Accuracy: {overall_acc:.4f}"
        )

        # -------------------- EARLY STOPPING --------------------
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            patience_counter = 0
            ckpt_path = f"{dataset_name}_best.pt"
            torch.save(model.state_dict(), ckpt_path)
            wandb.save(ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= config["patience"]:
                print("Early stopping triggered.")
                break
    if hook_handle is not None:
        hook_handle.remove()
    if domain_handle is not None:
        domain_handle.remove()
    if sensitive_handle is not None:
        sensitive_handle.remove()


# =========================================================
# Main entry
# =========================================================
def main(dataset_name):
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)[dataset_name]
    seed = config.get("seed")
    if seed is not None:
        seed = int(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    for key in ("learning_rate", "momentum", "weight_decay"):
        if key in config:
            config[key] = float(config[key])
    gamma = float(config.get("gamma", 0.0))
    domain_ckpt = config.get(
        "domain_encoder_ckpt", f"{dataset_name}_domain_encoder.pt"
    )
    sensitive_ckpt = config.get(
        "sensitive_encoder_ckpt", f"{dataset_name}_sensitive_encoder.pt"
    )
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

    wandb.init(
        project="fairness-benchmarks",
        name=f"{dataset_name}-training",
        config=config
    )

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
        val_dataset = CelebADataset(
            config["csv_path"],
            config["image_root"],
            "val",
            transform
        )
        num_domains = len(train_dataset.domain_map)
        num_sensitive = len(train_dataset.sensitive_map)
        train_sampler = WeightedRandomSampler(
            build_sample_weights(
                dataset_name,
                train_dataset,
                alpha=float(config.get("oversample_alpha", 1.0))
            ),
            num_samples=len(train_dataset),
            replacement=True
        )
        loaders = {
            "train": DataLoader(
                train_dataset,
                batch_size=config["batch_size"],
                sampler=train_sampler
            ),
            "val": DataLoader(
                val_dataset,
                batch_size=config["batch_size"],
                shuffle=False
            )
        }

        model = build_model(dataset_name, config["num_classes"]).to(device)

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
        val_dataset = AffectNetDataset(
            config["csv_path"],
            config["image_root"],
            "val",
            transform
        )
        num_domains = len(train_dataset.domain_map)
        num_sensitive = len(train_dataset.sensitive_map)
        train_sampler = WeightedRandomSampler(
            build_sample_weights(
                dataset_name,
                train_dataset,
                alpha=float(config.get("oversample_alpha", 1.0))
            ),
            num_samples=len(train_dataset),
            replacement=True
        )
        loaders = {
            "train": DataLoader(
                train_dataset,
                batch_size=config["batch_size"],
                sampler=train_sampler
            ),
            "val": DataLoader(
                val_dataset,
                batch_size=config["batch_size"],
                shuffle=False
            )
        }

        model = build_model(dataset_name, config["num_classes"]).to(device)

    elif dataset_name == "jigsaw":
        train_dataset = JigsawDataset(
            config["csv_path"],
            "train",
            augment=True,
            include_domain=True,
            domain_col=domain_cols[dataset_name],
            include_sensitive=True,
            sensitive_col=sensitive_cols[dataset_name]
        )
        val_dataset = JigsawDataset(config["csv_path"], "val", augment=False)
        num_domains = len(train_dataset.domain_map)
        num_sensitive = len(train_dataset.sensitive_map)
        train_sampler = WeightedRandomSampler(
            build_sample_weights(
                dataset_name,
                train_dataset,
                alpha=float(config.get("oversample_alpha", 1.0))
            ),
            num_samples=len(train_dataset),
            replacement=True
        )
        loaders = {
            "train": DataLoader(
                train_dataset,
                batch_size=config["batch_size"],
                sampler=train_sampler
            ),
            "val": DataLoader(
                val_dataset,
                batch_size=config["batch_size"],
                shuffle=False
            )
        }

        model = build_model(dataset_name, config["num_classes"]).to(device)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    if device.type == "cuda" and len(device_ids) > 1:
        model = nn.DataParallel(
            model,
            device_ids=device_ids,
            output_device=device_ids[0]
        )
    domain_encoder = None
    sensitive_encoder = None
    use_sensitive_dcor = bool(config.get("use_sensitive_dcor", False))
    if gamma > 0:
        if not os.path.exists(domain_ckpt):
            raise FileNotFoundError(f"Domain encoder not found: {domain_ckpt}")
        domain_encoder = build_encoder(dataset_name, num_domains).to(device)
        load_checkpoint(domain_encoder, domain_ckpt, device)
    if use_sensitive_dcor:
        if not os.path.exists(sensitive_ckpt):
            raise FileNotFoundError(
                f"Sensitive encoder not found: {sensitive_ckpt}"
            )
        sensitive_encoder = build_encoder(dataset_name, num_sensitive).to(device)
        load_checkpoint(sensitive_encoder, sensitive_ckpt, device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config["learning_rate"],
        momentum=config["momentum"],
        weight_decay=config["weight_decay"]
    )

    train_and_validate(
        model,
        loaders,
        optimizer,
        config,
        dataset_name,
        device,
        device_ids,
        domain_encoder,
        sensitive_encoder,
        gamma
    )

    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["celeba", "affectnet", "jigsaw"]
    )
    args = parser.parse_args()

    main(args.dataset)

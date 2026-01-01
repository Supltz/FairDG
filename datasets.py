import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import random
from transformers import AutoTokenizer

# =====================================================
# JIGSAW DATASET (TEXT)
# =====================================================
class JigsawDataset(Dataset):
    """
    Input  : comment_text
    Target : toxic_severity {0,1,2}
    """

    LABEL_MAP = {
        "non-toxic": 0,
        "toxic": 1,
        "severe-toxic": 2
    }

    def __init__(
        self,
        csv_file,
        split,
        augment=False,
        include_domain=False,
        domain_col=None,
        include_sensitive=False,
        sensitive_col=None
    ):
        df = pd.read_csv(csv_file)
        self.df = df[df["data_split"] == split].reset_index(drop=True)
        self.augment = augment and split == "train"
        self.class_counts = (
            self.df["toxic_severity"].map(self.LABEL_MAP).value_counts()
        )
        if not self.class_counts.empty:
            median_count = self.class_counts.median()
            self.minority_classes = set(
                self.class_counts[self.class_counts < median_count].index.tolist()
            )
        else:
            self.minority_classes = set()
        self.include_domain = include_domain
        self.domain_col = domain_col
        if self.include_domain:
            if not self.domain_col:
                raise ValueError("domain_col is required when include_domain=True.")
            domain_series = (
                self.df[self.domain_col].fillna("unknown").astype(str)
            )
            self.domain_values = domain_series.tolist()
            unique_domains = sorted(set(self.domain_values))
            self.domain_map = {value: idx for idx, value in enumerate(unique_domains)}
        self.include_sensitive = include_sensitive
        self.sensitive_col = sensitive_col
        if self.include_sensitive:
            if not self.sensitive_col:
                raise ValueError(
                    "sensitive_col is required when include_sensitive=True."
                )
            sensitive_series = (
                self.df[self.sensitive_col].fillna("unknown").astype(str)
            )
            self.sensitive_values = sensitive_series.tolist()
            unique_sensitive = sorted(set(self.sensitive_values))
            self.sensitive_map = {
                value: idx for idx, value in enumerate(unique_sensitive)
            }
        self.tokenizer = AutoTokenizer.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    def _random_deletion(self, words, p=0.5):
        if len(words) == 1:
            return words
        kept = [w for w in words if random.random() > p]
        return kept if kept else words

    def _random_swap(self, words, n_swaps=3):
        if len(words) < 2:
            return words
        words = words[:]
        for _ in range(n_swaps):
            i, j = random.sample(range(len(words)), 2)
            words[i], words[j] = words[j], words[i]
        return words

    def _random_insertion(self, words, n_insertions=3):
        words = words[:]
        for _ in range(n_insertions):
            if not words:
                break
            idx = random.randrange(len(words))
            words.insert(idx, words[idx])
        return words

    def _augment_text(self, text):
        words = text.split()
        if not words:
            return text
        choice = random.choice(["del", "swap", "ins"])
        if choice == "del":
            words = self._random_deletion(words, p=0.1)
        elif choice == "swap":
            words = self._random_swap(words, n_swaps=1)
        else:
            words = self._random_insertion(words, n_insertions=1)
        return " ".join(words)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        text = self.df.loc[idx, "comment_text"]
        label = self.LABEL_MAP[self.df.loc[idx, "toxic_severity"]]
        if self.augment and label in self.minority_classes:
            text = self._augment_text(text)

        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt"
        )

        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(label)
        }
        if self.include_domain:
            domain_value = self.domain_values[idx]
            item["domain"] = torch.tensor(
                self.domain_map[domain_value],
                dtype=torch.long
            )
        if self.include_sensitive:
            sensitive_value = self.sensitive_values[idx]
            item["sensitive"] = torch.tensor(
                self.sensitive_map[sensitive_value],
                dtype=torch.long
            )
        return item


# =====================================================
# CELEBA DATASET (IMAGE)
# =====================================================
class CelebADataset(Dataset):
    """
    Input  : image file
    Target : hair color {0,1,2}
    """

    LABEL_MAP = {
        "Black": 0,
        "Brown": 1,
        "Blond": 2
    }

    def __init__(
        self,
        csv_file,
        image_root,
        split,
        transform,
        include_domain=False,
        domain_col=None,
        include_sensitive=False,
        sensitive_col=None
    ):
        df = pd.read_csv(csv_file)
        self.df = df[df["data_split"] == split].reset_index(drop=True)
        self.image_root = image_root
        self.transform = transform
        self.include_domain = include_domain
        self.domain_col = domain_col
        if self.include_domain:
            if not self.domain_col:
                raise ValueError("domain_col is required when include_domain=True.")
            domain_series = (
                self.df[self.domain_col].fillna("unknown").astype(str)
            )
            self.domain_values = domain_series.tolist()
            unique_domains = sorted(set(self.domain_values))
            self.domain_map = {value: idx for idx, value in enumerate(unique_domains)}
        self.include_sensitive = include_sensitive
        self.sensitive_col = sensitive_col
        if self.include_sensitive:
            if not self.sensitive_col:
                raise ValueError(
                    "sensitive_col is required when include_sensitive=True."
                )
            sensitive_series = (
                self.df[self.sensitive_col].fillna("unknown").astype(str)
            )
            self.sensitive_values = sensitive_series.tolist()
            unique_sensitive = sorted(set(self.sensitive_values))
            self.sensitive_map = {
                value: idx for idx, value in enumerate(unique_sensitive)
            }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(
            self.image_root, self.df.loc[idx, "filename"]
        )
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        label = self.LABEL_MAP[self.df.loc[idx, "haircolor"]]
        if self.include_domain and self.include_sensitive:
            domain_value = self.domain_values[idx]
            sensitive_value = self.sensitive_values[idx]
            return (
                image,
                torch.tensor(label),
                torch.tensor(self.domain_map[domain_value], dtype=torch.long),
                torch.tensor(self.sensitive_map[sensitive_value], dtype=torch.long)
            )
        if self.include_domain:
            domain_value = self.domain_values[idx]
            return (
                image,
                torch.tensor(label),
                torch.tensor(self.domain_map[domain_value], dtype=torch.long)
            )
        if self.include_sensitive:
            sensitive_value = self.sensitive_values[idx]
            return (
                image,
                torch.tensor(label),
                torch.tensor(self.sensitive_map[sensitive_value], dtype=torch.long)
            )
        return image, torch.tensor(label)


# =====================================================
# AFFECTNET DATASET (IMAGE)
# =====================================================
class AffectNetDataset(Dataset):
    """
    Input  : image file
    Target : facial expression {0..6}
    """

    LABEL_MAP = {
        "Anger": 0,
        "Disgust": 1,
        "Fear": 2,
        "Happiness": 3,
        "Neutral": 4,
        "Sadness": 5,
        "Surprise": 6
    }

    def __init__(
        self,
        csv_file,
        image_root,
        split,
        transform,
        include_domain=False,
        domain_col=None,
        include_sensitive=False,
        sensitive_col=None
    ):
        df = pd.read_csv(csv_file)
        self.df = df[df["split_1"] == split].reset_index(drop=True)
        self.image_root = image_root
        self.transform = transform
        self.include_domain = include_domain
        self.domain_col = domain_col
        if self.include_domain:
            if not self.domain_col:
                raise ValueError("domain_col is required when include_domain=True.")
            domain_series = (
                self.df[self.domain_col].fillna("unknown").astype(str)
            )
            self.domain_values = domain_series.tolist()
            unique_domains = sorted(set(self.domain_values))
            self.domain_map = {value: idx for idx, value in enumerate(unique_domains)}
        self.include_sensitive = include_sensitive
        self.sensitive_col = sensitive_col
        if self.include_sensitive:
            if not self.sensitive_col:
                raise ValueError(
                    "sensitive_col is required when include_sensitive=True."
                )
            sensitive_series = (
                self.df[self.sensitive_col].fillna("unknown").astype(str)
            )
            self.sensitive_values = sensitive_series.tolist()
            unique_sensitive = sorted(set(self.sensitive_values))
            self.sensitive_map = {
                value: idx for idx, value in enumerate(unique_sensitive)
            }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(
            self.image_root, self.df.loc[idx, "name"]
        )
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        label = self.LABEL_MAP[self.df.loc[idx, "expression"]]
        if self.include_domain and self.include_sensitive:
            domain_value = self.domain_values[idx]
            sensitive_value = self.sensitive_values[idx]
            return (
                image,
                torch.tensor(label),
                torch.tensor(self.domain_map[domain_value], dtype=torch.long),
                torch.tensor(self.sensitive_map[sensitive_value], dtype=torch.long)
            )
        if self.include_domain:
            domain_value = self.domain_values[idx]
            return (
                image,
                torch.tensor(label),
                torch.tensor(self.domain_map[domain_value], dtype=torch.long)
            )
        if self.include_sensitive:
            sensitive_value = self.sensitive_values[idx]
            return (
                image,
                torch.tensor(label),
                torch.tensor(self.sensitive_map[sensitive_value], dtype=torch.long)
            )
        return image, torch.tensor(label)

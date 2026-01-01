import os
import argparse
import pandas as pd

# ============================================================
# ======================= AffectNet ==========================
# ============================================================

def preprocess_affectnet():
    print("[AFFECTNET] Preprocessing started")

    train_df = pd.read_csv("./datasets/AffectNet/train.csv")
    valid_df = pd.read_csv("./datasets/AffectNet/valid.csv")
    test_df  = pd.read_csv("./datasets/AffectNet/test.csv")

    df = pd.concat([train_df, valid_df, test_df], ignore_index=True)

    def regroup_age(age):
        if age in ["00-02", "03-09"]:
            return "0-9"
        elif age in ["10-19", "20-29"]:
            return "10-29"
        elif age in ["30-39", "40-49"]:
            return "30-49"
        elif age in ["50-59", "60-69"]:
            return "50-69"
        elif age == "70+":
            return "70+"
        else:
            return "Unknown"

    df["age_regroup"] = df["age"].apply(regroup_age)

    def assign_split(age_group):
        if age_group == "0-9":
            return "test"
        elif age_group == "10-29":
            return "val"
        else:
            return "train"

    df["split_1"] = df["age_regroup"].apply(assign_split)

    df.to_csv("AffectNet_with_age_regroup_and_split.csv", index=False)

    print("\n[AFFECTNET] Split distribution:")
    print(
        df["split_1"]
        .value_counts()
        .reindex(["train", "val", "test"])
        .fillna(0)
        .astype(int)
    )

    print("[AFFECTNET] Done\n")


# ============================================================
# ======================== CelebA =============================
# ============================================================

def preprocess_celeba():
    print("[CELEBA] Preprocessing started")

    CELEBA_ATTR_CSV = "./datasets/CelebA/celeba.csv"
    OUTPUT_CSV = "celeba_clean_hair_gender_age.csv"

    HAIR_COLOR_COLS = ["Black_Hair", "Brown_Hair", "Blond_Hair"]
    HAIR_STYLE_COLS = ["Wavy_Hair", "Straight_Hair", "Bangs", "Receding_Hairline"]

    GENDER_COL = "Male"
    AGE_COL = "Young"
    FILENAME_COL = "filename"

    df = pd.read_csv(CELEBA_ATTR_CSV)

    required_cols = (
        [FILENAME_COL]
        + HAIR_COLOR_COLS
        + HAIR_STYLE_COLS
        + [GENDER_COL, AGE_COL]
    )
    df = df[required_cols]

    hc_pos = (df[HAIR_COLOR_COLS] == 1).sum(axis=1)
    hs_pos = (df[HAIR_STYLE_COLS] == 1).sum(axis=1)
    df = df[(hc_pos == 1) & (hs_pos == 1)].reset_index(drop=True)

    def get_label(row, cols, suffix=None):
        for col in cols:
            if row[col] == 1:
                return col.replace(suffix, "") if suffix else col
        return None

    df["haircolor"] = df.apply(lambda r: get_label(r, HAIR_COLOR_COLS, "_Hair"), axis=1)
    df["hairstyle"] = df.apply(lambda r: get_label(r, HAIR_STYLE_COLS), axis=1)

    df["gender_x_age"] = df.apply(
        lambda r: ("Male" if r[GENDER_COL] == 1 else "Female") +
                  ("_Young" if r[AGE_COL] == 1 else "_Old"),
        axis=1
    )

    def assign_split(style):
        if style == "Bangs":
            return "test"
        elif style == "Receding_Hairline":
            return "val"
        else:
            return "train"

    df["data_split"] = df["hairstyle"].apply(assign_split)

    print("\n[CELEBA] Train / Val / Test split:")
    print(
        df["data_split"]
        .value_counts()
        .reindex(["train", "val", "test"])
        .fillna(0)
        .astype(int)
    )

    df[
        [FILENAME_COL, "hairstyle", "haircolor", "gender_x_age", "data_split"]
    ].to_csv(OUTPUT_CSV, index=False)

    print("[CELEBA] Done\n")


# ============================================================
# ===================== Jigsaw ===============================
# ============================================================

def preprocess_jigsaw():
    print("[JIGSAW] Preprocessing started")

    TRAIN_CSV = "./datasets/Toxic/train.csv"
    TEST_CSV  = "./datasets/Toxic/test_public_expanded.csv"
    OUTPUT_CSV = "jigsaw_clean.csv"

    TEXT_COL = "comment_text"
    SEVERITY_COL = "severe_toxicity"

    GENDER_COLS = ["male", "female", "transgender"]
    TOXICITY_COLS = ["obscene", "identity_attack", "insult", "threat"]

    def load_csv(path, is_test=False):
        df = pd.read_csv(path)
        if is_test and SEVERITY_COL not in df.columns and "toxicity" in df.columns:
            df.rename(columns={"toxicity": SEVERITY_COL}, inplace=True)
        return df

    def filter_rows(df):
        return df[
            ((df[GENDER_COLS] != 0).sum(axis=1) == 1) &
            ((df[TOXICITY_COLS] != 0).sum(axis=1) == 1)
        ]

    train_df = filter_rows(load_csv(TRAIN_CSV))
    test_df  = filter_rows(load_csv(TEST_CSV, is_test=True))
    df = pd.concat([train_df, test_df], ignore_index=True)

    df["gender_related_terms"] = df[GENDER_COLS].idxmax(axis=1)
    df["toxicity_type"] = df[TOXICITY_COLS].idxmax(axis=1)

    def severity_label(x):
        if x == 0:
            return "non-toxic"
        elif x <= 0.1:
            return "toxic"
        else:
            return "severe-toxic"

    df["toxic_severity"] = df[SEVERITY_COL].apply(severity_label)

    df["data_split"] = df["toxicity_type"].map({
        "identity_attack": "test",
        "threat": "val",
        "obscene": "train",
        "insult": "train",
    })

    print("\n[JIGSAW] Split distribution:")
    print(df["data_split"].value_counts())

    df[
        [TEXT_COL, "gender_related_terms", "toxicity_type", "toxic_severity", "data_split"]
    ].to_csv(OUTPUT_CSV, index=False)

    print("[JIGSAW] Done\n")


def main():
    parser = argparse.ArgumentParser(description="Dataset preparation utility")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["affectnet", "celeba", "jigsaw"],
        help="Which dataset to preprocess"
    )

    args = parser.parse_args()

    if args.dataset == "affectnet":
        preprocess_affectnet()
    elif args.dataset == "celeba":
        preprocess_celeba()
    elif args.dataset == "jigsaw":
        preprocess_jigsaw()


if __name__ == "__main__":
    main()

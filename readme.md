# Fair Domain Generalization: An Information-Theoretic View

This repository is the official implementation of the AAAI oral presentation paper:

"Fair Domain Generalization: An Information-Theoretic View"

ArXiv: [https://arxiv.org/abs/XXXX.XXXX (replace with the official arXiv link)](https://arxiv.org/pdf/2507.05823)

Please refer to the arXiv paper for full details, theory, and experimental setup.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Download datasets (e.g., AffectNet, CelebA, Jigsaw) from their official sources.

3. Place the raw annotation files under `./datasets` and update `config.yaml` with:
   - image roots (for image datasets)

4. Run preprocessing:
   ```bash
   python data_prep.py --dataset [affectnet|celeba|jigsaw]
   ```

3. Update the processed annotation files in `config.yaml` with:
   - dataset paths (e.g., `csv_path`)



## Training

1. Stage 1 training:
   ```bash
   bash run_stage_1.sh
   ```

2. Stage 2 training:
   ```bash
   bash run_stage_2.sh
   ```

The `.sh` scripts run all datasets (CelebA, AffectNet, Jigsaw). To run a single dataset:
```bash
python train_stage_1.py --dataset [dataset_name]
python train_stage_2.py --dataset [dataset_name]
```

## Evaluation

Run the evaluation script:
```bash
bash run_test.sh
```

Or evaluate a specific dataset:
```bash
python test.py --dataset [dataset_name]
```

## Citation

Please cite our work if you use this code:

```bibtex
@inproceedings{fairdg2024,
  title={Fair Domain Generalization: An Information-Theoretic View},
  author={Author1 and Author2 and Author3},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2024}
}
```

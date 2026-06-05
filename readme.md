<div align="center">

# Fair Domain Generalization:<br>An Information-Theoretic View

**AAAI 2026 Oral | Tangzheng Lian, Guanyu Hu, Dimitrios Kollias, Xinyu Yang, Oya Celiktutan**

[![arXiv](https://img.shields.io/badge/arXiv-2507.05823-b31b1b.svg)](https://arxiv.org/pdf/2507.05823)
[![Paper](https://img.shields.io/badge/Paper-AAAI-555555.svg)](https://ojs.aaai.org/index.php/AAAI/article/view/39508)
[![License](https://img.shields.io/badge/License-CC--BY--4.0-777777.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python](https://img.shields.io/badge/Python-3.11.3-3776ab.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1-ee4c2c.svg)](https://pytorch.org/)

</div>

This repository is the official implementation of the AAAI 2026 oral presentation paper
[**"Fair Domain Generalization: An Information-Theoretic View"**](https://ojs.aaai.org/index.php/AAAI/article/view/39508).

Please refer to the [AAAI paper](https://ojs.aaai.org/index.php/AAAI/article/view/39508) or the
[arXiv PDF](https://arxiv.org/pdf/2507.05823) for full details, theory, and experimental setup.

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
@inproceedings{lian2026fairdg,
  title={Fair Domain Generalization: An Information-Theoretic View},
  author={Lian, Tangzheng and Hu, Guanyu and Kollias, Dimitrios and Yang, Xinyu and Celiktutan, Oya},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={28},
  pages={23382--23390},
  year={2026},
  doi={10.1609/aaai.v40i28.39508}
}
```

## License

This project is licensed under the
[Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/)
(CC BY 4.0). See [LICENSE](LICENSE) for details.

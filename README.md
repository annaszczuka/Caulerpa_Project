## Code Structure

The repository is organized into separate modules for dataset processing, model architectures, training, evaluation, and utility functions.

```text
Caulerpa_Project/
│
├── datasets/
│   └── caulerpa_dataset.py
│
├── models/
│   └── caulerpa_model.py
│
├── utils/
│   └── losses.py
│
├── train.py
├── inference.py
├── sam3_baseline.py
├── sam_utils.py
├── visualize_dataloader.py
├── config.py
└── run.sh
```

### Core Components

| File | Description |
|---|---|
| `train.py` | Main training pipeline. Initializes datasets and dataloaders, constructs the model, runs training and validation epochs, computes losses, and saves checkpoints. |
| `inference.py` | Loads trained checkpoints and evaluates model predictions. Computes per-category counting metrics and generates prediction visualizations. |
| `config.py` | Stores default hyperparameters and configuration values, including image size, batch size, learning rate, and maximum instances. |
| `run.sh` | Shell script for running training experiments. |
| `visualize_dataloader.py` | Visualizes preprocessed dataset samples, including images and annotations, to inspect data loading and preprocessing. |

### Dataset (`datasets/`)

**`caulerpa_dataset.py`**

Implements the PyTorch dataset and data loading pipeline.

Responsibilities:
- Loads images and COCO-format annotations.
- Processes instance annotations for leaves, buds, and stems.
- Generates category-level counting targets.
- Generates auxiliary supervision targets, including leaf-tip heatmaps and masks where applicable.
- Applies training-time data augmentation.
- Resizes and normalizes images.
- Implements a custom collate function for batching samples.

### Models (`models/`)

**`caulerpa_model.py`**

Contains the Caulerpa CNN architectures.

The models use a ResNet-50 backbone for feature extraction, followed by task-specific prediction heads.

Different architecture configurations are selected through the model version argument.

### Utilities (`utils/`)

**`losses.py`**

Contains loss functions used to train the different model configurations.

Responsibilities:
- Computes category-specific counting losses.
- Combines individual losses into a total training objective.
- Handles auxiliary prediction losses for architectures with additional supervision.

---

### SAM Baselines

| File | Description |
|---|---|
| `sam3_baseline.py` | Implements the Segment Anything Model 3 baseline for morphological structure detection and counting. |
| `sam_utils.py` | Contains supporting functions for SAM-based inference and evaluation.

---

## Training

To train a model, run `train.py` from the project root directory.

### Example: Morphology-Aware Augmentation

The following command trains model V3 using the A0 morphology-aware augmentation configuration:

```bash
python train.py \
    --data-root /home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset \
    --version 3 \
    --augmentation morphology \
    --experiment A0 \
    --crop-probability 0.5 \
    --output-dir frozen_v3_crop_experiment_A0_again \
    --track-loss
```
### Training Arguments

- `--data-root`: Path to the COCO dataset.
- `--version`: Model architecture version (1, 2, or 3).
- `--augmentation`: Augmentation strategy (`none`, `basic`, or `morphology`).
- `--experiment`: Morphology-aware crop configuration.
- `--crop-probability`: Probability of applying a random crop (default: 0.5).
- `--output-dir`: Directory where model checkpoints and training logs are saved.
- `--track-loss`: Optional flag to save training and validation loss history to CSV.

Additional arguments include `--epochs`, `--batch-size`, `--image-size`, `--lr`, `--num-workers`, and `--no-pretrained`.

Validation images are evaluated without augmentation.

---
## Note on Legacy Checkpoints

Some previously saved model checkpoints use the original version numbering (e.g., `v4` and `v5`). Model architectures were subsequently renumbered during development to `v1`, `v2`, and `v3`. 

For backward compatibility, `inference.py` accounts for this difference through an internal version mapping. Consequently, the version identifier associated with a legacy checkpoint may differ from the current model-version numbering.

Please refer to the version mapping in `inference.py` when loading older checkpoints.
--- 

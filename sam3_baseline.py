import csv
import json
import os
import numpy as np
import pandas as pd
import torch

from PIL import Image
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment
from transformers import Sam3Model, Sam3Processor

from datasets.caulerpa_dataset import CaulerpaDataset
from sam_utils import get_original_image

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ============================================================
# Configuration
# ============================================================

DATASET_ROOT = (
    "/home/morph/Projects/leaf_project/data/"
    "WELLS_ACTUAL_DATA/coco_newdataset"
)

OUTPUT_DIR = "results/sam3_baseline"
MODEL_NAME = "facebook/sam3"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 256

# SAM3 text prompts mapped to actual COCO annotation names.
CATEGORY_MAP = {
    "leaf": "Leaf",
    "stem": "Stem",
    "bud": "Bud",
}

# Category order used in the metrics table. Matches inference_metrics.py
# (leaf, bud, stem) so the two tables line up.
REPORT_CATEGORY_ORDER = ["leaf", "bud", "stem"]

IOU_THRESHOLDS = [0.50, 0.75]

PREDICTION_THRESHOLD = 0.3
MASK_THRESHOLD = 0.3

# Read the Hugging Face token from the environment:
#   export HF_TOKEN=...
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# Visualization configuration.
NUM_VISUALIZATION_IMAGES = 15
VISUALIZATION_SEED = 42

PDF_PATH = os.path.join(
    OUTPUT_DIR,
    "sam3_predictions_vs_ground_truth.pdf",
)

# ============================================================
# Dataset and model
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

dataset = CaulerpaDataset(
    root=DATASET_ROOT,
    split="val",
    image_size=IMAGE_SIZE,
)

coco = dataset.coco

processor = Sam3Processor.from_pretrained(
    MODEL_NAME,
    token=HF_TOKEN if HF_TOKEN else None,
)

model = Sam3Model.from_pretrained(
    MODEL_NAME,
    token=HF_TOKEN if HF_TOKEN else None,
).to(DEVICE)

model.eval()

image_ids = coco.getImgIds()

print(f"Device: {DEVICE}")
print(f"Model: {MODEL_NAME}")
print(f"Number of validation images: {len(image_ids)}")
print(f"Categories: {CATEGORY_MAP}")


# ============================================================
# Ground-truth masks
# ============================================================

def get_category_gt_masks(dataset, image_id, category_name):
    """
    Load all instance masks for one COCO category in one image.

    Returns:
        masks: (N, IMAGE_SIZE, IMAGE_SIZE) uint8 array
    """

    category_ids = [
        cat["id"]
        for cat in dataset.coco.loadCats(
            dataset.coco.getCatIds()
        )
        if cat["name"].strip().lower() == category_name.lower()
    ]

    if not category_ids:
        raise ValueError(
            f"Category '{category_name}' not found in COCO annotations."
        )

    ann_ids = dataset.coco.getAnnIds(
        imgIds=[image_id],
        catIds=category_ids,
        iscrowd=False,
    )

    annotations = dataset.coco.loadAnns(ann_ids)

    masks = []

    for ann in annotations:

        mask = dataset.coco.annToMask(ann).astype(np.uint8)

        mask_img = Image.fromarray(mask * 255)

        mask_img = mask_img.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST,
        )

        mask = (np.asarray(mask_img) > 0).astype(np.uint8)

        if mask.sum() > 0:
            masks.append(mask)

    if len(masks) == 0:
        return np.zeros(
            (0, IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.uint8,
        )

    return np.stack(masks, axis=0)


# ============================================================
# Mask utilities
# ============================================================

def resize_pred_masks(pred_masks):
    """
    Resize predicted masks to IMAGE_SIZE x IMAGE_SIZE.
    """

    if isinstance(pred_masks, torch.Tensor):
        pred_masks = pred_masks.detach().cpu().numpy()

    pred_masks = np.asarray(pred_masks)

    if pred_masks.ndim == 2:
        pred_masks = pred_masks[None, ...]

    if len(pred_masks) == 0:
        return np.zeros(
            (0, IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.uint8,
        )

    resized_masks = []

    for mask in pred_masks:
        mask_img = Image.fromarray(
            (mask > 0.5).astype(np.uint8) * 255
        )

        mask_img = mask_img.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST,
        )

        resized_masks.append(
            (np.asarray(mask_img) > 0).astype(np.uint8)
        )

    return np.stack(resized_masks, axis=0)


# ============================================================
# IoU computation
# ============================================================

def compute_iou_matrix(pred_masks, gt_masks):
    """
    Compute pairwise IoU between predicted and GT instance masks.

    Returns:
        iou_matrix: (num_predictions, num_ground_truth)
    """

    n_pred = len(pred_masks)
    n_gt = len(gt_masks)

    iou_matrix = np.zeros(
        (n_pred, n_gt),
        dtype=np.float32,
    )

    for i in range(n_pred):

        for j in range(n_gt):

            intersection = np.logical_and(
                pred_masks[i],
                gt_masks[j],
            ).sum()

            union = np.logical_or(
                pred_masks[i],
                gt_masks[j],
            ).sum()

            if union > 0:
                iou_matrix[i, j] = intersection / union

    return iou_matrix


# ============================================================
# Instance segmentation metrics
# ============================================================

def evaluate_instance_masks(pred_masks, gt_masks):
    """
    Hungarian matching based on mask IoU.

    A matched prediction is a TP if its IoU >= threshold.
    """

    n_pred = len(pred_masks)
    n_gt = len(gt_masks)

    iou_matrix = compute_iou_matrix(
        pred_masks,
        gt_masks,
    )

    if n_pred > 0 and n_gt > 0:

        pred_indices, gt_indices = linear_sum_assignment(
            -iou_matrix
        )

        matched_ious = iou_matrix[
            pred_indices,
            gt_indices,
        ]

    else:
        matched_ious = np.array([], dtype=np.float32)

    results = {
        "num_predictions": n_pred,
        "num_ground_truth": n_gt,

        "mean_matched_iou": (
            float(matched_ious.mean())
            if len(matched_ious) > 0 else 0.0
        ),
    }

    for threshold in IOU_THRESHOLDS:

        tp = int((matched_ious >= threshold).sum())
        fp = n_pred - tp
        fn = n_gt - tp

        precision = (
            tp / (tp + fp)
            if tp + fp > 0 else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0 else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )

        suffix = str(int(threshold * 100))

        results[f"tp_{suffix}"] = tp
        results[f"fp_{suffix}"] = fp
        results[f"fn_{suffix}"] = fn

        results[f"precision_{suffix}"] = precision
        results[f"recall_{suffix}"] = recall
        results[f"f1_{suffix}"] = f1

        if tp > 0:

            results[f"mean_matched_iou_{suffix}"] = float(
                matched_ious[matched_ious >= threshold].mean()
            )

        else:
            results[f"mean_matched_iou_{suffix}"] = 0.0

    return results


# ============================================================
# SAM3 inference
# ============================================================

def run_sam3(image, prompt):
    """
    Run SAM3 using a text prompt.

    Returns:
        pred_masks: predicted instance masks
        pred_scores: confidence scores
    """

    inputs = processor(
        images=image,
        text=prompt,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.inference_mode():
        outputs = model(**inputs)

    predictions = processor.post_process_instance_segmentation(
        outputs,
        threshold=PREDICTION_THRESHOLD,
        mask_threshold=MASK_THRESHOLD,
        target_sizes=inputs["original_sizes"].tolist(),
    )[0]

    pred_masks = predictions["masks"]
    pred_scores = predictions["scores"]

    pred_masks = resize_pred_masks(pred_masks)

    if isinstance(pred_scores, torch.Tensor):
        pred_scores = pred_scores.detach().cpu().numpy()

    pred_scores = np.asarray(pred_scores)

    # Ensure scores and masks correspond if empty masks were removed.
    if len(pred_scores) != len(pred_masks):
        pred_scores = pred_scores[:len(pred_masks)]

    return pred_masks, pred_scores


# ============================================================
# Count reporting (same format as inference_metrics.py)
# ============================================================

def round_counts(values):
    """Round to the nearest non-negative integer (half rounds up)."""
    return np.maximum(0, np.floor(np.asarray(values) + 0.5)).astype(int)


def compute_metrics(gt, pred, names):
    """gt, pred: (N, C). One dict per category plus an 'overall' row."""
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    rounded = round_counts(pred)

    def metrics_for(g, p, r, label):
        err = p - g
        r_err = r - g
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((g - g.mean()) ** 2))
        return {
            "category": label,
            "n_images": int(g.size),
            "gt_total": float(g.sum()),
            "pred_total": float(p.sum()),
            "gt_mean": float(g.mean()),
            "pred_mean": float(p.mean()),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "bias_mean_signed_error": float(np.mean(err)),
            "rounded_mae": float(np.mean(np.abs(r_err))),
            "rounded_rmse": float(np.sqrt(np.mean(r_err ** 2))),
            "exact_match_acc": float(np.mean(r == g)),
            "within_1_acc": float(np.mean(np.abs(r_err) <= 1)),
            "within_2_acc": float(np.mean(np.abs(r_err) <= 2)),
            "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
            "total_count_error_pct": (
                float(100.0 * (p.sum() - g.sum()) / g.sum())
                if g.sum() > 0 else float("nan")
            ),
        }

    results = [
        metrics_for(gt[:, i], pred[:, i], rounded[:, i], name)
        for i, name in enumerate(names)
    ]
    if len(names) > 1:
        results.append(
            metrics_for(gt.ravel(), pred.ravel(), rounded.ravel(), "overall")
        )
    return results


def print_metrics(results):
    cols = [
        ("category", "{:<9}"),
        ("n_images", "{:>7}"),
        ("gt_total", "{:>9.0f}"),
        ("pred_total", "{:>10.1f}"),
        ("mae", "{:>7.3f}"),
        ("rmse", "{:>7.3f}"),
        ("bias_mean_signed_error", "{:>8.3f}"),
        ("rounded_mae", "{:>8.3f}"),
        ("exact_match_acc", "{:>8.3f}"),
        ("within_1_acc", "{:>8.3f}"),
        ("r2", "{:>7.3f}"),
    ]
    headers = [
        "category", "n", "GT sum", "Pred sum", "MAE", "RMSE",
        "Bias", "rMAE", "Exact", "±1", "R2",
    ]
    print("\n=== Error metrics ===")
    print(" ".join(f"{h:>9}" if i else f"{h:<9}" for i, h in enumerate(headers)))
    for r in results:
        print(" ".join(fmt.format(r[key]) for key, fmt in cols))
    print(
        "(MAE/RMSE on raw predictions; rMAE/Exact/±1 on rounded predictions; "
        "Bias = mean(pred - GT))"
    )


def save_scatter_figure(gt, pred, names, output_path):
    fig, axes = plt.subplots(
        1, len(names), figsize=(5 * len(names), 4.5), squeeze=False
    )
    for i, name in enumerate(names):
        ax = axes[0, i]
        ax.scatter(gt[:, i], pred[:, i], s=14, alpha=0.6)
        top = max(gt[:, i].max(), pred[:, i].max(), 1) * 1.05
        ax.plot([0, top], [0, top], "k--", linewidth=1)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_xlabel("Ground truth count")
        ax.set_ylabel("Predicted count")
        ax.set_title(name.capitalize())
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def report_inference_style(
        per_image_df,
        category_names,
        output_dir,
        split="val",
        print_per_image=True,
        prefix="sam3_",
):
    """
    per_image_df: DataFrame from the evaluation loop (needs the columns
                  image_id, category, gt_count, pred_count).
    category_names: e.g. ["leaf", "bud", "stem"], matching df["category"].
    """
    names = list(category_names)
    image_ids_ordered = list(dict.fromkeys(per_image_df["image_id"].tolist()))

    by_key = {
        (r.image_id, r.category): r
        for r in per_image_df.itertuples(index=False)
    }

    rows, all_gt, all_pred = [], [], []

    for n, image_id in enumerate(image_ids_ordered, start=1):
        gt = np.array(
            [by_key[(image_id, c)].gt_count for c in names], dtype=np.float64
        )
        pred = np.array(
            [by_key[(image_id, c)].pred_count for c in names], dtype=np.float64
        )
        rounded = round_counts(pred)

        row = {
            "image_number": n,
            "image_id": image_id,
            "split": split,
            "model_version": "sam3",
        }
        for i, name in enumerate(names):
            row[f"ground_truth_{name}"] = int(gt[i])
            row[f"predicted_{name}"] = float(pred[i])
            row[f"rounded_predicted_{name}"] = int(rounded[i])
            row[f"error_{name}"] = float(pred[i] - gt[i])
            row[f"absolute_error_{name}"] = float(abs(pred[i] - gt[i]))
            row[f"rounded_absolute_error_{name}"] = int(
                abs(rounded[i] - int(gt[i]))
            )
        rows.append(row)
        all_gt.append(gt)
        all_pred.append(pred)

        if print_per_image:
            print(f"\nImage {n} (id {image_id})")
            for i, name in enumerate(names):
                print(
                    f"  {name.capitalize()}: "
                    f"GT={int(gt[i])}, "
                    f"Pred={pred[i]:.2f}, "
                    f"Rounded={rounded[i]}"
                )

    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, f"{prefix}predictions.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} per-image predictions to: {csv_path}")

    gt_arr = np.stack(all_gt)
    pred_arr = np.stack(all_pred)

    results = compute_metrics(gt_arr, pred_arr, names)
    print_metrics(results)

    metrics_csv = os.path.join(output_dir, f"{prefix}metrics.csv")
    with open(metrics_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    metrics_json = os.path.join(output_dir, f"{prefix}metrics.json")
    with open(metrics_json, "w") as f:
        json.dump(
            {"split": split, "model": "sam3", "metrics": results},
            f,
            indent=2,
        )

    scatter_path = os.path.join(output_dir, f"{prefix}pred_vs_gt_scatter.png")
    save_scatter_figure(gt_arr, pred_arr, names, scatter_path)

    print(f"\nMetrics: {metrics_csv}")
    print(f"Metrics (JSON): {metrics_json}")
    print(f"Scatter plot: {scatter_path}")

    return results


# ============================================================
# Evaluation loop
# ============================================================

per_image_results = []

print(f"\nEvaluating {len(image_ids)} images...\n")

for image_id in tqdm(image_ids, desc="Evaluating SAM3"):

    # --------------------------------------------------------
    # Load original RGB image
    # --------------------------------------------------------

    image = get_original_image(dataset, image_id)

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))

    image = image.convert("RGB")

    # --------------------------------------------------------
    # Evaluate each category using its text prompt
    # --------------------------------------------------------

    for prompt, category_name in CATEGORY_MAP.items():
        # Ground-truth masks.
        gt_masks = get_category_gt_masks(
            dataset,
            image_id,
            category_name,
        )

        gt_count = len(gt_masks)

        # SAM3 prediction.
        pred_masks, pred_scores = run_sam3(
            image,
            prompt,
        )

        pred_count = len(pred_masks)

        count_error = pred_count - gt_count

        # ----------------------------------------------------
        # Instance segmentation metrics
        # ----------------------------------------------------

        metrics = evaluate_instance_masks(
            pred_masks,
            gt_masks,
        )

        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        row = {
            "image_id": image_id,
            "prompt": prompt,
            "category": category_name,

            "gt_count": gt_count,
            "pred_count": pred_count,

            "count_error": count_error,
            "absolute_count_error": abs(count_error),
            "squared_count_error": count_error ** 2,
            "exact_count": int(pred_count == gt_count),

            "mean_confidence": (
                float(pred_scores.mean())
                if len(pred_scores) > 0 else 0.0
            ),

            "max_confidence": (
                float(pred_scores.max())
                if len(pred_scores) > 0 else 0.0
            ),
        }

        row.update(metrics)

        per_image_results.append(row)

# ============================================================
# Save per-image results
# ============================================================

per_image_df = pd.DataFrame(per_image_results)

per_image_path = os.path.join(
    OUTPUT_DIR,
    "sam3_per_category_per_image.csv",
)

per_image_df.to_csv(
    per_image_path,
    index=False,
)

# ============================================================
# Save instance counts separately
# ============================================================

count_df = per_image_df[
    [
        "image_id",
        "prompt",
        "category",
        "gt_count",
        "pred_count",
        "count_error",
        "absolute_count_error",
        "exact_count",
    ]
].copy()

count_path = os.path.join(
    OUTPUT_DIR,
    "sam3_instance_counts.csv",
)

count_df.to_csv(
    count_path,
    index=False,
)

# ============================================================
# Count report (same format as inference_metrics.py)
# ============================================================

# Lower-case the category names so the output matches the CNN script
# (leaf / bud / stem), and report them in the same order.
report_df = per_image_df.assign(
    category=per_image_df["category"].str.lower()
)

report_inference_style(
    report_df,
    category_names=REPORT_CATEGORY_ORDER,
    output_dir=OUTPUT_DIR,
    split="val",
)

# ============================================================
# Per-category summary metrics
# ============================================================

summary_rows = []

for prompt, category_name in CATEGORY_MAP.items():

    category_df = per_image_df[
        per_image_df["category"] == category_name
        ].copy()

    count_errors = category_df["count_error"].to_numpy()

    summary = {
        "prompt": prompt,
        "category": category_name,

        # Instance counts.
        "total_gt_instances": int(
            category_df["gt_count"].sum()
        ),

        "total_pred_instances": int(
            category_df["pred_count"].sum()
        ),

        "mean_gt_instances_per_image": float(
            category_df["gt_count"].mean()
        ),

        "mean_pred_instances_per_image": float(
            category_df["pred_count"].mean()
        ),

        # Counting metrics.
        "count_mae": float(
            category_df["absolute_count_error"].mean()
        ),

        "count_rmse": float(
            np.sqrt(category_df["squared_count_error"].mean())
        ),

        "count_bias": float(
            count_errors.mean()
        ),

        "exact_count_accuracy": float(
            category_df["exact_count"].mean()
        ),

        # Confidence.
        "mean_confidence": float(
            category_df["mean_confidence"].mean()
        ),
    }

    # Macro-averaged segmentation metrics.
    for threshold in IOU_THRESHOLDS:

        suffix = str(int(threshold * 100))

        for metric in ["precision", "recall", "f1"]:
            column = f"{metric}_{suffix}"

            summary[f"macro_{column}"] = float(
                category_df[column].mean()
            )

        summary[f"macro_mean_matched_iou_{suffix}"] = float(
            category_df[
                f"mean_matched_iou_{suffix}"
            ].mean()
        )

    summary["macro_mean_matched_iou"] = float(
        category_df["mean_matched_iou"].mean()
    )

    summary_rows.append(summary)

overall_errors = per_image_df["count_error"].to_numpy()

summary_rows.append({
    "prompt": "all",
    "category": "overall",
    "total_gt_instances": int(per_image_df["gt_count"].sum()),
    "total_pred_instances": int(per_image_df["pred_count"].sum()),
    "mean_gt_instances_per_image": float(per_image_df["gt_count"].mean()),
    "mean_pred_instances_per_image": float(per_image_df["pred_count"].mean()),
    "count_mae": float(np.abs(overall_errors).mean()),
    "count_rmse": float(np.sqrt((overall_errors ** 2).mean())),
    "count_bias": float(overall_errors.mean()),
    "exact_count_accuracy": float(per_image_df["exact_count"].mean()),
    "mean_confidence": float(per_image_df["mean_confidence"].mean()),
})

summary_df = pd.DataFrame(summary_rows)

summary_path = os.path.join(
    OUTPUT_DIR,
    "sam3_per_category_summary.csv",
)

summary_df.to_csv(
    summary_path,
    index=False,
)

# ============================================================
# Micro-averaged segmentation metrics
# ============================================================

micro_rows = []

for prompt, category_name in CATEGORY_MAP.items():

    category_df = per_image_df[
        per_image_df["category"] == category_name
        ]

    row = {
        "prompt": prompt,
        "category": category_name,
    }

    for threshold in IOU_THRESHOLDS:
        suffix = str(int(threshold * 100))

        tp = int(category_df[f"tp_{suffix}"].sum())
        fp = int(category_df[f"fp_{suffix}"].sum())
        fn = int(category_df[f"fn_{suffix}"].sum())

        precision = (
            tp / (tp + fp)
            if tp + fp > 0 else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0 else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )

        row[f"tp_{suffix}"] = tp
        row[f"fp_{suffix}"] = fp
        row[f"fn_{suffix}"] = fn

        row[f"micro_precision_{suffix}"] = precision
        row[f"micro_recall_{suffix}"] = recall
        row[f"micro_f1_{suffix}"] = f1

    micro_rows.append(row)

micro_df = pd.DataFrame(micro_rows)

micro_path = os.path.join(
    OUTPUT_DIR,
    "sam3_per_category_micro_metrics.csv",
)

micro_df.to_csv(
    micro_path,
    index=False,
)

# ============================================================
# Print remaining results
# ============================================================

# Count metrics were already printed by report_inference_style above.
print("\n========== MICRO-AVERAGED SEGMENTATION ==========\n")
print(micro_df.to_string(index=False))

print("\n========== SAVED RESULTS ==========\n")
print(per_image_path)
print(count_path)
print(summary_path)
print(micro_path)


# ============================================================
# Visualization
# ============================================================

def draw_instance_masks(ax, image, masks, color, title):
    """
    Display an image with instance-mask boundaries.
    """

    ax.imshow(image)

    for mask in masks:

        if mask.sum() == 0:
            continue

        ax.contour(
            mask,
            levels=[0.5],
            colors=[color],
            linewidths=1.0,
        )

    ax.set_title(title, fontsize=10)
    ax.axis("off")


def draw_comparison(ax, image, gt_masks, pred_masks, title):
    """
    Overlay ground-truth and predicted boundaries.

    Green = ground truth
    Red   = SAM3 prediction
    """

    ax.imshow(image)

    # Ground-truth boundaries.
    for mask in gt_masks:

        if mask.sum() == 0:
            continue

        ax.contour(
            mask,
            levels=[0.5],
            colors=["lime"],
            linewidths=1.2,
        )

    # Predicted boundaries.
    for mask in pred_masks:

        if mask.sum() == 0:
            continue

        ax.contour(
            mask,
            levels=[0.5],
            colors=["red"],
            linewidths=0.8,
        )

    ax.set_title(title, fontsize=10)
    ax.axis("off")


# ============================================================
# Select validation images
# ============================================================

rng = np.random.default_rng(VISUALIZATION_SEED)

selected_image_ids = rng.choice(
    image_ids,
    size=min(NUM_VISUALIZATION_IMAGES, len(image_ids)),
    replace=False,
)

print(
    f"\nGenerating SAM3 visualization PDF "
    f"for {len(selected_image_ids)} images..."
)

# ============================================================
# Generate visualization PDF
# ============================================================

with PdfPages(PDF_PATH) as pdf:
    for image_id in tqdm(
            selected_image_ids,
            desc="Creating SAM3 visualization PDF",
    ):

        # ----------------------------------------------------
        # Load original image
        # ----------------------------------------------------

        image = get_original_image(dataset, image_id)

        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))

        image = image.convert("RGB")

        # Resize image to match mask resolution.
        image_resized = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR,
        )

        image_np = np.asarray(image_resized)

        # ----------------------------------------------------
        # Create figure
        # ----------------------------------------------------

        fig, axes = plt.subplots(
            nrows=3,
            ncols=4,
            figsize=(16, 12),
        )

        fig.suptitle(
            f"SAM3 Predictions vs. Ground Truth | Image ID: {image_id}",
            fontsize=15,
            fontweight="bold",
        )

        # ----------------------------------------------------
        # Visualize each category
        # ----------------------------------------------------

        for row, (prompt, category_name) in enumerate(
                CATEGORY_MAP.items()
        ):
            # Ground-truth masks.
            gt_masks = get_category_gt_masks(
                dataset,
                image_id,
                category_name,
            )

            gt_count = len(gt_masks)

            # SAM3 predictions for this category's prompt.
            pred_masks, pred_scores = run_sam3(
                image,
                prompt,
            )

            pred_count = len(pred_masks)

            # Calculate segmentation metrics.
            metrics = evaluate_instance_masks(
                pred_masks,
                gt_masks,
            )

            # Mean prediction confidence.
            mean_confidence = (
                float(pred_scores.mean())
                if len(pred_scores) > 0
                else 0.0
            )

            # ------------------------------------------------
            # Column 1: Original image
            # ------------------------------------------------

            axes[row, 0].imshow(image_np)

            axes[row, 0].set_title(
                "Original Image",
                fontsize=10,
            )

            axes[row, 0].set_ylabel(
                category_name,
                fontsize=12,
                fontweight="bold",
            )

            axes[row, 0].axis("off")

            # ------------------------------------------------
            # Column 2: Ground truth
            # ------------------------------------------------

            draw_instance_masks(
                axes[row, 1],
                image_np,
                gt_masks,
                color="lime",
                title=f"Ground Truth: {gt_count} instances",
            )

            # ------------------------------------------------
            # Column 3: SAM3 predictions
            # ------------------------------------------------

            draw_instance_masks(
                axes[row, 2],
                image_np,
                pred_masks,
                color="red",
                title=(
                    f"SAM3: {pred_count} predicted instances\n"
                    f"Prompt: '{prompt}' | "
                    f"Mean confidence: {mean_confidence:.3f}"
                ),
            )

            # ------------------------------------------------
            # Column 4: Overlay
            # ------------------------------------------------

            draw_comparison(
                axes[row, 3],
                image_np,
                gt_masks,
                pred_masks,
                title=(
                    f"GT: {gt_count} | Predicted: {pred_count}\n"
                    f"F1@50: {metrics['f1_50']:.3f} | "
                    f"F1@75: {metrics['f1_75']:.3f}"
                ),
            )

        # ----------------------------------------------------
        # Layout
        # ----------------------------------------------------

        plt.tight_layout(
            rect=[0, 0, 1, 0.96]
        )

        pdf.savefig(
            fig,
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(fig)

print("\n========== VISUALIZATION ==========\n")
print(f"Visualization PDF saved: {PDF_PATH}")
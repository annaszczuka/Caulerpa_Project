
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.caulerpa_model import CaulerpaCNN
from datasets.caulerpa_dataset import CaulerpaDataset, collate_fn


IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32,
)

IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32,
)

CATEGORY_NAMES = ["leaf", "bud", "stem"]

SUPPORTED_VERSIONS = (1, 2, 3)

# Old checkpoint version -> current architecture version.
OLD_TO_NEW_VERSION = {
    4: 1,
    5: 2,
    6: 3,
}


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------

def load_model(checkpoint_path, device, expected_version=None):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    checkpoint_version = int(checkpoint["version"])

    # Translate old checkpoint version numbers to new architecture numbers.
    version_map = {
        4: 1,
        5: 2,
        6: 3,
    }

    version = version_map.get(checkpoint_version, checkpoint_version)

    if version not in (1, 2, 3):
        raise ValueError(
            f"Unsupported checkpoint version: {checkpoint_version}"
        )

    if expected_version is not None and version != expected_version:
        raise ValueError(
            f"Checkpoint maps to V{version}, but --version V{expected_version} was requested."
        )

    state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))

    if state_dict is None:
        raise KeyError("Checkpoint does not contain a model state dictionary.")

    # Rename old V4/V5/V6 parameter prefixes to the new V1/V2/V3 prefixes.
    old_architecture_version = checkpoint_version
    if old_architecture_version in (4, 5, 6):
        state_dict = {
            key.replace(
                f"_v{old_architecture_version}",
                f"_v{version}",
            ): value
            for key, value in state_dict.items()
        }

    model = CaulerpaCNN(version=version, pretrained=False)

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    print(
        f"Loaded checkpoint V{checkpoint_version} "
        f"using current architecture V{version}"
    )

    return model, version


# --------------------------------------------------------------------------
# Image utilities
# --------------------------------------------------------------------------

def image_for_display(image_tensor, normalization="imagenet"):
    """Convert a normalized CHW tensor into an RGB image in [0, 1]."""

    image = (
        image_tensor.detach()
        .cpu()
        .float()
        .permute(1, 2, 0)
        .numpy()
    )

    if normalization == "imagenet":
        image = image * IMAGENET_STD + IMAGENET_MEAN

    return np.clip(image, 0.0, 1.0)


def round_counts(values):
    """Round to the nearest non-negative integer (half rounds up)."""

    return np.maximum(
        0,
        np.floor(np.asarray(values) + 0.5),
    ).astype(int)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def compute_metrics(gt, pred, names):
    """
    gt, pred: arrays of shape (N, C).

    Returns metrics for each category and an overall row
    pooling all category observations.
    """

    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)

    rounded = round_counts(pred)

    def metrics_for(g, p, r, label):

        err = p - g
        rounded_err = r - g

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
            "rounded_mae": float(np.mean(np.abs(rounded_err))),
            "rounded_rmse": float(
                np.sqrt(np.mean(rounded_err ** 2))
            ),
            "exact_match_acc": float(np.mean(r == g)),
            "within_1_acc": float(
                np.mean(np.abs(rounded_err) <= 1)
            ),
            "within_2_acc": float(
                np.mean(np.abs(rounded_err) <= 2)
            ),
            "r2": (
                float(1.0 - ss_res / ss_tot)
                if ss_tot > 0
                else float("nan")
            ),
            "total_count_error_pct": (
                float(
                    100.0 * (p.sum() - g.sum()) / g.sum()
                )
                if g.sum() > 0
                else float("nan")
            ),
        }

    results = []

    for i, name in enumerate(names):

        results.append(
            metrics_for(
                gt[:, i],
                pred[:, i],
                rounded[:, i],
                name,
            )
        )

    if len(names) > 1:

        results.append(
            metrics_for(
                gt.ravel(),
                pred.ravel(),
                rounded.ravel(),
                "overall",
            )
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
        "category",
        "n",
        "GT sum",
        "Pred sum",
        "MAE",
        "RMSE",
        "Bias",
        "rMAE",
        "Exact",
        "±1",
        "R2",
    ]

    print("\n=== Error metrics ===")

    print(
        " ".join(
            f"{h:>9}" if i else f"{h:<9}"
            for i, h in enumerate(headers)
        )
    )

    for result in results:

        print(
            " ".join(
                fmt.format(result[key])
                for key, fmt in cols
            )
        )

    print(
        "(MAE/RMSE on raw predictions; rMAE/Exact/±1 on rounded "
        "predictions; Bias = mean(pred - GT))"
    )


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def save_prediction_figure(
    image_tensor,
    predicted_counts,
    ground_truth_counts,
    version,
    image_number,
    output_path,
    normalization="imagenet",
):
    """Save the input image alongside leaf, bud, and stem predictions."""

    image = image_for_display(
        image_tensor,
        normalization,
    )

    predicted_counts = np.asarray(
        predicted_counts,
        dtype=np.float64,
    )

    ground_truth_counts = np.asarray(
        ground_truth_counts,
        dtype=np.float64,
    )

    rounded_counts = round_counts(predicted_counts)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
    )

    # Input image
    axes[0].imshow(image)
    axes[0].set_title("Input Caulerpa Image")
    axes[0].axis("off")

    # Count comparison
    x = np.arange(len(CATEGORY_NAMES))
    bar_width = 0.35

    axes[1].bar(
        x - bar_width / 2,
        ground_truth_counts,
        bar_width,
        label="Ground truth",
    )

    axes[1].bar(
        x + bar_width / 2,
        predicted_counts,
        bar_width,
        label="Prediction",
    )

    axes[1].set_xticks(x)

    axes[1].set_xticklabels(
        [name.capitalize() for name in CATEGORY_NAMES]
    )

    axes[1].set_ylabel("Object count")

    axes[1].set_title(
        f"V{version}: Category Count Predictions"
    )

    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    comparison = "\n".join(
        (
            f"{name.capitalize()}: GT={int(round(gt))}, "
            f"Pred={pred:.2f} (rounded={rounded})"
        )
        for name, gt, pred, rounded in zip(
            CATEGORY_NAMES,
            ground_truth_counts,
            predicted_counts,
            rounded_counts,
        )
    )

    axes[1].text(
        0.5,
        -0.22,
        comparison,
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontsize=9,
    )

    fig.suptitle(
        f"CaulerpaCNN V{version} — image {image_number}",
        fontsize=14,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_scatter_figure(gt, pred, names, output_path):
    """Plot predicted versus ground-truth counts for each category."""

    fig, axes = plt.subplots(
        1,
        len(names),
        figsize=(5 * len(names), 4.5),
        squeeze=False,
    )

    for i, name in enumerate(names):

        ax = axes[0, i]

        ax.scatter(
            gt[:, i],
            pred[:, i],
            s=14,
            alpha=0.6,
        )

        top = max(
            gt[:, i].max(),
            pred[:, i].max(),
            1,
        ) * 1.05

        ax.plot(
            [0, top],
            [0, top],
            "k--",
            linewidth=1,
        )

        ax.set_xlim(0, top)
        ax.set_ylim(0, top)

        ax.set_xlabel("Ground truth count")
        ax.set_ylabel("Predicted count")
        ax.set_title(name.capitalize())
        ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


# --------------------------------------------------------------------------
# Main inference
# --------------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a CaulerpaCNN checkpoint on a dataset split. "
            "Saves per-image predictions, error metrics, and figures."
        )
    )

    parser.add_argument(
        "--data-root",
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--version",
        type=int,
        choices=list(SUPPORTED_VERSIONS),
        default=None,
        help=(
            "Optional expected CURRENT architecture version. "
            "Old checkpoint versions V4/V5/V6 are automatically mapped "
            "to V1/V2/V3."
        ),
    )

    parser.add_argument(
        "--split",
        default="val",
        choices=["train", "val"],
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--num-images",
        type=int,
        default=0,
        help="Limit the number of evaluated images. 0 = whole split.",
    )

    parser.add_argument(
        "--num-figures",
        type=int,
        default=15,
        help="Number of per-image figures to save (-1 = all, 0 = none).",
    )

    parser.add_argument(
        "--output-dir",
        default="inference",
    )

    parser.add_argument(
        "--normalization",
        choices=["imagenet", "none"],
        default="imagenet",
        help="Use imagenet if the dataset applies ImageNet normalization.",
    )

    args = parser.parse_args()

    # --------------------------------------------------------------
    # Device
    # --------------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # --------------------------------------------------------------
    # Load model
    # --------------------------------------------------------------

    model, version = load_model(
        args.checkpoint,
        device,
        expected_version=args.version,
    )

    # --------------------------------------------------------------
    # Dataset
    # --------------------------------------------------------------

    dataset = CaulerpaDataset(
        root=args.data_root,
        split=args.split,
        image_size=args.image_size,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    # --------------------------------------------------------------
    # Output directory
    # --------------------------------------------------------------

    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    limit = (
        args.num_images
        if args.num_images > 0
        else None
    )

    rows = []
    all_gt = []
    all_pred = []

    image_number = 0

    model.eval()

    # --------------------------------------------------------------
    # Inference loop
    # --------------------------------------------------------------

    with torch.inference_mode():

        for batch in tqdm(
            loader,
            desc="Running inference",
        ):

            images = batch["images"].to(
                device,
                non_blocking=True,
            )

            outputs = model(images)

            predictions = outputs["counts"]

            if (
                predictions.ndim != 2
                or predictions.shape[1] != 3
            ):
                raise ValueError(
                    "Expected model output 'counts' to have shape "
                    f"[batch_size, 3], but received "
                    f"{tuple(predictions.shape)}."
                )

            ground_truth = batch["category_counts"]

            if (
                ground_truth.ndim != 2
                or ground_truth.shape[1] != 3
            ):
                raise ValueError(
                    "Expected batch['category_counts'] to have shape "
                    f"[batch_size, 3], but received "
                    f"{tuple(ground_truth.shape)}."
                )

            for batch_index in range(images.shape[0]):

                image_number += 1

                pred = (
                    predictions[batch_index]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )

                gt = (
                    ground_truth[batch_index]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )

                rounded = round_counts(pred)

                row = {
                    "image_number": image_number,
                    "split": args.split,
                    "model_version": version,
                }

                # --------------------------------------------------
                # Save category predictions
                # --------------------------------------------------

                for i, name in enumerate(CATEGORY_NAMES):

                    row[f"ground_truth_{name}"] = int(round(gt[i]))

                    row[f"predicted_{name}"] = float(pred[i])

                    row[f"rounded_predicted_{name}"] = int(
                        rounded[i]
                    )

                    row[f"error_{name}"] = float(
                        pred[i] - gt[i]
                    )

                    row[f"absolute_error_{name}"] = float(
                        abs(pred[i] - gt[i])
                    )

                    row[f"rounded_absolute_error_{name}"] = int(
                        abs(rounded[i] - round(gt[i]))
                    )

                all_gt.append(gt)
                all_pred.append(pred)

                # --------------------------------------------------
                # Save visualization
                # --------------------------------------------------

                make_figure = (
                    args.num_figures < 0
                    or image_number <= args.num_figures
                )

                if make_figure:

                    figure_path = (
                        output_dir
                        / f"prediction_{image_number:04d}.png"
                    )

                    save_prediction_figure(
                        image_tensor=images[batch_index],
                        predicted_counts=pred,
                        ground_truth_counts=gt,
                        version=version,
                        image_number=image_number,
                        output_path=figure_path,
                        normalization=args.normalization,
                    )

                    row["visualization"] = str(figure_path)

                else:

                    row["visualization"] = ""

                rows.append(row)

                if (
                    limit is not None
                    and image_number >= limit
                ):
                    break

            if (
                limit is not None
                and image_number >= limit
            ):
                break

    # --------------------------------------------------------------
    # Save per-image predictions
    # --------------------------------------------------------------

    csv_path = output_dir / "predictions.csv"

    if rows:

        with csv_path.open("w", newline="") as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(rows[0].keys()),
            )

            writer.writeheader()
            writer.writerows(rows)

    print(
        f"\nSaved {len(rows)} per-image predictions to: {csv_path}"
    )

    # --------------------------------------------------------------
    # Error metrics
    # --------------------------------------------------------------

    if all_gt:

        gt_arr = np.stack(all_gt)
        pred_arr = np.stack(all_pred)

        results = compute_metrics(
            gt_arr,
            pred_arr,
            CATEGORY_NAMES,
        )

        print_metrics(results)

        # Metrics CSV
        metrics_csv = output_dir / "metrics.csv"

        with metrics_csv.open("w", newline="") as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(results[0].keys()),
            )

            writer.writeheader()
            writer.writerows(results)

        # Metrics JSON
        metrics_json = output_dir / "metrics.json"

        with metrics_json.open("w") as f:

            json.dump(
                {
                    "checkpoint": str(args.checkpoint),
                    "split": args.split,
                    "saved_checkpoint_version": int(
                        torch.load(
                            args.checkpoint,
                            map_location="cpu",
                            weights_only=False,
                        )["version"]
                    ),
                    "model_version": version,
                    "categories": CATEGORY_NAMES,
                    "metrics": results,
                },
                f,
                indent=2,
            )

        # Predicted versus ground-truth scatter plot
        scatter_path = output_dir / "pred_vs_gt_scatter.png"

        save_scatter_figure(
            gt_arr,
            pred_arr,
            CATEGORY_NAMES,
            scatter_path,
        )

        print(f"\nMetrics: {metrics_csv}")
        print(f"Metrics (JSON): {metrics_json}")
        print(f"Scatter plot: {scatter_path}")

    else:

        print(
            "No images were evaluated, so no metrics were computed."
        )


if __name__ == "__main__":
    main()

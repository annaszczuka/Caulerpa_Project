
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.caulerpa_model import CaulerpaCNN
from utils.losses import compute_losses
from datasets.caulerpa_dataset import CaulerpaDataset, collate_fn


def run_epoch(model, loader, optimizer, device, version, train=True):

    model.train(train)

    # Keep frozen ResNet-50 backbone in evaluation mode
    model.backbone.eval()

    totals = {}

    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for batch in tqdm(loader, leave=False):

            # Move required tensors to device
            batch["images"] = batch["images"].to(device)
            batch["category_counts"] = batch["category_counts"].to(device)

            # Forward pass
            outputs = model(batch["images"])

            # Calculate losses
            loss, parts = compute_losses(
                outputs,
                batch,
                version
            )

            # Backpropagation
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            # Track total loss
            totals.setdefault("total", []).append(
                loss.detach().item()
            )

            # Track individual category losses
            for name, value in parts.items():
                totals.setdefault(name, []).append(
                    value.detach().item()
                )

    return {
        k: sum(v) / max(len(v), 1)
        for k, v in totals.items()
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", required=True)

    parser.add_argument(
        "--version",
        type=int,
        choices=[1, 2, 3],
        default=1
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--no-pretrained", action="store_true")

    parser.add_argument(
        "--augmentation",
        type=str,
        default="none",
        choices=["none", "basic", "morphology"],
    )

    parser.add_argument(
        "--crop-probability",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--experiment",
        choices=[
            "A0", "A", "B", "C", "D",
            "E", "F", "G", "H", "I", "J"
        ],
        default="B"
    )

    # Optional training and validation loss tracking
    parser.add_argument(
        "--track-loss",
        action="store_true",
        help="Save per-epoch training and validation losses to CSV"
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # --------------------------------------------------
    # Datasets
    # --------------------------------------------------

    train_ds = CaulerpaDataset(
        root=args.data_root,
        split="train",
        image_size=args.image_size,
        augmentation=args.augmentation,
        crop_probability=args.crop_probability,
        experiment=args.experiment
    )

    val_ds = CaulerpaDataset(
        root=args.data_root,
        split="val",
        image_size=args.image_size,
        augmentation="none"
    )

    # --------------------------------------------------
    # Data loaders
    # --------------------------------------------------

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda")
    )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = CaulerpaCNN(
        version=args.version,
        pretrained=not args.no_pretrained
    ).to(device)

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    # --------------------------------------------------
    # Checkpoint and output directories
    # --------------------------------------------------

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")

    # Optional loss tracking
    loss_history = []

    if args.track_loss:
        loss_file = (
            output_dir / f"v{args.version}_loss_history.csv"
        )

        print(f"Loss tracking enabled: {loss_file}")

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    for epoch in range(args.epochs):

        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.version,
            train=True
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            optimizer,
            device,
            args.version,
            train=False
        )

        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("Train:", train_metrics)
        print("Val:  ", val_metrics)

        # --------------------------------------------------
        # Save training and validation loss history
        # --------------------------------------------------

        if args.track_loss:

            loss_history.append({
                "epoch": epoch + 1,
                "train_loss": train_metrics["total"],
                "val_loss": val_metrics["total"],
                "train_leaf": train_metrics["leaf_count"],
                "val_leaf": val_metrics["leaf_count"],
                "train_bud": train_metrics["bud_count"],
                "val_bud": val_metrics["bud_count"],
                "train_stem": train_metrics["stem_count"],
                "val_stem": val_metrics["stem_count"],
            })

            # Update CSV after every epoch
            with open(loss_file, "w", newline="") as f:

                fieldnames = [
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "train_leaf",
                    "val_leaf",
                    "train_bud",
                    "val_bud",
                    "train_stem",
                    "val_stem",
                ]

                writer = csv.DictWriter(
                    f,
                    fieldnames=fieldnames
                )

                writer.writeheader()
                writer.writerows(loss_history)

        # --------------------------------------------------
        # Save checkpoints
        # --------------------------------------------------

        score = val_metrics["total"]

        checkpoint = {
            "epoch": epoch + 1,
            "version": args.version,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }

        torch.save(
            checkpoint,
            output_dir / f"v{args.version}_latest.pt"
        )

        if score < best_val:

            best_val = score

            torch.save(
                checkpoint,
                output_dir / f"v{args.version}_best.pt"
            )

            print(f"New best validation loss: {best_val:.4f}")


if __name__ == "__main__":
    main()

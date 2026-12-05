
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from matplotlib.backends.backend_pdf import PdfPages

from datasets.caulerpa_dataset import CaulerpaDataset, collate_fn


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

dataset = CaulerpaDataset(
    root="/home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset",
    split="train"
)

print("Dataset size:", len(dataset))


# --------------------------------------------------
# 2. Load 5 images
# --------------------------------------------------

loader = DataLoader(
    dataset,
    batch_size=5,
    shuffle=True,
    collate_fn=collate_fn
)

batch = next(iter(loader))

print("Loaded images:", batch["images"].shape)


# --------------------------------------------------
# 3. ImageNet normalization parameters
# --------------------------------------------------

mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# --------------------------------------------------
# 4. Save visualizations to PDF
# --------------------------------------------------

output_pdf = "caulerpa_annotations.pdf"

with PdfPages(output_pdf) as pdf:

    for i in range(5):

        # Get image
        image = batch["images"][i].cpu()

        # Reverse ImageNet normalization
        image = image * std + mean
        image = image.clamp(0, 1)

        image = image.permute(1, 2, 0).numpy()

        # Get annotations
        masks = batch["masks"][i].cpu().numpy()
        tip_heatmap = batch["tip_heatmaps"][i, 0].cpu().numpy()

        count = int(batch["counts"][i].item())
        image_id = batch["image_ids"][i].item()

        # --------------------------------------------------
        # Create figure
        # --------------------------------------------------

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        fig.suptitle(
            f"Image ID: {image_id} | Leaf count: {count}",
            fontsize=16
        )

        # --------------------------------------------------
        # Panel 1: Original image
        # --------------------------------------------------

        axes[0].imshow(image)
        axes[0].set_title("Original Image")

        # --------------------------------------------------
        # Panel 2: Instance segmentation masks
        # --------------------------------------------------

        axes[1].imshow(image)

        for j, mask in enumerate(masks):
            if mask.sum() > 0:
                axes[1].contour(
                    mask,
                    levels=[0.5],
                    linewidths=1.2
                )

        axes[1].set_title(f"Leaf Instance Masks ({len(masks)})")

        # --------------------------------------------------
        # Panel 3: Leaf-tip heatmap
        # --------------------------------------------------

        axes[2].imshow(image)
        axes[2].imshow(
            tip_heatmap,
            cmap="jet",
            alpha=0.6,
            vmin=0,
            vmax=1
        )

        axes[2].set_title("Generated Leaf-Tip Heatmap")

        # --------------------------------------------------
        # Formatting
        # --------------------------------------------------

        for ax in axes:
            ax.axis("off")

        plt.tight_layout()

        # Save current page to PDF
        pdf.savefig(fig, bbox_inches="tight")

        plt.close(fig)


print(f"Saved visualization PDF to: {output_pdf}")

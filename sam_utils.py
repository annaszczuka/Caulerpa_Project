import numpy as np
from PIL import Image
from pathlib import Path


def get_original_image(dataset, image_id):
    """
    Load the original RGB image corresponding to a COCO image ID.
    """
    image_info = dataset.coco.loadImgs([int(image_id)])[0]

    image_path = dataset.image_dir / image_info["file_name"]

    return Image.open(image_path).convert("RGB")


def get_ground_truth(batch, index):
    """
    Extract ground-truth masks and count from your dataloader batch.
    """
    gt_masks = batch["masks"][index].numpy().astype(bool)
    gt_count = int(batch["counts"][index].item())

    return gt_masks, gt_count

import torch
import torch.nn.functional as F


def compute_losses(outputs, batch, version):
    """
    Computes count prediction losses for CaulerpaCNN.

    V1: Independent leaf, bud, and stem count heads.
    V2: Shared feature refinement + average/max pooling.
    V3: Category-adaptive average/max pooling.

    All versions predict three categories.

    Args:
        outputs: Model output dictionary.
        batch: Batch dictionary containing category_counts.
        version: Model version (1, 2, or 3).

    Returns:
        total: Combined count loss.
        losses: Dictionary of individual category losses.
    """

    if version not in (1, 2, 3):
        raise ValueError("version must be 1, 2, or 3")

    losses = {}

    # Predictions and targets
    predictions = outputs["counts"]
    targets = batch["category_counts"]

    # --------------------------------------------------
    # Leaf count loss
    # --------------------------------------------------
    losses["leaf_count"] = F.mse_loss(
        predictions[:, 0],
        targets[:, 0]
    )

    # --------------------------------------------------
    # Bud count loss
    # --------------------------------------------------
    losses["bud_count"] = F.mse_loss(
        predictions[:, 1],
        targets[:, 1]
    )

    # --------------------------------------------------
    # Stem count loss
    # --------------------------------------------------
    losses["stem_count"] = F.mse_loss(
        predictions[:, 2],
        targets[:, 2]
    )

    # --------------------------------------------------
    # Combined count loss
    # Equal weighting across the three categories
    # --------------------------------------------------
    losses["count"] = (
        losses["leaf_count"]
        + losses["bud_count"]
        + losses["stem_count"]
    ) / 3.0

    total = losses["count"]

    return total, losses

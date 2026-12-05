from pathlib import Path
import argparse
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from pycocotools.coco import COCO
from skimage.morphology import skeletonize
from scipy.ndimage import convolve


# ---------------------------------------------------------
# Skeleton endpoint extraction
# ---------------------------------------------------------

def get_skeleton_endpoints(mask):
    """Extract skeleton endpoints as (x, y) coordinates."""

    skeleton = skeletonize(mask > 0, method="zhang")

    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0

    neighbors = convolve(
        skeleton.astype(np.uint8),
        kernel,
        mode="constant",
        cval=0
    )

    endpoints = np.argwhere(skeleton & (neighbors == 1))

    return [(int(col), int(row)) for row, col in endpoints]


# ---------------------------------------------------------
# Augmentation utilities
# ---------------------------------------------------------

def apply_random_flips(image, masks):
    """Apply matching horizontal and vertical flips."""

    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        masks = np.flip(masks, axis=2).copy()

    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        masks = np.flip(masks, axis=1).copy()

    return image, masks


def crop_and_filter(
    image,
    masks,
    left,
    top,
    right,
    bottom,
    min_visible_fraction=0.5
):
    """
    Crop image and masks.

    An instance is retained only if at least
    min_visible_fraction of its original area remains.
    """

    cropped_image = image.crop((left, top, right, bottom))

    original_areas = masks.sum(axis=(1, 2))
    cropped_masks = masks[:, top:bottom, left:right]
    visible_areas = cropped_masks.sum(axis=(1, 2))

    visible_fraction = (
        visible_areas / np.maximum(original_areas, 1)
    )

    retained = (
        (original_areas > 0)
        & (visible_fraction >= min_visible_fraction)
    )

    return cropped_image, cropped_masks[retained], retained


# ---------------------------------------------------------
# Basic random crop
# ---------------------------------------------------------

def basic_random_crop(
    image,
    masks,
    output_size=256,
    min_scale=0.80,
    max_scale=1.0,
    crop_probability=0.5
):
    """Basic random crop with configurable probability."""

    if not 0.0 <= crop_probability <= 1.0:
        raise ValueError("crop_probability must be between 0 and 1")

    if random.random() >= crop_probability:
        return image, masks, np.ones(len(masks), dtype=bool)

    width, height = image.size
    scale = random.uniform(min_scale, max_scale)

    crop_w = max(1, int(width * scale))
    crop_h = max(1, int(height * scale))

    left = random.randint(0, width - crop_w)
    top = random.randint(0, height - crop_h)

    return crop_and_filter(
        image,
        masks,
        left,
        top,
        left + crop_w,
        top + crop_h,
        min_visible_fraction=0.5
    )


# ---------------------------------------------------------
# Morphology-aware crop experiments
# ---------------------------------------------------------

MORPHOLOGY_EXPERIMENTS = {
    "A0": {
        "crop_probability": 0.50,
        "scale_ranges": [(0.70, 0.95)],
        "scoring": "v2",
    },
    "A": {
        "crop_probability": 0.50,
        "scale_ranges": [(0.85, 1.00)],
        "scoring": "v2",
    },
    "B": {
        "crop_probability": 0.50,
        "scale_ranges": [(0.85, 1.00)],
        "scoring": "balanced",
    },
    "C": {
        "crop_probability": None,
        "scale_ranges": [
            (0.90, 1.00),
            (0.75, 0.90),
        ],
        "scoring": "balanced",
    },
    "D": {
        "crop_probability": 0.25,
        "scale_ranges": [(0.70, 0.95)],
        "scoring": "v2",
    },
    "E": {
        "crop_probability": 0.75,
        "scale_ranges": [(0.70, 0.95)],
        "scoring": "v2",
    },
    "F": {
        "crop_probability": 0.50,
        "scale_ranges": [(0.80, 0.95)],
        "scoring": "v2",
    },
    "G": {
        "crop_probability": 0.50,
        "scale_ranges": [(0.65, 0.90)],
        "scoring": "v2",
    },
}


def morphology_aware_crop(
    image,
    masks,
    category_ids,
    count_category_ids,
    experiment="A0",
    num_candidates=32,
    min_visible_fraction=0.70
):
    """
    Morphology-aware crop experiments A0, A, B, C, D, F, G.

    A0:
        Original Morphology V2 baseline.
        Crop probability 0.50.
        Scale 0.70-0.95.
        Original V2 scoring.

    A:
        Crop probability 0.50.
        Scale 0.85-1.00.
        Original V2 scoring.

    B:
        Crop probability 0.50.
        Scale 0.85-1.00.
        Balanced scoring.

    C:
        30% no crop.
        40% global crop, scale 0.90-1.00.
        30% local crop, scale 0.75-0.90.
        Balanced scoring.

    D:
        Crop probability 0.25.
        Scale 0.70-0.95.
        Original V2 scoring.

    F:
        Crop probability 0.50.
        Scale 0.80-0.95.
        Original V2 scoring.

    G:
        Crop probability 0.50.
        Scale 0.65-0.90.
        Original V2 scoring.

    All experiments:
        32 candidate crops.
        Minimum visible fraction 0.70.
    """

    if experiment not in MORPHOLOGY_EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment {experiment}. "
            f"Choose from {list(MORPHOLOGY_EXPERIMENTS.keys())}"
        )

    config = MORPHOLOGY_EXPERIMENTS[experiment]

    width, height = image.size
    num_instances = len(masks)

    if num_instances == 0:
        return image, masks, np.zeros(0, dtype=bool)

    # -----------------------------------------------------
    # Decide whether to crop and select crop scale.
    # -----------------------------------------------------

    if experiment == "C":

        decision = random.random()

        if decision < 0.30:
            return image, masks, np.ones(
                num_instances, dtype=bool
            )

        elif decision < 0.70:
            # 40% of all samples: global crop.
            min_scale, max_scale = 0.90, 1.00

        else:
            # 30% of all samples: local crop.
            min_scale, max_scale = 0.75, 0.90

    else:

        if random.random() >= config["crop_probability"]:
            return image, masks, np.ones(
                num_instances, dtype=bool
            )

        min_scale, max_scale = config["scale_ranges"][0]

    # -----------------------------------------------------
    # Identify valid instances and categories.
    # -----------------------------------------------------

    original_areas = masks.sum(
        axis=(1, 2)
    ).astype(np.float64)

    valid = original_areas > 0

    if not np.any(valid):
        return image, masks, np.zeros(
            num_instances, dtype=bool
        )

    leaf_id, bud_id, stem_id = count_category_ids

    leaf_instances = (category_ids == leaf_id) & valid
    bud_instances = (category_ids == bud_id) & valid
    stem_instances = (category_ids == stem_id) & valid

    # -----------------------------------------------------
    # Identify small leaves using the lower quartile.
    # -----------------------------------------------------

    if leaf_instances.any():

        leaf_areas = original_areas[leaf_instances]

        small_leaf_threshold = np.percentile(
            leaf_areas,
            25
        )

        small_leaves = (
            leaf_instances
            & (original_areas <= small_leaf_threshold)
        )

    else:

        small_leaves = np.zeros(
            num_instances,
            dtype=bool
        )

    # -----------------------------------------------------
    # Compute skeleton endpoints once per original leaf.
    # -----------------------------------------------------

    leaf_endpoints = {}

    for idx in np.where(leaf_instances)[0]:

        leaf_endpoints[idx] = get_skeleton_endpoints(
            masks[idx]
        )

    total_leaf_endpoints = sum(
        len(points)
        for points in leaf_endpoints.values()
    )

    # -----------------------------------------------------
    # Evaluate candidate crops.
    # -----------------------------------------------------

    best_score = -float("inf")
    best_crop = None

    for _ in range(num_candidates):

        scale = random.uniform(min_scale, max_scale)

        crop_w = max(
            1,
            min(width, int(width * scale))
        )

        crop_h = max(
            1,
            min(height, int(height * scale))
        )

        left = random.randint(0, width - crop_w)
        top = random.randint(0, height - crop_h)

        right = left + crop_w
        bottom = top + crop_h

        candidate_masks = masks[:, top:bottom, left:right]

        visible_areas = candidate_masks.sum(axis=(1, 2))

        visible_fraction = (
            visible_areas / np.maximum(original_areas, 1)
        )

        retained = (
            valid
            & (visible_fraction >= min_visible_fraction)
        )

        # Overall retention.
        overall_retention = (
            retained.sum() / max(valid.sum(), 1)
        )

        # Category-specific retention.
        def category_retention(category_mask):

            if category_mask.any():
                return (
                    (retained & category_mask).sum()
                    / category_mask.sum()
                )

            return overall_retention

        leaf_retention = category_retention(leaf_instances)
        small_leaf_retention = category_retention(small_leaves)
        bud_retention = category_retention(bud_instances)
        stem_retention = category_retention(stem_instances)

        # Leaf-tip retention.
        if total_leaf_endpoints > 0:

            retained_endpoints = 0

            for idx, endpoints in leaf_endpoints.items():

                if not retained[idx]:
                    continue

                for x, y in endpoints:

                    if (
                        left <= x < right
                        and top <= y < bottom
                    ):
                        retained_endpoints += 1

            tip_retention = (
                retained_endpoints / total_leaf_endpoints
            )

        else:

            tip_retention = leaf_retention

        # -------------------------------------------------
        # Experiment-specific scoring.
        # -------------------------------------------------

        if config["scoring"] == "v2":

            # Original Morphology V2 weights.
            score = (
                0.75 * overall_retention
                + 2.50 * leaf_retention
                + 1.50 * small_leaf_retention
                + 1.25 * tip_retention
                + 0.75 * bud_retention
                + 0.50 * stem_retention
            )

        else:

            # Balanced scoring used by B and C.
            score = (
                1.00 * overall_retention
                + 1.50 * leaf_retention
                + 1.00 * small_leaf_retention
                + 0.50 * tip_retention
                + 1.50 * bud_retention
                + 2.00 * stem_retention
            )

        if score > best_score:

            best_score = score

            best_crop = (
                left,
                top,
                right,
                bottom
            )

    # -----------------------------------------------------
    # Apply the best crop.
    # -----------------------------------------------------

    if best_crop is None:
        return image, masks, np.ones(
            num_instances,
            dtype=bool
        )

    left, top, right, bottom = best_crop

    return crop_and_filter(
        image,
        masks,
        left,
        top,
        right,
        bottom,
        min_visible_fraction=min_visible_fraction
    )


# ---------------------------------------------------------
# Image and mask resizing
# ---------------------------------------------------------

def resize_image(image, image_size):

    return image.resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR
    )


def resize_mask(mask, image_size):

    mask_image = Image.fromarray(
        mask.astype(np.uint8) * 255
    )

    mask_image = mask_image.resize(
        (image_size, image_size),
        Image.Resampling.NEAREST
    )

    return (
        (np.asarray(mask_image) > 0).astype(np.float32)
    )


# ---------------------------------------------------------
# Dataset
# ---------------------------------------------------------

class CaulerpaDataset(Dataset):
    """
    COCO-style Caulerpa dataset.

    Returns:
        image:           FloatTensor [3, H, W]
        masks:           FloatTensor [N_leaf, H, W]
        count:           FloatTensor scalar (leaf count)
        category_counts: FloatTensor [3] (leaf, bud, stem)
        tip_heatmap:     FloatTensor [1, H, W]
        has_tips:        BoolTensor scalar
        image_id:        integer COCO image ID
        original_size:   (height, width)
    """

    def __init__(
        self,
        root,
        split="train",
        image_size=256,
        sigma=3.0,
        augmentation="none",
        crop_probability=0.5,
        experiment="A0"
    ):

        self.root = Path(root)
        self.split = split
        self.image_dir = self.root / split

        self.annotation_file = (
            self.root
            / "annotations"
            / f"instances_no_roots_{split}2017.json"
        )

        self.image_size = int(image_size)
        self.sigma = float(sigma)

        valid_augmentations = [
            "none",
            "basic",
            "morphology"
        ]

        if augmentation not in valid_augmentations:
            raise ValueError(
                f"augmentation must be one of {valid_augmentations}"
            )

        self.crop_probability = float(crop_probability)

        if not 0.0 <= self.crop_probability <= 1.0:
            raise ValueError(
                "crop_probability must be between 0.0 and 1.0"
            )

        if experiment not in MORPHOLOGY_EXPERIMENTS:
            raise ValueError(
                f"experiment must be one of "
                f"{list(MORPHOLOGY_EXPERIMENTS.keys())}"
            )

        self.experiment = experiment

        # Disable augmentation on non-training splits.
        if split != "train" and augmentation != "none":

            print(
                f"Warning: augmentation disabled for split '{split}'."
            )

            augmentation = "none"

        if split != "train":
            self.crop_probability = 0.0

        self.augmentation = augmentation

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Image directory not found: {self.image_dir}"
            )

        if not self.annotation_file.exists():
            raise FileNotFoundError(
                f"COCO annotation file not found: {self.annotation_file}"
            )

        self.coco = COCO(str(self.annotation_file))

        # Find actual COCO category IDs by name.
        categories = self.coco.loadCats(
            self.coco.getCatIds()
        )

        category_ids = {
            category["name"].strip().lower(): category["id"]
            for category in categories
        }

        required_categories = ["leaf", "bud", "stem"]

        for name in required_categories:

            if name not in category_ids:
                raise ValueError(
                    f"Missing required category '{name}'. "
                    f"Available categories: {list(category_ids.keys())}"
                )

        self.leaf_category_id = category_ids["leaf"]

        # Fixed output order: leaf, bud, stem.
        self.count_category_ids = [
            category_ids["leaf"],
            category_ids["bud"],
            category_ids["stem"],
        ]

        self.category_to_index = {
            category_id: index
            for index, category_id in enumerate(
                self.count_category_ids
            )
        }

        self.image_ids = sorted(
            self.coco.getImgIds()
        )

        print(f"Loaded {split} dataset: {len(self.image_ids)} images")
        print(f"Augmentation: {self.augmentation}")
        print(f"Basic crop probability: {self.crop_probability}")
        print(f"Morphology experiment: {self.experiment}")

        if self.augmentation == "morphology":
            print(
                "Morphology configuration:",
                MORPHOLOGY_EXPERIMENTS[self.experiment]
            )

        print("COCO category IDs:")
        print(f"  Leaf: {category_ids['leaf']}")
        print(f"  Bud:  {category_ids['bud']}")
        print(f"  Stem: {category_ids['stem']}")

    def __len__(self):
        return len(self.image_ids)

    # -----------------------------------------------------
    # Leaf-tip heatmap
    # -----------------------------------------------------

    def _make_heatmap(
        self,
        points,
        height,
        width,
        original_size
    ):

        heatmap = np.zeros(
            (height, width),
            dtype=np.float32
        )

        if not points:
            return heatmap

        original_height, original_width = original_size

        yy, xx = np.mgrid[0:height, 0:width]

        for x, y in points:

            x = float(x) * width / original_width
            y = float(y) * height / original_height

            heatmap = np.maximum(
                heatmap,
                np.exp(
                    -(
                        (xx - x) ** 2
                        + (yy - y) ** 2
                    )
                    / (2 * self.sigma ** 2)
                )
            )

        return heatmap

    # -----------------------------------------------------
    # Load sample
    # -----------------------------------------------------

    def __getitem__(self, index):

        image_id = self.image_ids[index]

        image_info = self.coco.loadImgs([image_id])[0]

        image_path = self.image_dir / image_info["file_name"]

        image = Image.open(image_path).convert("RGB")

        original_size = (
            image.height,
            image.width
        )

        original_height = image.height
        original_width = image.width

        # -------------------------------------------------
        # Load relevant COCO annotations and masks.
        # -------------------------------------------------

        all_ann_ids = self.coco.getAnnIds(
            imgIds=[image_id],
            iscrowd=None
        )

        all_annotations = self.coco.loadAnns(all_ann_ids)

        relevant_annotations = [
            ann for ann in all_annotations
            if ann["category_id"] in self.category_to_index
        ]

        instance_masks = []
        instance_category_ids = []

        for ann in relevant_annotations:

            mask = self.coco.annToMask(ann).astype(np.uint8)

            if mask.sum() == 0:
                continue

            instance_masks.append(mask)
            instance_category_ids.append(ann["category_id"])

        if instance_masks:

            instance_masks = np.stack(
                instance_masks,
                axis=0
            )

            instance_category_ids = np.asarray(
                instance_category_ids,
                dtype=np.int64
            )

        else:

            instance_masks = np.zeros(
                (0, original_height, original_width),
                dtype=np.uint8
            )

            instance_category_ids = np.zeros(
                (0,),
                dtype=np.int64
            )

        # -------------------------------------------------
        # Apply augmentation.
        # -------------------------------------------------

        if self.augmentation in ("basic", "morphology"):

            image, instance_masks = apply_random_flips(
                image,
                instance_masks
            )

            if self.augmentation == "basic":

                image, instance_masks, retained = basic_random_crop(
                    image,
                    instance_masks,
                    output_size=self.image_size,
                    crop_probability=self.crop_probability
                )

            elif self.augmentation == "morphology":

                image, instance_masks, retained = morphology_aware_crop(
                    image,
                    instance_masks,
                    instance_category_ids,
                    self.count_category_ids,
                    experiment=self.experiment,
                    num_candidates=32,
                    min_visible_fraction=0.70
                )

            # Keep category labels synchronized with retained masks.
            instance_category_ids = instance_category_ids[retained]

        # -------------------------------------------------
        # Recalculate counts after augmentation.
        # -------------------------------------------------

        category_counts = np.zeros(
            3,
            dtype=np.float32
        )

        for category_id in instance_category_ids:

            category_index = self.category_to_index[category_id]
            category_counts[category_index] += 1

        category_counts = torch.tensor(
            category_counts,
            dtype=torch.float32
        )

        # -------------------------------------------------
        # Record image size before resizing.
        # -------------------------------------------------

        cropped_size = (
            image.height,
            image.width
        )

        # -------------------------------------------------
        # Resize image to model input resolution.
        # -------------------------------------------------

        image = resize_image(
            image,
            self.image_size
        )

        image = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        image = torch.from_numpy(
            image
        ).permute(2, 0, 1).contiguous()

        # ImageNet normalization for pretrained ResNet-50.
        mean = torch.tensor(
            [0.485, 0.456, 0.406],
            dtype=image.dtype
        )[:, None, None]

        std = torch.tensor(
            [0.229, 0.224, 0.225],
            dtype=image.dtype
        )[:, None, None]

        image = (image - mean) / std

        # -------------------------------------------------
        # Preserve leaf-only masks.
        # -------------------------------------------------

        leaf_indices = np.where(
            instance_category_ids == self.leaf_category_id
        )[0]

        masks = []
        all_tip_points = []

        for idx in leaf_indices:

            mask = instance_masks[idx]

            # Extract endpoints after geometric augmentation.
            points = get_skeleton_endpoints(mask)
            all_tip_points.extend(points)

            resized_mask = resize_mask(
                mask,
                self.image_size
            )

            if resized_mask.sum() == 0:
                continue

            masks.append(
                torch.from_numpy(resized_mask)
            )

        if masks:

            masks = torch.stack(
                masks,
                dim=0
            )

        else:

            masks = torch.zeros(
                (0, self.image_size, self.image_size),
                dtype=torch.float32
            )

        # -------------------------------------------------
        # Generate aligned leaf-tip heatmap.
        # -------------------------------------------------

        heatmap = self._make_heatmap(
            all_tip_points,
            self.image_size,
            self.image_size,
            cropped_size
        )

        has_tips = len(all_tip_points) > 0

        return {
            "image": image,
            "masks": masks,

            # Leaf count.
            "count": category_counts[0].clone(),

            # [leaf, bud, stem].
            "category_counts": category_counts,

            "tip_heatmap": torch.from_numpy(
                heatmap
            ).unsqueeze(0),

            "has_tips": torch.tensor(
                has_tips,
                dtype=torch.bool
            ),

            "image_id": torch.tensor(
                image_id,
                dtype=torch.long
            ),

            "original_size": torch.tensor(
                original_size,
                dtype=torch.long
            ),
        }


# ---------------------------------------------------------
# Collate function
# ---------------------------------------------------------

def collate_fn(batch):

    return {
        "images": torch.stack(
            [x["image"] for x in batch]
        ),

        "masks": [
            x["masks"] for x in batch
        ],

        "counts": torch.stack(
            [x["count"] for x in batch]
        ),

        "category_counts": torch.stack(
            [x["category_counts"] for x in batch]
        ),

        "tip_heatmaps": torch.stack(
            [x["tip_heatmap"] for x in batch]
        ),

        "has_tips": torch.stack(
            [x["has_tips"] for x in batch]
        ),

        "image_ids": torch.stack(
            [x["image_id"] for x in batch]
        ),

        "original_sizes": torch.stack(
            [x["original_size"] for x in batch]
        ),
    }


# ---------------------------------------------------------
# Dataset test
# ---------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        required=True
    )

    parser.add_argument(
        "--split",
        default="train"
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=256
    )

    parser.add_argument(
        "--augmentation",
        default="none",
        choices=["none", "basic", "morphology"]
    )

    parser.add_argument(
        "--crop-probability",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--experiment",
        choices=list(MORPHOLOGY_EXPERIMENTS.keys()),
        default="A0"
    )

    args = parser.parse_args()

    ds = CaulerpaDataset(
        root=args.root,
        split=args.split,
        image_size=args.image_size,
        augmentation=args.augmentation,
        crop_probability=args.crop_probability,
        experiment=args.experiment
    )

    sample = ds[0]

    print("\nDataset size:", len(ds))

    for key, value in sample.items():

        if torch.is_tensor(value):

            print(
                f"{key}: shape={tuple(value.shape)}, "
                f"dtype={value.dtype}, "
                f"value={value if value.numel() <= 3 else ''}"
            )

        else:

            print(key, value)

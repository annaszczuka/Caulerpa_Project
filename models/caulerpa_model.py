import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights


class CaulerpaCNN(nn.Module):
    """
    V1: Independent leaf, bud, and stem count heads.

    V2: Shared feature refinement with global average/max pooling
        and independent leaf, bud, and stem count heads.

    V3: Category-adaptive average/max pooling with independent
        leaf, bud, and stem count heads.

    All versions share a frozen ResNet-50 backbone.
    """

    def __init__(self, version=1, pretrained=True):
        super().__init__()

        if version not in (1, 2, 3):
            raise ValueError("version must be 1, 2, or 3")

        self.version = version

        # Shared ResNet-50 backbone
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        backbone = resnet50(weights=weights)

        self.backbone = nn.Sequential(
            *list(backbone.children())[:-2]
        )

        # Freeze ResNet-50 backbone weights
        for param in self.backbone.parameters():
            param.requires_grad = False

        # V1: Independent leaf, bud, and stem count heads
        if version == 1:
            self.count_heads = nn.ModuleDict({
                "leaf": self._make_count_head(),
                "bud": self._make_count_head(),
                "stem": self._make_count_head(),
            })

        # V2: Shared feature refinement + global average/max pooling
        if version == 2:
            self.feature_refinement = nn.Sequential(
                nn.Conv2d(2048, 256, kernel_size=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),

                nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
            )

            self.global_projection = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
            )

            self.count_heads_v2 = nn.ModuleDict({
                "leaf": self._make_v2_count_head(),
                "bud": self._make_v2_count_head(),
                "stem": self._make_v2_count_head(),
            })

        # V3: Category-adaptive average/max pooling
        if version == 3:
            self.feature_refinement_v3 = nn.Sequential(
                nn.Conv2d(2048, 256, kernel_size=1, bias=False),
                nn.GroupNorm(32, 256),
                nn.ReLU(inplace=True),

                nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(32, 256),
                nn.ReLU(inplace=True),
            )

            # Learnable max-pooling contribution for each category.
            # sigmoid(alpha) gives a value between 0 and 1.
            self.pooling_weights = nn.Parameter(
                torch.tensor([-2.0, 0.0, 0.0])
            )

            self.count_heads_v3 = nn.ModuleDict({
                "leaf": self._make_v3_count_head(),
                "bud": self._make_v3_count_head(),
                "stem": self._make_v3_count_head(),
            })

    @staticmethod
    def _make_count_head():
        """
        V1: Creates an individual count prediction head.
        Each head receives the shared 2048-channel ResNet features.
        """
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(2048, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    @staticmethod
    def _make_v2_count_head():
        """V2: Category-specific count prediction head."""
        return nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    @staticmethod
    def _make_v3_count_head():
        """V3: Category-specific count prediction head."""
        return nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, images):

        # Extract shared visual features
        features = self.backbone(images)

        outputs = {}

        # V1: Predict leaf, bud, and stem counts
        if self.version == 1:

            leaf_count = self.count_heads["leaf"](
                features
            ).squeeze(1)

            bud_count = self.count_heads["bud"](
                features
            ).squeeze(1)

            stem_count = self.count_heads["stem"](
                features
            ).squeeze(1)

            # Shape: [batch_size, 3]
            # Column order: leaf, bud, stem
            outputs["counts"] = torch.stack(
                [leaf_count, bud_count, stem_count],
                dim=1,
            )

        # V2: Shared feature refinement + average/max pooling
        if self.version == 2:

            # Refine spatial features
            refined = self.feature_refinement(features)

            # Global average and max pooling
            avg_features = F.adaptive_avg_pool2d(
                refined, 1
            ).flatten(1)

            max_features = F.adaptive_max_pool2d(
                refined, 1
            ).flatten(1)

            # Concatenate pooled features
            pooled_features = torch.cat(
                [avg_features, max_features],
                dim=1,
            )

            # Shared feature projection
            global_features = self.global_projection(
                pooled_features
            )

            # Independent category-specific count predictions
            category_counts = []

            for category in ("leaf", "bud", "stem"):

                count = self.count_heads_v2[category](
                    global_features
                ).squeeze(1)

                category_counts.append(count)

            # Shape: [batch_size, 3]
            # Column order: leaf, bud, stem
            outputs["counts"] = torch.stack(
                category_counts,
                dim=1,
            )

        # V3: Category-adaptive average/max pooling
        if self.version == 3:

            refined = self.feature_refinement_v3(features)

            avg_features = F.adaptive_avg_pool2d(
                refined, 1
            ).flatten(1)

            max_features = F.adaptive_max_pool2d(
                refined, 1
            ).flatten(1)

            # Separate pooling weights for leaf, bud, and stem
            alpha = torch.sigmoid(self.pooling_weights)

            category_counts = []

            for i, category in enumerate(("leaf", "bud", "stem")):

                pooled_features = (
                    (1 - alpha[i]) * avg_features
                    + alpha[i] * max_features
                )

                count = self.count_heads_v3[category](
                    pooled_features
                ).squeeze(1)

                category_counts.append(count)

            outputs["counts"] = torch.stack(
                category_counts,
                dim=1,
            )

        return outputs

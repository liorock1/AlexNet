"""
AlexNet — paper-accurate implementation from scratch in PyTorch.
Reference: Krizhevsky et al., "ImageNet Classification with Deep Convolutional
Neural Networks" (NeurIPS 2012).

Filter counts match the paper exactly: 96 / 256 / 384 / 384 / 256.
Includes Local Response Normalization (LRN) as described in the paper.
Weights are randomly initialized — use alexnet_pretrained.py for inference
with ImageNet weights.
"""

import torch
import torch.nn as nn


class LRN(nn.Module):
    """Local Response Normalization as described in the AlexNet paper."""

    def __init__(self, n=5, alpha=1e-4, beta=0.75, k=2.0):
        super().__init__()
        self.n = n
        self.alpha = alpha
        self.beta = beta
        self.k = k

    def forward(self, x):
        return torch.nn.functional.local_response_norm(
            x, size=self.n, alpha=self.alpha, beta=self.beta, k=self.k
        )


class AlexNet(nn.Module):
    """
    Paper-accurate AlexNet for ImageNet classification (1000 classes).

    Input:  3 x 224 x 224
    Output: logits over num_classes
    """

    def __init__(self, num_classes: int = 1000, dropout: float = 0.5):
        super().__init__()

        self.features = nn.Sequential(
            # Conv1: 96 filters, 11x11, stride 4
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            LRN(n=5, alpha=1e-4, beta=0.75, k=2.0),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Conv2: 256 filters, 5x5
            nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            LRN(n=5, alpha=1e-4, beta=0.75, k=2.0),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Conv3: 384 filters, 3x3
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),

            # Conv4: 384 filters, 3x3
            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),

            # Conv5: 256 filters, 3x3
            nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),

            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),

            nn.Linear(4096, num_classes),
        )

        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, 0)

        # Bias = 1 for conv2, conv4, conv5 (as in the paper)
        for i in [4, 10, 12]:
            nn.init.constant_(self.features[i].bias, 1)


if __name__ == "__main__":
    model = AlexNet(num_classes=1000)
    x = torch.randn(1, 3, 224, 224)
    out = model(x)
    print(f"Output shape: {out.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

"""
AlexNet — pretrained-compatible implementation.

This class mirrors torchvision's AlexNet architecture exactly so that
the official IMAGENET1K_V1 checkpoint can be loaded directly into our
own PyTorch class, with no dependency on torchvision's model definition
at inference time.

Differences from the original paper (see alexnet.py):
  - Conv1: 64 filters  (paper: 96)
  - Conv2: 192 filters (paper: 256)
  - Conv4: 256 filters (paper: 384)
  - No Local Response Normalization (torchvision omits it)
"""

import torch
import torch.nn as nn


class AlexNetPretrained(nn.Module):
    """
    AlexNet whose layer shapes match the torchvision IMAGENET1K_V1 checkpoint.

    Input:  3 x 224 x 224
    Output: logits over num_classes
    """

    def __init__(self, num_classes: int = 1000, dropout: float = 0.5):
        super().__init__()

        self.features = nn.Sequential(
            # Conv1: 64 filters, 11x11, stride 4
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Conv2: 192 filters, 5x5
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Conv3: 384 filters, 3x3
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # Conv4: 256 filters, 3x3
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # Conv5: 256 filters, 3x3
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def load_pretrained_alexnet(num_classes: int = 1000) -> AlexNetPretrained:
    """
    Build AlexNetPretrained and load torchvision's IMAGENET1K_V1 weights
    directly into our own class.
    """
    import torchvision.models as tv_models

    model = AlexNetPretrained(num_classes=num_classes)
    state_dict = tv_models.AlexNet_Weights.IMAGENET1K_V1.get_state_dict(progress=True)
    model.load_state_dict(state_dict)
    return model


if __name__ == "__main__":
    model = load_pretrained_alexnet().eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    print(f"Output shape: {out.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Pretrained weights loaded successfully into our own class.")

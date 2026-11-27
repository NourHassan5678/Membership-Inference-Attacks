"""Small CNN with GroupNorm (Opacus does not support BatchNorm).
Same architecture for every model in the project. [proposed] architecture."""
import torch.nn as nn


def _block(cin, cout, groups=8):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.GroupNorm(groups, cout),
        nn.ReLU(inplace=False),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            _block(3, 32), _block(32, 32), nn.MaxPool2d(2),     # 32 -> 16
            _block(32, 64), _block(64, 64), nn.MaxPool2d(2),    # 16 -> 8
            _block(64, 128), nn.MaxPool2d(2),                   # 8 -> 4
        )
        self.classifier = nn.Linear(128 * 4 * 4, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))

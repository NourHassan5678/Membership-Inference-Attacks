"""CNN with GroupNorm (Opacus does not support BatchNorm).
Same architecture for every model in the project. [proposed] architecture.

width=64, act="relu" reproduces the earlier "wider CNN" exactly
(channels 64/128/256, hidden FC 256)."""
import torch.nn as nn

ACTS = {"relu": nn.ReLU, "tanh": nn.Tanh}


def _block(cin, cout, act, groups=8):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.GroupNorm(groups, cout),
        ACTS[act](),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes=10, width=64, act="relu"):
        super().__init__()
        w1, w2, w3 = width, 2 * width, 4 * width
        self.features = nn.Sequential(
            _block(3, w1, act), _block(w1, w1, act), nn.MaxPool2d(2),     # 32 -> 16
            _block(w1, w2, act), _block(w2, w2, act), nn.MaxPool2d(2),    # 16 -> 8
            _block(w2, w3, act), _block(w3, w3, act), nn.MaxPool2d(2),    # 8 -> 4
        )
        self.classifier = nn.Sequential(
            nn.Linear(w3 * 4 * 4, w3),
            ACTS[act](),
            nn.Linear(w3, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))
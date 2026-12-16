import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    def __init__(self, num_classes=10, emb_dim=128, p_conv=0.25, p_fc=0.5):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.drop_conv = nn.Dropout(p_conv)
        self.fc1 = nn.Linear(128 * 4 * 4, emb_dim)
        self.drop_fc = nn.Dropout(p_fc)
        self.fc2 = nn.Linear(emb_dim, num_classes)
        self.emb_dim = emb_dim

    def forward(self, x, return_emb=False):
        z = self.features(x)
        z = self.drop_conv(z).flatten(1)
        h = F.relu(self.fc1(z))
        logits = self.fc2(self.drop_fc(h))
        if return_emb:
            return logits, h
        return logits


def set_mc_dropout(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

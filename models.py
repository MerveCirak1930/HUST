import os
import torch
import torch.nn as nn
import timm

def build_convnext_model(pretrained=True, ckpt_path=None):
    if pretrained and ckpt_path is None: ckpt_path = "./weights/convnext_22k_ft1k_pytorch.pth"
    pretrained = False
    model = timm.create_model(
        "convnext_tiny.fb_in22k_ft_in1k_384",
        pretrained=pretrained,
        num_classes=1,
    )
    if ckpt_path and os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu")
        if "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
    return model

class ConvNeXtLSTMModel(nn.Module):
    """
    Makale Model-4: Sabitlenmiş Model-2 kare özellik çıkarıcı + 2 katmanlı LSTM
    """
    def __init__(self, model2_ckpt_path, hidden_size=256, num_layers=2, dropout=0.2):
        super().__init__()
        self.backbone = build_convnext_model(pretrained=False, ckpt_path=model2_ckpt_path)
        feat_dim = self.backbone.num_features
        self.backbone.reset_classifier(0)
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        self.lstm = nn.LSTM(
            input_size=feat_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        b, t, c, h, w = x.shape
        with torch.no_grad():
            feats = self.backbone(x.view(b * t, c, h, w))
        feats = feats.view(b, t, -1)
        lstm_out, _ = self.lstm(feats)
        return self.regressor(lstm_out[:, -1, :])

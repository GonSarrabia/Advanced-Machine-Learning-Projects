import torch
import torch.nn as nn

class FlowMatching(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_hidden_layers,n_classes=None):
        super().__init__()
        self.input_dim = input_dim
        self.use_conditioning = n_classes is not None
        layers = []

        if self.use_conditioning:
            self.class_embedding = nn.Embedding(n_classes, input_dim)
            layers.append(nn.Linear(input_dim + 1 + input_dim, hidden_dim))
        else:
            layers.append(nn.Linear(input_dim + 1, hidden_dim))

        layers.append(nn.LeakyReLU())

        for _ in range(n_hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LeakyReLU())

        layers.append(nn.Linear(hidden_dim, input_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, y, t,class_label=None):
        if isinstance(t, float) or t.dim() == 0:
            t = torch.full((y.shape[0], 1), t)
        elif t.dim() == 1:
            t = t.unsqueeze(1)
        if self.use_conditioning:
            class_embed = self.class_embedding(class_label)
            input_cat = torch.cat([y, t, class_embed], dim=1)
        else:
            input_cat = torch.cat([y, t], dim=1)
        v_hat = self.net(input_cat)
        return v_hat

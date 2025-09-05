import torch.nn as nn
from .flow_layers import AffineCouplingLayer, PermutationLayer


class NormalizingFlow(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_coupling_layers, n_hidden_layers):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_coupling_layers):
            self.layers.append(
                AffineCouplingLayer(input_dim, hidden_dim, n_hidden_layers)
            )
            self.layers.append(PermutationLayer(input_dim))

    def forward(self, z):
        x = z
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def inverse(self, x):
        z = x
        for layer in reversed(self.layers):
            z = layer.inverse(z)
        return z

    def log_det_inv_jacobian(self, x):
        total_log_det = 0
        for layer in reversed(self.layers):
            if isinstance(layer, AffineCouplingLayer):
                det = layer.log_det_inv_jacobian(x)
                total_log_det += det
            x = layer.inverse(x)
        return total_log_det

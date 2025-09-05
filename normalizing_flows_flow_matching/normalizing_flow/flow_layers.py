import torch
import torch.nn as nn

class AffineCouplingLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_hidden_layers):
        super().__init__()

        self.input_dim = input_dim
        self.split_dim = input_dim // 2

        layers = []
        in_dim = self.split_dim
        for _ in range(n_hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LeakyReLU())
            in_dim = hidden_dim
        self.net = nn.Sequential(*layers)

        self.to_log_scale = nn.Linear(hidden_dim, self.split_dim)
        self.to_shift = nn.Linear(hidden_dim, self.split_dim)

    def forward(self, z):
        z_l, z_r = z.chunk(2, dim=1)
        h_input = z_l
        log_s, t = self._get_log_s_and_t(self.net(h_input))
        s = torch.exp(log_s)
        y_r = s * z_r + t
        return torch.cat([z_l, y_r], dim=1)

    def inverse(self, y):
        y_l, y_r = y.chunk(2, dim=1)
        h_input = y_l

        log_s, t = self._get_log_s_and_t(self.net(h_input))
        s = torch.exp(log_s)
        z_r = (y_r - t) / s
        return torch.cat([y_l, z_r], dim=1)

    def log_det_inv_jacobian(self, y):
        y_l = y[:, :self.split_dim]
        h_input = y_l

        log_s, _ = self._get_log_s_and_t(self.net(h_input))
        return -log_s.sum(dim=1)

    def _get_log_s_and_t(self, h):
        # log_s = torch.clamp(self.to_log_scale(h) * 0.1, min=-1.0, max=1.0)
        log_s = torch.clamp(self.to_log_scale(h) * 0.05, min=-0.8, max=0.8)

        # log_s = self.to_log_scale(h)
        t = self.to_shift(h)
        return log_s, t


class PermutationLayer(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.permutation = torch.randperm(input_dim)
        self.inverse_permutation = torch.argsort(self.permutation)

    def forward(self, x):
        return x[:, self.permutation]

    def inverse(self, y):
        return y[:, self.inverse_permutation]
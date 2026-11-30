import math
from collections import OrderedDict

import torch
import torch.nn as nn


class AdaptiveGatingRouter(nn.Module):
    """Lightweight router that biases the DSE path by layer statistics."""

    def __init__(self, in_channels, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or max(8, in_channels // 4)
        self.hidden = nn.Linear(in_channels, hidden_dim)
        self.output = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        if x.dim() == 4:
            stats = x.mean(dim=(2, 3), keepdim=False)
        elif x.dim() == 2:
            stats = x
        else:
            stats = x.mean(dim=tuple(range(2, x.dim())), keepdim=False)
        logits = self.output(torch.relu(self.hidden(stats)))
        return torch.softmax(logits, dim=-1)


class AdaptiveGatedDSEConv(nn.Module):
    """DSE convolution with a learnable gate that softly disables deep DSE paths."""

    def __init__(self, inp, oup, kernel_size=1, ratio=2, dw_size=3, stride=1, padding=0,
                 use_relu=True, bias=True, use_dse_activate=False, use_dse_bn=True,
                 shortcut=True, gate_hidden_dim=None):
        super().__init__()
        self.oup = oup
        self.use_relu = use_relu
        self.use_dse_activate = use_dse_activate
        self.use_dse_bn = use_dse_bn
        self.ratio = ratio
        self.shortcut = shortcut
        self.gate_router = AdaptiveGatingRouter(inp, hidden_dim=gate_hidden_dim)
        self.last_gate = None

        init_channels = math.ceil(oup / ratio) if ratio > 1 else oup
        if shortcut:
            new_channels = init_channels * (ratio - 1) if ratio > 1 else oup
        else:
            new_channels = oup

        self.dfe_conv = nn.Conv2d(inp, init_channels, kernel_size, stride, padding, bias=True)
        self.dse_bn = nn.BatchNorm2d(init_channels)
        self.dfe_bias = nn.Parameter(torch.zeros(oup)) if bias else None
        self.dse_conv = nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2, groups=init_channels, bias=False)
        self.dfe_bn = nn.BatchNorm2d(oup)
        self.relu = nn.ReLU(inplace=True)
        self.leakyrelu = nn.LeakyReLU(negative_slope=0.01)

    def forward(self, x):
        gate = self.gate_router(x)
        self.last_gate = gate
        g0 = gate[:, 0:1].view(-1, 1, 1, 1)
        g1 = gate[:, 1:2].view(-1, 1, 1, 1)

        x_dfe = self.dfe_conv(x)
        if self.use_dse_bn:
            x_dfe = self.dse_bn(x_dfe)
        if self.use_dse_activate:
            x_dfe = self.leakyrelu(x_dfe)

        x_dse = self.dse_conv(x_dfe)
        if self.shortcut and self.ratio > 1:
            x_out = torch.cat([g0 * x_dfe, g1 * x_dse], dim=1)
        else:
            x_out = g0 * x_dfe + g1 * x_dse

        if self.dfe_bias is not None:
            x_out = x_out[:, : self.oup, :, :] + self.dfe_bias.view(1, -1, 1, 1).expand_as(x_out[:, : self.oup, :, :])

        x_out = self.dfe_bn(x_out)
        if self.use_relu:
            x_out = self.relu(x_out)
        return x_out

    def sparsity_penalty(self, gamma=1e-4):
        if self.last_gate is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        penalty = gamma * self.last_gate[:, 1].mean()
        self.last_gate = None
        return penalty


class AdaptiveGatedDSELinear(nn.Module):
    """Linear variation of the gated DSE block for fully connected stages."""

    def __init__(self, inp, oup, ratio=2, dw_size=1, use_relu=True, use_dse_activate=False,
                 use_dse_bn=True, shortcut=True):
        super().__init__()
        self.ratio = ratio
        self.shortcut = shortcut
        self.use_relu = use_relu
        self.use_dse_activate = use_dse_activate
        self.use_dse_bn = use_dse_bn
        self.gate_router = nn.Linear(inp, 2)
        self.last_gate = None

        init_channels = math.ceil(oup / ratio) if ratio > 1 else oup
        if shortcut:
            new_channels = init_channels * (ratio - 1) if ratio > 1 else oup
        else:
            new_channels = oup

        self.dfe_conv = nn.Conv2d(inp, init_channels, 1, bias=True)
        self.dse_bn = nn.BatchNorm2d(init_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dse_conv = nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2, groups=init_channels, bias=False)
        self.dfe_bias = nn.Parameter(torch.zeros(oup))
        self.dfe_bn = nn.BatchNorm1d(oup)
        self.leakyrelu = nn.LeakyReLU(negative_slope=0.01)

    def forward(self, x):
        x_view = x.unsqueeze(-1).unsqueeze(-1)
        gate = torch.softmax(self.gate_router(x), dim=-1)
        self.last_gate = gate
        g0 = gate[:, 0:1]
        g1 = gate[:, 1:2]

        x_dfe = self.dfe_conv(x_view)
        if self.use_dse_bn:
            x_dfe = self.dse_bn(x_dfe)
        if self.use_dse_activate:
            x_dfe = self.leakyrelu(x_dfe)

        x_dse = self.dse_conv(x_dfe)
        if self.shortcut and self.ratio > 1:
            x_out = torch.cat([g0 * x_dfe.squeeze(-1).squeeze(-1), g1 * x_dse.squeeze(-1).squeeze(-1)], dim=1)
        else:
            x_out = g0 * x_dfe.squeeze(-1).squeeze(-1) + g1 * x_dse.squeeze(-1).squeeze(-1)

        x_out = self.dfe_bn(x_out + self.dfe_bias)
        if self.use_relu:
            x_out = self.relu(x_out)
        return x_out

    def sparsity_penalty(self, gamma=1e-4):
        if self.last_gate is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        penalty = gamma * self.last_gate[:, 1].mean()
        self.last_gate = None
        return penalty


class StochasticSimplexMGDA:
    """Approximate server-side convex-hull aggregation with projected simplex updates."""

    def __init__(self, micro_steps=5, learning_rate=0.1, sample_size=None, device=None):
        self.micro_steps = micro_steps
        self.learning_rate = learning_rate
        self.sample_size = sample_size
        self.device = device or torch.device('cpu')

    @staticmethod
    def _project_simplex(v):
        if v.dim() == 1:
            u = v.sort(descending=True).values
            cssv = torch.cumsum(u, dim=0) - 1.0
            ind = torch.arange(1, v.numel() + 1, device=v.device, dtype=v.dtype)
            cond = u - cssv / ind > 0
            if not torch.any(cond):
                return torch.full_like(v, 1.0 / v.numel())
            rho = ind[cond][-1]
            theta = cssv[int(rho.item()) - 1] / rho
            return torch.clamp(v - theta, min=0.0)

        return torch.stack([StochasticSimplexMGDA._project_simplex(row) for row in v], dim=0)

    def __call__(self, client_deltas):
        if len(client_deltas) == 1:
            return torch.tensor([1.0], device=self.device)

        D = torch.stack([d.detach().reshape(-1).to(self.device) for d in client_deltas], dim=0)
        n = D.shape[0]
        gram = torch.matmul(D, D.T)
        scale = gram.trace() / n
        if scale > 1e-12:
            gram = gram / scale

        alpha = torch.full((n,), 1.0 / n, device=self.device, dtype=D.dtype)
        sample_size = min(self.sample_size or n, n)

        for _ in range(self.micro_steps):
            idx = torch.randperm(n, device=self.device)[:sample_size]
            grad = torch.zeros_like(alpha)
            grad[idx] = 2.0 * torch.matmul(gram[idx], alpha)
            alpha = self._project_simplex(alpha - self.learning_rate * grad)
        return alpha


class AdaptiveFDSEEncoder(nn.Module):
    """Feature backbone embedding gated DSE blocks (outputs 1024-d representation)."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            OrderedDict([
                ('conv1', AdaptiveGatedDSEConv(3, 64, kernel_size=11, stride=4, padding=2)),
                ('maxpool1', nn.MaxPool2d(kernel_size=3, stride=2)),
                ('conv2', AdaptiveGatedDSEConv(64, 192, kernel_size=5, padding=2)),
                ('maxpool2', nn.MaxPool2d(kernel_size=3, stride=2)),
                ('conv3', AdaptiveGatedDSEConv(192, 384, kernel_size=3)),
                ('conv4', AdaptiveGatedDSEConv(384, 256, kernel_size=3)),
                ('conv5', AdaptiveGatedDSEConv(256, 256, kernel_size=3)),
                ('maxpool5', nn.MaxPool2d(kernel_size=3, stride=2)),
            ])
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc1 = AdaptiveGatedDSELinear(256 * 6 * 6, 1024)
        self.fc2 = AdaptiveGatedDSELinear(1024, 1024)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        return self.fc2(x)

    def sparsity_penalty(self, gamma=1e-4):
        reg = 0.0
        for module in self.modules():
            if isinstance(module, (AdaptiveGatedDSEConv, AdaptiveGatedDSELinear)):
                reg = reg + module.sparsity_penalty(gamma=gamma)
        return reg


class AdaptivePACSModel(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.encoder = AdaptiveFDSEEncoder()
        self.head = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.encoder.features(x)
        x = self.encoder.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.encoder.fc1(x)
        x = self.encoder.fc2(x)
        return self.head(x)


def compute_adaptive_loss(model, base_loss, gamma=1e-4):
    """Utility helper for adding the sparsity penalty to the optimization objective."""
    if hasattr(model, 'sparsity_penalty'):
        return base_loss + model.sparsity_penalty(gamma=gamma)
    return base_loss


__all__ = [
    'AdaptiveGatingRouter',
    'AdaptiveGatedDSEConv',
    'AdaptiveGatedDSELinear',
    'StochasticSimplexMGDA',
    'AdaptiveFDSEEncoder',
    'AdaptivePACSModel',
    'compute_adaptive_loss',
]

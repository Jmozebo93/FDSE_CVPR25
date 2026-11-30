import copy
import math
import os
from collections import defaultdict, OrderedDict

import numpy as np
import torch
import torch.nn as nn
import flgo.utils.fmodule as fuf

from algorithm.fdse import DSEConv, DSELinear
from algorithm.fdse import Server as BaseServer
from algorithm.fdse import Client as BaseClient


class PaperDSEConv(DSEConv):
    def forward(self, x):
        x_dfe = self.dfe_conv(x)
        if self.use_dse_bn:
            x_dfe = self.dse_bn(x_dfe)
        if self.use_dse_activate:
            x_dfe = self.relu(x_dfe)

        if self.shortcut:
            x_dse = self.dse_conv(x_dfe)
            x = torch.cat([x_dfe, x_dse], dim=1) if self.ratio > 1 else x_dfe + x_dse
        else:
            x = self.dse_conv(x_dfe)

        if self.dfe_bias is not None:
            x = x[:, :self.oup, :, :] + self.dfe_bias.view(1, -1, 1, 1)
        x = self.dfe_bn(x)
        return self.relu(x) if self.use_relu else x


class PaperDSELinear(DSELinear):
    def forward(self, x):
        x = x.unsqueeze(-1).unsqueeze(-1)
        x_dfe = self.dfe_conv(x)
        if self.use_dse_bn:
            x_dfe = self.dse_bn(x_dfe)
        if self.use_dse_activate:
            x_dfe = self.relu(x_dfe)

        if self.shortcut:
            x_dse = self.dse_conv(x_dfe)
            x = torch.cat([x_dfe, x_dse], dim=1) if self.ratio > 1 else x_dfe + x_dse
        else:
            x = self.dse_conv(x_dfe)

        x = x.squeeze(-1).squeeze(-1)
        x = self.dfe_bn(x + self.dfe_bias)
        return self.relu(x) if self.use_relu else x


class PaperAlexNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            OrderedDict([
                ('conv1', PaperDSEConv(3, 64, kernel_size=11, stride=4, padding=2, use_dse_activate=True)),
                ('maxpool1', nn.MaxPool2d(kernel_size=3, stride=2)),
                ('conv2', PaperDSEConv(64, 192, kernel_size=5, padding=2, use_dse_activate=True)),
                ('maxpool2', nn.MaxPool2d(kernel_size=3, stride=2)),
                ('conv3', PaperDSEConv(192, 384, kernel_size=3, use_dse_activate=True)),
                ('conv4', PaperDSEConv(384, 256, kernel_size=3, use_dse_activate=True)),
                ('conv5', PaperDSEConv(256, 256, kernel_size=3, use_dse_activate=True)),
                ('maxpool5', nn.MaxPool2d(kernel_size=3, stride=2)),
            ])
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc1 = PaperDSELinear(256 * 6 * 6, 1024, use_dse_activate=True)
        self.fc2 = PaperDSELinear(1024, 1024, use_dse_activate=True)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        return self.fc2(x)


class PaperDomainnetModel(fuf.FModule):
    def __init__(self):
        super().__init__()
        self.encoder = PaperAlexNetEncoder()
        self.head = nn.Linear(1024, 10)

    def forward(self, x):
        return self.head(self.encoder(x))


class PaperPACSModel(fuf.FModule):
    def __init__(self):
        super().__init__()
        self.encoder = PaperAlexNetEncoder()
        self.head = nn.Linear(1024, 7)

    def forward(self, x):
        return self.head(self.encoder(x))


class PaperOfficeModel(fuf.FModule):
    def __init__(self):
        super().__init__()
        self.encoder = PaperAlexNetEncoder()
        self.head = nn.Linear(1024, 10)

    def forward(self, x):
        return self.head(self.encoder(x))


model_map = {
    'PACS': PaperPACSModel,
    'office': PaperOfficeModel,
    'domainnet': PaperDomainnetModel,
}


def _is_running_stat(key):
    return key.endswith(('running_mean', 'running_var', 'num_batches_tracked'))


def _layer_group(key):
    parts = key.split('.')
    if 'head' in parts:
        return 'head'
    for component in ('dfe_conv', 'dfe_bn', 'dfe_bias', 'dse_conv', 'dse_bn'):
        if component in parts:
            return '.'.join(parts[:parts.index(component)])
    raise ValueError(f'Cannot map parameter to an FDSE layer: {key}')


class Server(BaseServer):
    def initialize(self, *args, **kwargs):
        self.init_algo_para({'lmbd': 0.01, 'tau': 0.5, 'beta': 0.001})
        self.model = self.model.__class__().to(self.device)
        state = self.model.state_dict()
        self.shared_weight_keys = [k for k in state if 'dfe' in k or 'head' in k]
        self.local_keys = [
            k for k in state
            if '.dse_bn.running_' in k or k.endswith('.dse_bn.num_batches_tracked')
        ]
        self.personalized_weight_keys = [
            k for k in state if k not in self.shared_weight_keys and k not in self.local_keys
        ]
        self.shared_stat_keys = [k for k in self.shared_weight_keys if _is_running_stat(k)]
        self.shared_groups = self._group_trainable_keys(self.shared_weight_keys)
        self.personalized_groups = self._group_trainable_keys(self.personalized_weight_keys)
        initial_personalized = {k: copy.deepcopy(state[k]) for k in self.personalized_weight_keys}
        self.client_states = [copy.deepcopy(initial_personalized) for _ in self.clients]

    @staticmethod
    def _group_trainable_keys(keys):
        groups = defaultdict(list)
        for key in keys:
            if not _is_running_stat(key):
                groups[_layer_group(key)].append(key)
        return {name: sorted(group_keys) for name, group_keys in groups.items()}

    def iterate(self):
        self.selected_clients = self.sample()
        models = self.communicate(self.selected_clients)['model']
        client_states = [model.state_dict() for model in models]
        current_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        new_shared_state = {}

        for key in self.shared_stat_keys:
            values = torch.stack([state[key].to(self.device) for state in client_states])
            if key.endswith('num_batches_tracked'):
                new_shared_state[key] = values.max(dim=0).values.to(dtype=current_state[key].dtype)
            else:
                new_shared_state[key] = values.mean(dim=0).to(dtype=current_state[key].dtype)

        for keys in self.shared_groups.values():
            deltas = [
                torch.cat([(state[key].to(self.device) - current_state[key].to(self.device)).reshape(-1) for key in keys])
                for state in client_states
            ]
            norms = torch.stack([delta.norm() for delta in deltas])
            if torch.all(norms <= 1e-12):
                for key in keys:
                    new_shared_state[key] = current_state[key]
                continue

            directions = [delta / (norm + 1e-12) for delta, norm in zip(deltas, norms)]
            if len(directions) == 1:
                coefficients = torch.ones(1, device=self.device, dtype=directions[0].dtype)
            else:
                result = self.optim_lambda(directions)
                coefficients = torch.as_tensor(np.asarray(result).reshape(-1), device=self.device, dtype=directions[0].dtype)
            merged_direction = sum(weight * direction for weight, direction in zip(coefficients, directions))
            mean_norm = norms.mean()

            offset = 0
            for key in keys:
                base = current_state[key].to(self.device)
                size = base.numel()
                update = mean_norm * merged_direction[offset:offset + size].view_as(base)
                new_shared_state[key] = (base + update).to(dtype=current_state[key].dtype)
                offset += size

        self.model.load_state_dict(new_shared_state, strict=False)

        for layer_name, keys in self.personalized_groups.items():
            vectors = torch.stack([
                torch.cat([state[key].to(self.device).reshape(-1).float() for key in keys])
                for state in client_states
            ])
            normalized = vectors / (vectors.norm(dim=1, keepdim=True) + 1e-12)
            attention = torch.softmax((normalized @ normalized.T) / self.tau, dim=1)
            for row, client_id in enumerate(self.selected_clients):
                for key in keys:
                    values = torch.stack([state[key].to(self.device).float() for state in client_states])
                    merged = (attention[row].view(-1, *([1] * (values.ndim - 1))) * values).sum(dim=0)
                    self.client_states[client_id][key] = merged.to(dtype=client_states[row][key].dtype)


class Client(BaseClient):
    def initialize(self, *args, **kwargs):
        self.model = copy.deepcopy(self.server.model).to(self.device)
        self.bnlayers = [name for name, module in self.model.named_modules() if name.endswith('.dfe_bn')]

    @fuf.with_multi_gpus
    def train(self, model, *args, **kwargs):
        model.train()
        modules = dict(model.named_modules())
        layers = [modules[name] for name in self.bnlayers]
        global_means = [layer.running_mean.detach().to(self.device).clone() for layer in layers]
        global_vars = [layer.running_var.detach().to(self.device).clone() for layer in layers]
        layer_weights = np.exp(self.beta * np.arange(1, len(layers) + 1, dtype=np.float64))
        layer_weights /= layer_weights.sum()
        feature_maps = [None] * len(layers)
        local_means = [None] * len(layers)
        local_vars = [None] * len(layers)

        def make_hook(index):
            def hook(module, inputs, output):
                features = inputs[0]
                if features.ndim == 4:
                    features = features.mean(dim=(-2, -1))
                feature_maps[index] = features
            return hook

        handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
        optimizer = self.calculator.get_optimizer(
            model, lr=self.learning_rate, weight_decay=self.weight_decay, momentum=self.momentum
        )
        try:
            for _ in range(self.num_steps):
                feature_maps[:] = [None] * len(layers)
                batch_data = self.get_batch_data()
                optimizer.zero_grad()
                loss = self.calculator.compute_loss(model, batch_data)['loss']
                consistency_loss = 0.0

                for i, (layer, features, global_mean, global_var, weight) in enumerate(
                    zip(layers, feature_maps, global_means, global_vars, layer_weights)
                ):
                    if features is None:
                        raise RuntimeError(f'Feature hook did not run for {self.bnlayers[i][0]}')
                    batch_mean = features.mean(dim=0)
                    batch_var = features.var(dim=0, unbiased=False)
                    momentum = layer.momentum if layer.momentum is not None else 0.1
                    local_means[i] = (
                        (1.0 - momentum) * local_means[i] + momentum * batch_mean
                        if local_means[i] is not None else batch_mean
                    )
                    local_vars[i] = (
                        (1.0 - momentum) * local_vars[i] + momentum * batch_var
                        if local_vars[i] is not None else batch_var
                    )
                    dim = local_means[i].numel()
                    mean_match = (local_means[i] - global_mean).pow(2).sum() / dim
                    var_match = (
                        (local_vars[i].abs().sum() - global_var.abs().sum()) / dim
                    ).pow(2)
                    consistency_loss = consistency_loss + float(weight) * (mean_match + var_match)

                loss = loss + self.lmbd * consistency_loss
                loss.backward()
                if self.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=self.clip_grad)
                optimizer.step()
                local_means = [value.detach() if value is not None else None for value in local_means]
                local_vars = [value.detach() if value is not None else None for value in local_vars]
        finally:
            for handle in handles:
                handle.remove()


def init_global_module(obj):
    dataset = os.path.split(obj.option['task'])[-1].split('_')[0]
    if 'Server' in obj.__class__.__name__ or 'Client' in obj.__class__.__name__:
        obj.model = model_map[dataset]().to(obj.device)
import os

import torch.nn as nn
import flgo.utils.fmodule as fuf

from algorithm.fdse_adaptive_v3 import (
    AdaptiveFDSEEncoderPreserveDFE,
    Client as BaseClient,
    Server as BaseServer,
)


class AdaptiveFDSEEncoderWeakerSparse(AdaptiveFDSEEncoderPreserveDFE):
    def sparsity_penalty(self, gamma=1e-4):
        return super().sparsity_penalty(gamma=0.1 * gamma)


class AdaptiveModel(fuf.FModule):
    num_classes = 10

    def __init__(self):
        super().__init__()
        self.encoder = AdaptiveFDSEEncoderWeakerSparse()
        self.head = nn.Linear(1024, self.num_classes)

    def forward(self, x):
        return self.head(self.encoder(x))

    def sparsity_penalty(self, gamma=1e-4):
        return self.encoder.sparsity_penalty(gamma=gamma)


class AdaptivePACSModel(AdaptiveModel):
    num_classes = 7


class AdaptiveOfficeModel(AdaptiveModel):
    num_classes = 10


class AdaptiveDomainnetModel(AdaptiveModel):
    num_classes = 10


model_map = {
    'PACS': AdaptivePACSModel,
    'office': AdaptiveOfficeModel,
    'domainnet': AdaptiveDomainnetModel,
}


class Server(BaseServer):
    pass


class Client(BaseClient):
    pass


def init_global_module(obj):
    dataset = os.path.split(obj.option['task'])[-1].split('_')[0]
    if 'Server' in obj.__class__.__name__ or 'Client' in obj.__class__.__name__:
        obj.model = model_map[dataset]().to(obj.device)

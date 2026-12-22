"""GUGEN, GUGEN+S và ST-GUGEN(alpha): model trong "ST-GUGEN/v2", biến thể chỉ khác nhau ở đồ thị đầu vào.

    GUGEN     freq đếm mọi check-in; G_d và hàng xóm N theo khoảng cách Euclid
    GUGEN+S   như trên nhưng freq chỉ đếm check-in có sentiment = 1
    ST-GUGEN  thêm: G_st và N theo STdis = (1 - alpha) dis* + alpha int*
"""
import sys

import torch
import torch.nn.functional as F

import protocol

sys.path.insert(0, str(protocol.PROJECT / 'ST-GUGEN' / 'v2'))
import config  # noqa: E402
import data as v2_data  # noqa: E402
from model import STGUGEN  # noqa: E402


class Stage(v2_data.StageData):
    def __init__(self, name, stage, device=None):
        super().__init__(name, stage, device or protocol.DEVICE)
        self.name, self.source = name, (self.root / 'nguon.txt').read_text()
        self.n_train, self.n_eval = len(self.train), len(self.eval)
        self.n_train_all = self.n_train + (self.n_eval if stage == 1 else 0)


class GUGEN(protocol.Trainer):
    variant = 'GUGEN'

    @staticmethod
    def hyper(data):
        return dict(config.HYPER, **config.TRAIN)

    def build(self):
        self.g = self.data.graphs(self.variant, self.options.get('alpha'))
        self.model = STGUGEN(self.data.sizes, vars(self.hp)).to(self.data.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.hp.lr, fused=self.data.device.type == 'cuda')
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, self.hp.lr_step, self.hp.lr_gamma)

    def batches(self):
        return self.data.batches(self.data.train, self.hp.batch_size, self.generator)

    def loss(self, batch):
        x, y = batch
        real = y > 0
        return F.cross_entropy(self.model(x, real, self.data.users(x[:, 0, 0], self.g), self.g), y[real])

    def eval_batches(self):
        shared = self.model.global_features(self.g)         # F_g, F_d chung cho mọi mẫu, tính một lần
        for x, y in self.data.batches(self.data.eval, self.hp.batch_size):
            last = F.one_hot((y > 0).sum(1) - 1, y.shape[1]).bool()
            yield self.model(x, last, self.data.users(x[:, 0, 0], self.g), self.g, shared), y[last]


class GUGEN_S(GUGEN):
    variant = 'GUGEN+S'


class ST_GUGEN(GUGEN):
    variant = 'ST-GUGEN'

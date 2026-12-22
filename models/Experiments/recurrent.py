"""RNN, LSTM, GRU: dùng nguyên lớp RecurrentPOIModel trong "Basics models/baseline_*.py".

Đầu vào: quỹ đạo hiện tại, mỗi check-in là (user, POI, category, giờ, thứ). Mỗi bước đoán POI kế tiếp.
Siêu tham số: "Basics models/baseline_config.json" (Kịch bản thực nghiệm mục 3).
"""
import json
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import protocol


class Recurrent(protocol.Trainer):
    cell = None

    @staticmethod
    def hyper(data):
        cfg = json.loads((protocol.PROJECT / 'Basics models' / 'baseline_config.json').read_text(encoding='utf-8'))
        keep = ('embed_size_user', 'embed_size_poi', 'embed_size_cat', 'embed_size_hour', 'embed_size_week', 'hid_dim', 'rnn_layers', 'dropout',
                'batch_size', 'lr', 'lr_step', 'lr_gamma', 'weight_decay', 'epochs')
        return dict({k: cfg[k] for k in keep}, patience=10)

    def build(self):
        d, hp = self.data, self.hp
        code = protocol.load_code('Basics models/baseline_{}.py'.format(self.cell.lower()))
        self.model = code.RecurrentPOIModel(d.n_user, d.n_poi, d.n_cat, hp).to(d.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, hp.lr_step, hp.lr_gamma)

    def inputs(self, seqs):
        """x (B, L, 5), POI kế tiếp ở từng bước (0 = đệm), số bước thật"""
        d = self.data
        rows, real = d.rows(d.first[seqs], d.last[seqs])
        x = torch.stack([d.user[rows], d.poi[rows], d.cat[rows], d.hour[rows], d.week[rows]], -1) * real[..., None]
        return x, d.poi[rows + 1] * real, real.sum(1)

    def batches(self):
        return self.data.split(self.data.train_seqs, self.hp.batch_size, self.generator)

    def loss(self, seqs):
        x, y, _ = self.inputs(seqs)
        return F.cross_entropy(self.model(x).transpose(1, 2), y, ignore_index=0)

    def eval_batches(self):
        for seqs in self.data.split(self.data.eval_seqs, self.hp.batch_size):
            x, y, n = self.inputs(seqs)
            at = torch.arange(len(n), device=n.device)
            yield self.model(x)[at, n - 1], y[at, n - 1]


class RNN(Recurrent):
    cell = 'RNN'


class LSTM(Recurrent):
    cell = 'LSTM'


class GRU(Recurrent):
    cell = 'GRU'

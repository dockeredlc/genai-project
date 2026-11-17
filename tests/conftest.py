from __future__ import annotations

import pytest
import torch

from tawsp.config import Config
from tawsp.data import synthetic_corpus

torch.set_num_threads(2)


def tiny_config() -> Config:
    cfg = Config()
    cfg.model.vocab_size = 97
    cfg.model.n_positions = 32
    cfg.model.d_model = 16
    cfg.model.n_head = 2
    cfg.model.d_mlp = 32
    cfg.model.n_layer = 2
    cfg.optim.lr = 3e-3
    cfg.train.total_steps = 40
    cfg.train.batch_size = 8
    cfg.train.micro_batch_size = 4
    cfg.train.eval_batch_size = 8
    cfg.train.eval_every = 10
    cfg.train.log_every = 10
    cfg.train.snapshot_steps = [10, 20, 30]
    cfg.train.device = "cpu"
    cfg.edit.rho = 0.05
    cfg.edit.rounds = [10, 20, 30]
    cfg.edit.horizon = 5
    cfg.edit.probe_batch_size = 4
    cfg.study.name = "tiny"
    cfg.study.shared_step = 20
    cfg.study.calib_step = 20
    cfg.study.rho_horizons = [0, 5, 10]
    return cfg


@pytest.fixture
def cfg() -> Config:
    return tiny_config()


@pytest.fixture(scope="session")
def corpus():
    return synthetic_corpus(vocab=97, context=32, n_train_blocks=256, seed=0)

#!/usr/bin/env python3
"""
quality_regressor.py - رگرسور سبک تخمین شباهت کسینوسی ArcFace از روی ۸ ویژگی هسته‌ای مستقل از دوربین
جایگزین امتیاز دستی خطی (proxy_q) برای انتخاب هوشمندانه بهترین فریم بافر و تغذیه به عامل RL.
"""

from dataclasses import replace
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn

from features import CORE_STATIC_DIM, CORE_STATIC_INDICES


class SimilarityRegressor(nn.Module):
    """شبکه بسیار سبک (۸->۳۲->۱۶->۱ با ۸۳۳ وزن) با نرمال‌ساز داخلی برای پیش‌بینی امتیاز تشخیص چهره."""

    def __init__(self, in_dim: int = CORE_STATIC_DIM):
        super().__init__()
        self.register_buffer("mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("inv_std", torch.ones(in_dim, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def set_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.tensor(mean, dtype=torch.float32))
        inv = np.where(std < 1e-4, 1.0, 1.0 / std)
        self.inv_std.copy_(torch.tensor(inv, dtype=torch.float32))

    def forward(self, core_feats: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((core_feats - self.mean) * self.inv_std, -5.0, 5.0)
        return self.net(x).squeeze(-1)


def train_similarity_regressor(
    train_episodes,
    epochs: int = 400,
    lr: float = 3e-3,
    seed: int = 42,
    rank_weight: float = 0.35,
    rank_margin: float = 0.04,
) -> SimilarityRegressor:
    """آموزش رگرسور با ترکیب SmoothL1 (کالیبراسیون روی Known) و Pairwise Ranking درون‌تراکی (روی کل ویدیوها)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    known_eps = [e for e in train_episodes if e.is_known == 1]
    if not known_eps:
        known_eps = list(train_episodes)

    X = np.concatenate([e.feats[:, CORE_STATIC_INDICES] for e in known_eps], axis=0).astype(np.float32)
    y = np.concatenate([e.gt_sim for e in known_eps], axis=0).astype(np.float32)

    all_X_list = [e.feats[:, CORE_STATIC_INDICES] for e in train_episodes]
    all_X = np.concatenate(all_X_list, axis=0).astype(np.float32)
    mean = all_X.mean(axis=0)
    std = np.where(all_X.std(axis=0) < 1e-4, 1.0, all_X.std(axis=0))

    # Build within-episode preference pairs across BOTH Known (gt_sim) and Unknown (clarity/self_sim) tracks
    rng = np.random.default_rng(seed)
    pair_hi_list = []
    pair_lo_list = []
    for e in train_episodes:
        T = e.length
        if T < 3:
            continue
        core_f = e.feats[:, CORE_STATIC_INDICES].astype(np.float32)
        if e.is_known == 1:
            tgt = e.gt_sim.astype(np.float32)
            min_diff = 0.05
        else:
            tgt = (
                0.55 * np.clip((e.self_sim - 0.35) / 0.55, 0.0, 1.0)
                + 0.45 * np.clip(e.heuristic_q / 100.0, 0.0, 1.0)
            ).astype(np.float32)
            min_diff = 0.08
        n_samp = min(18, T * 2)
        i_idx = rng.integers(0, T, size=n_samp)
        j_idx = rng.integers(0, T, size=n_samp)
        for ii, jj in zip(i_idx, j_idx):
            d = float(tgt[ii] - tgt[jj])
            if d >= min_diff:
                pair_hi_list.append(core_f[ii])
                pair_lo_list.append(core_f[jj])
            elif -d >= min_diff:
                pair_hi_list.append(core_f[jj])
                pair_lo_list.append(core_f[ii])

    reg = SimilarityRegressor(in_dim=CORE_STATIC_DIM)
    reg.set_scaler(mean, std)
    opt = torch.optim.AdamW(reg.parameters(), lr=lr, weight_decay=1e-3)

    xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    has_pairs = len(pair_hi_list) > 0
    if has_pairs:
        phi_t = torch.from_numpy(np.asarray(pair_hi_list, dtype=np.float32))
        plo_t = torch.from_numpy(np.asarray(pair_lo_list, dtype=np.float32))

    reg.train()
    for _ in range(epochs):
        pred = reg(xt)
        reg_loss = nn.functional.smooth_l1_loss(pred, yt)
        if has_pairs and rank_weight > 0.0:
            diff_pred = reg(phi_t) - reg(plo_t)
            rank_loss = nn.functional.softplus((rank_margin - diff_pred) * 10.0).mean() * 0.1
            loss = reg_loss + rank_weight * rank_loss
        else:
            loss = reg_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    reg.eval()
    return reg


@torch.no_grad()
def predict_episode_proxy(reg: SimilarityRegressor, feats_20: np.ndarray) -> np.ndarray:
    core = feats_20[:, CORE_STATIC_INDICES].astype(np.float32)
    pred = reg(torch.from_numpy(core)).numpy()
    return np.clip(pred, 0.0, 1.0).astype(np.float32)


def score_episodes_with_regressor(episodes, reg: SimilarityRegressor):
    """ساخت کپی از اپیزودها با جایگزینی proxy_q با خروجی مدل رگرسور یادگرفته‌شده."""
    return [
        replace(ep, proxy_q=predict_episode_proxy(reg, ep.feats))
        for ep in episodes
    ]

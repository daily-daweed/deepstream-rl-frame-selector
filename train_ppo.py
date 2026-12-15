#!/usr/bin/env python3
"""
train_ppo.py - آموزش عامل RL مبتنی بر Masked PPO با PyTorch خالص (بدون نیاز به gymnasium/sb3)
معماری کوچک و مقاوم در برابر Overfitting برای تعمیم‌پذیری روی دوربین‌های دیده‌نشده:
  Input(26) -> LayerNorm/Scaler -> Linear(64) -> Tanh -> Linear(64) -> Tanh -> Actor(3) + Critic(1)
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

ROOT_DIR = Path(__file__).resolve().parent.parent
RL_DIR = Path(__file__).resolve().parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from env_golden_shot import (
    GoldenShotEnv,
    NUM_ACTIONS,
    TOTAL_STATE_DIM,
    WAIT_ACTION,
    compute_reward,
    evaluate_policy_outcomes,
    load_episodes,
)


def ortho_init(layer: nn.Linear, gain: float = 1.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class GoldenShotActorCritic(nn.Module):
    """شبکه سبک Actor-Critic برای تصمیم‌گیری هم‌زمان روی کیفیت لحظه‌ای و روند حرکت چهره."""

    def __init__(self, state_dim: int = TOTAL_STATE_DIM, hidden_dim: int = 64, num_actions: int = NUM_ACTIONS):
        super().__init__()
        self.actor = nn.Sequential(
            ortho_init(nn.Linear(state_dim, hidden_dim), gain=np.sqrt(2.0)),
            nn.Tanh(),
            ortho_init(nn.Linear(hidden_dim, hidden_dim), gain=np.sqrt(2.0)),
            nn.Tanh(),
            ortho_init(nn.Linear(hidden_dim, num_actions), gain=0.01),
        )
        self.critic = nn.Sequential(
            ortho_init(nn.Linear(state_dim, hidden_dim), gain=np.sqrt(2.0)),
            nn.Tanh(),
            ortho_init(nn.Linear(hidden_dim, hidden_dim), gain=np.sqrt(2.0)),
            nn.Tanh(),
            ortho_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.actor(x), self.critic(x).squeeze(-1)

    @staticmethod
    def masked_categorical(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
        masked_logits = logits.masked_fill(~mask, -1e9)
        return Categorical(logits=masked_logits)


def compute_feature_stats(episodes) -> Tuple[np.ndarray, np.ndarray]:
    """محاسبه mean و std روی ۲۶ ویژگی فقط از داده‌های مجموعه آموزش (بدون هیچ نشتی از تست)."""
    env = GoldenShotEnv(episodes, seed=0, balance_classes=False)
    states = []
    for ep in episodes:
        s, m = env.reset(ep)
        states.append(s)
        done = False
        while not done:
            s, _r, done, m, _ = env.step(WAIT_ACTION)
            if not done:
                states.append(s)
    arr = np.stack(states, axis=0).astype(np.float32)
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    std = np.where(std < 1e-4, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def normalize_state(state: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((state - mean) / std, -6.0, 6.0).astype(np.float32)


@torch.no_grad()
def evaluate_model_greedy(
    model: GoldenShotActorCritic,
    episodes,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    name: str = "RL Policy",
) -> Tuple[Dict[str, float], Dict[int, int]]:
    model.eval()
    env = GoldenShotEnv(episodes, seed=0, balance_classes=False)
    decisions = []
    action_counts = {0: 0, 1: 0, 2: 0}

    for ep in episodes:
        s, mask = env.reset(ep)
        done = False
        info = {}
        while not done:
            sn = normalize_state(s, mean, std)
            xt = torch.from_numpy(sn).unsqueeze(0).to(device)
            mt = torch.from_numpy(mask).unsqueeze(0).to(device)
            logits, _ = model(xt)
            masked_logits = logits.masked_fill(~mt, -1e9)
            act = int(torch.argmax(masked_logits, dim=-1).item())
            s, _r, done, mask, info = env.step(act)
        action_counts[info["action_used"]] += 1
        decisions.append((info["chosen_idx"], info["steps_waited"], info["vanished"]))

    metrics = evaluate_policy_outcomes(episodes, decisions, name=name)
    k_rews = [
        compute_reward(ep, ch, wt, vanished=vn)
        for ep, (ch, wt, vn) in zip(episodes, decisions)
        if ep.is_known == 1
    ]
    u_rews = [
        compute_reward(ep, ch, wt, vanished=vn)
        for ep, (ch, wt, vn) in zip(episodes, decisions)
        if ep.is_known == 0
    ]
    mk = float(np.mean(k_rews)) if k_rews else metrics["mean_reward"]
    mu = float(np.mean(u_rews)) if u_rews else metrics["mean_reward"]
    metrics["balanced_reward"] = 0.60 * mk + 0.40 * mu
    return metrics, action_counts


def split_train_val_by_identity(train_eps, val_frac: float = 0.15, seed: int = 42):
    """جدا کردن بخش اعتبارسنجی داخلی بر اساس هویت (و تقسیم اپیزودی متوازن وقتی تعداد هویت‌های Known کم است)."""
    if len(train_eps) < 30 or val_frac <= 0.0:
        return train_eps, train_eps
    rng = np.random.default_rng(seed)
    known_toks = sorted({e.gt_token for e in train_eps if e.is_known})
    known_cnt = sum(e.is_known for e in train_eps)
    if known_cnt < 90 or len(known_toks) < 6:
        k_list = [e for e in train_eps if e.is_known == 1]
        u_list = [e for e in train_eps if e.is_known == 0]
        rng.shuffle(k_list)
        rng.shuffle(u_list)
        nk_v = max(4, int(round(max(val_frac, 0.20) * len(k_list))))
        nu_v = max(8, int(round(val_frac * len(u_list))))
        return k_list[nk_v:] + u_list[nu_v:], k_list[:nk_v] + u_list[:nu_v]
    rng.shuffle(known_toks)
    n_val_toks = max(1, int(round(len(known_toks) * val_frac))) if len(known_toks) >= 2 else 0
    val_toks = set(known_toks[:n_val_toks])

    unk_eps = [e for e in train_eps if not e.is_known]
    rng.shuffle(unk_eps)
    n_val_unk = max(1, int(round(len(unk_eps) * val_frac))) if len(unk_eps) >= 10 else 0
    val_unk_idxs = {e.index for e in unk_eps[:n_val_unk]}

    sub_train, sub_val = [], []
    for e in train_eps:
        if (e.is_known and e.gt_token in val_toks) or ((not e.is_known) and e.index in val_unk_idxs):
            sub_val.append(e)
        else:
            sub_train.append(e)

    if len(sub_train) < 15 or len(sub_val) < 8:
        return train_eps, train_eps
    return sub_train, sub_val


def train_masked_ppo(
    train_episodes,
    val_episodes=None,
    iterations: int = 140,
    steps_per_iter: int = 2560,
    minibatch_size: int = 256,
    epochs_per_iter: int = 4,
    hidden_dim: int = 64,
    lr: float = 2.5e-4,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.20,
    ent_start: float = 0.035,
    ent_end: float = 0.002,
    seed: int = 42,
    device_str: str = "auto",
    verbose: bool = True,
) -> Dict[str, object]:
    np.random.seed(seed)
    torch.manual_seed(seed)

    if device_str == "auto":
        # شبکه کوچک ۲۶->۶۴->۶۴->۳ در اجرای تک‌نمونه‌ای Rollout روی CPU سریع‌تر از سربار کرنل CUDA است
        device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    if val_episodes is None:
        sub_train, sub_val = split_train_val_by_identity(train_episodes, val_frac=0.15, seed=seed)
    else:
        sub_train, sub_val = train_episodes, val_episodes

    mean, std = compute_feature_stats(sub_train)
    env = GoldenShotEnv(sub_train, seed=seed, balance_classes=True)

    model = GoldenShotActorCritic(state_dim=TOTAL_STATE_DIM, hidden_dim=hidden_dim, num_actions=NUM_ACTIONS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_reward = -1e9
    best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: List[Dict[str, float]] = []

    s, mask = env.reset()
    t_start = time.time()

    for it in range(1, iterations + 1):
        frac = (it - 1) / max(1, iterations - 1)
        cur_lr = lr * (1.0 - 0.85 * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        cur_ent = ent_start + (ent_end - ent_start) * frac

        buf_states = np.zeros((steps_per_iter, TOTAL_STATE_DIM), dtype=np.float32)
        buf_masks = np.zeros((steps_per_iter, NUM_ACTIONS), dtype=np.bool_)
        buf_actions = np.zeros(steps_per_iter, dtype=np.int64)
        buf_logprobs = np.zeros(steps_per_iter, dtype=np.float32)
        buf_rewards = np.zeros(steps_per_iter, dtype=np.float32)
        buf_dones = np.zeros(steps_per_iter, dtype=np.float32)
        buf_values = np.zeros(steps_per_iter, dtype=np.float32)

        model.eval()
        with torch.no_grad():
            for step in range(steps_per_iter):
                sn = normalize_state(s, mean, std)
                buf_states[step] = sn
                buf_masks[step] = mask

                xt = torch.from_numpy(sn).unsqueeze(0).to(device)
                mt = torch.from_numpy(mask).unsqueeze(0).to(device)
                logits, val = model(xt)
                dist = model.masked_categorical(logits, mt)
                act = dist.sample()
                lp = dist.log_prob(act)

                act_i = int(act.item())
                buf_actions[step] = act_i
                buf_logprobs[step] = float(lp.item())
                buf_values[step] = float(val.item())

                s_next, rew, done, mask_next, _info = env.step(act_i)
                buf_rewards[step] = float(rew)
                buf_dones[step] = 1.0 if done else 0.0

                if done:
                    s, mask = env.reset()
                else:
                    s, mask = s_next, mask_next

            # Bootstrap value for last non-terminal transition
            sn_last = normalize_state(s, mean, std)
            _, next_val_t = model(torch.from_numpy(sn_last).unsqueeze(0).to(device))
            next_value = float(next_val_t.item())

        # Compute GAE advantages
        adv = np.zeros(steps_per_iter, dtype=np.float32)
        last_gae = 0.0
        for step in reversed(range(steps_per_iter)):
            if step == steps_per_iter - 1:
                next_non_terminal = 1.0 - buf_dones[step]
                nv = next_value
            else:
                next_non_terminal = 1.0 - buf_dones[step]
                nv = buf_values[step + 1]
            delta = buf_rewards[step] + gamma * nv * next_non_terminal - buf_values[step]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            adv[step] = last_gae
        returns = adv + buf_values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Mini-batch PPO updates
        model.train()
        t_states = torch.from_numpy(buf_states).to(device)
        t_masks = torch.from_numpy(buf_masks).to(device)
        t_actions = torch.from_numpy(buf_actions).to(device)
        t_old_lp = torch.from_numpy(buf_logprobs).to(device)
        t_adv = torch.from_numpy(adv).to(device)
        t_ret = torch.from_numpy(returns).to(device)

        idxs = np.arange(steps_per_iter)
        for _ep in range(epochs_per_iter):
            np.random.shuffle(idxs)
            for start in range(0, steps_per_iter, minibatch_size):
                mb = idxs[start:start + minibatch_size]
                logits, vals = model(t_states[mb])
                dist = model.masked_categorical(logits, t_masks[mb])
                new_lp = dist.log_prob(t_actions[mb])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_lp - t_old_lp[mb])
                surr1 = ratio * t_adv[mb]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * t_adv[mb]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((vals - t_ret[mb]) ** 2).mean()
                loss = policy_loss + 0.5 * value_loss - cur_ent * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if it == 1 or it % 10 == 0 or it == iterations:
            val_metrics, act_cnt = evaluate_model_greedy(model, sub_val, mean, std, device, name=f"Iter-{it}")
            history.append({
                "iter": float(it),
                "val_reward": val_metrics["balanced_reward"],
                "val_known_acc": val_metrics["known_acc_pct"],
                "val_known_sim": val_metrics["known_mean_sim"],
                "val_unk_far": val_metrics["unk_far_pct"],
                "val_wait_frames": val_metrics["mean_wait_frames"],
            })
            # انتخاب بهترین مدل بر اساس امتیاز متوازن Known و Unknown (بدون غلبه Unknown روی val)
            if it >= max(20, iterations // 5) and val_metrics["balanced_reward"] >= best_val_reward:
                best_val_reward = val_metrics["balanced_reward"]
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if verbose:
                print(
                    f"  [Iter {it:3d}/{iterations}] BalRew={val_metrics['balanced_reward']:6.3f} | "
                    f"KnownAcc={val_metrics['known_acc_pct']:5.1f}% | KnownSim={val_metrics['known_mean_sim']:.3f} | "
                    f"UnkFAR={val_metrics['unk_far_pct']:4.2f}% | Wait={val_metrics['mean_wait_frames']:4.1f}f | "
                    f"Acts(C/B/V)={act_cnt[1]}/{act_cnt[2]}/{act_cnt[0]}"
                )

    best_model = GoldenShotActorCritic(state_dim=TOTAL_STATE_DIM, hidden_dim=hidden_dim, num_actions=NUM_ACTIONS).to(device)
    best_model.load_state_dict(best_state_dict)
    best_model.eval()
    elapsed = time.time() - t_start

    return {
        "model": best_model,
        "state_dict": best_state_dict,
        "mean": mean,
        "std": std,
        "hidden_dim": hidden_dim,
        "history": history,
        "train_sec": elapsed,
        "device": str(device),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Masked PPO Golden-Shot Policy")
    parser.add_argument("--data", type=str, default="rl_golden_shot/data/episodes_8cam_final.npz")
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="rl_golden_shot/checkpoints/ppo_golden_shot_full.pt")
    args = parser.parse_args()

    data_path = Path(args.data) if Path(args.data).is_absolute() else (ROOT_DIR / args.data)
    episodes = load_episodes(data_path)
    print(f"🧠 Training Masked PPO on all {len(episodes)} episodes (seed={args.seed})...")
    res = train_masked_ppo(episodes, iterations=args.iterations, seed=args.seed, verbose=True)

    out_path = Path(args.out) if Path(args.out).is_absolute() else (ROOT_DIR / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": res["state_dict"],
        "mean": res["mean"],
        "std": res["std"],
        "state_dim": TOTAL_STATE_DIM,
        "hidden_dim": res["hidden_dim"],
        "num_actions": NUM_ACTIONS,
        "history": res["history"],
    }, out_path)
    print(f"✅ Saved checkpoint -> {out_path} in {res['train_sec']:.1f}s (device={res['device']})")


if __name__ == "__main__":
    main()

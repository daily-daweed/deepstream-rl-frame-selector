#!/usr/bin/env python3
"""
train_twoshot.py - آموزش و ارزیابی عامل RL شلیک مجدد تطبیقی (۲-شاته) با مقایسه مستقیم برابر مدل ۱-شاته فعلی
ذخیره‌سازی کاملاً مجزا در:
  - rl_golden_shot/checkpoints/ppo_twoshot_best.pt
  - rl_golden_shot/results/twoshot_vs_oneshot_report.json
  - rl_golden_shot/results/twoshot_vs_oneshot_chart.png
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
RL_DIR = Path(__file__).resolve().parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from env_golden_shot import (
    GalleryContext,
    evaluate_policy_outcomes,
    load_episodes,
    load_gallery_context,
    run_cpp_baseline_episode,
    run_oracle_episode,
)
from env_twoshot import (
    TWOSHOT_NUM_ACTIONS,
    TWOSHOT_STATE_DIM,
    GoldenShotTwoShotEnv,
    WAIT_ACTION,
    compute_twoshot_reward,
    evaluate_twoshot_decisions,
)
from quality_regressor import score_episodes_with_regressor, train_similarity_regressor
from train_ppo import (
    GoldenShotActorCritic,
    evaluate_model_greedy as eval_oneshot_greedy,
    normalize_state,
    split_train_val_by_identity,
    train_masked_ppo,
)


def compute_twoshot_stats(episodes) -> Tuple[np.ndarray, np.ndarray]:
    """محاسبه آمار نرمال‌سازی (۲۲ بعد) روی مجموعه آموزش با پوشش هر دو فاز ۱ و ۲."""
    env = GoldenShotTwoShotEnv(episodes, seed=0, balance_classes=False)
    states = []
    rng = np.random.default_rng(0)
    for ep in episodes:
        # مسیر ۱: انتظار کامل در فاز ۱
        s, m = env.reset(ep)
        states.append(s)
        done = False
        while not done:
            s, _r, done, m, _ = env.step(WAIT_ACTION)
            if not done:
                states.append(s)
        # مسیر ۲: شلیک اول در یک گام میانی سپس انتظار در فاز ۲ (برای پوشش ویژگی‌های فاز ۲ در scaler)
        if ep.length >= 3:
            s, m = env.reset(ep)
            states.append(s)
            fire_t = int(rng.integers(0, ep.length - 1))
            done = False
            step_k = 0
            while not done:
                a = 1 if (env.shots_taken == 0 and step_k >= fire_t) else WAIT_ACTION
                s, _r, done, m, _ = env.step(a)
                if not done:
                    states.append(s)
                step_k += 1

    arr = np.stack(states, axis=0).astype(np.float32)
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    std = np.where(std < 1e-4, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


@torch.no_grad()
def evaluate_twoshot_greedy(
    model: GoldenShotActorCritic,
    episodes,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    name: str = "2-Shot RL",
    gallery_ctx: Optional[GalleryContext] = None,
) -> Tuple[Dict[str, float], Dict[int, int]]:
    model.eval()
    env = GoldenShotTwoShotEnv(episodes, seed=0, balance_classes=False, gallery_ctx=gallery_ctx)
    infos: List[Dict[str, object]] = []
    action_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    for ep in episodes:
        s, mask = env.reset(ep)
        done = False
        ep_ret = 0.0
        info: Dict[str, object] = {}
        while not done:
            sn = normalize_state(s, mean, std)
            xt = torch.from_numpy(sn).unsqueeze(0).to(device)
            mt = torch.from_numpy(mask).unsqueeze(0).to(device)
            logits, _ = model(xt)
            masked_logits = logits.masked_fill(~mt, -1e9)
            act = int(torch.argmax(masked_logits, dim=-1).item())
            s, rew, done, mask, info = env.step(act)
            ep_ret += float(rew)
        info["ep_return"] = ep_ret
        action_counts[int(info["action_used"])] += 1
        infos.append(info)

    metrics = evaluate_twoshot_decisions(episodes, infos, name=name, gallery_ctx=gallery_ctx)
    k_rews = [float(inf["ep_return"]) for ep, inf in zip(episodes, infos) if ep.is_known == 1]
    u_rews = [float(inf["ep_return"]) for ep, inf in zip(episodes, infos) if ep.is_known == 0]
    mk = float(np.mean(k_rews)) if k_rews else metrics["mean_reward"]
    mu = float(np.mean(u_rews)) if u_rews else metrics["mean_reward"]
    metrics["balanced_reward"] = 0.60 * mk + 0.40 * mu
    return metrics, action_counts


def train_twoshot_ppo(
    train_episodes,
    val_episodes=None,
    iterations: int = 160,
    steps_per_iter: int = 2560,
    minibatch_size: int = 256,
    epochs_per_iter: int = 4,
    hidden_dim: int = 64,
    lr: float = 2.5e-4,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.20,
    ent_start: float = 0.040,
    ent_end: float = 0.002,
    seed: int = 42,
    verbose: bool = True,
    gallery_ctx: Optional[GalleryContext] = None,
) -> Dict[str, object]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")

    if val_episodes is None:
        known_in_tr = sum(e.is_known for e in train_episodes)
        if known_in_tr < 90:
            # وقتی تعداد اپیزودهای Known در Fold محدود است، تقسیم بر پایه اپیزود متوازن انجام می‌شود تا val حداقل چندین Known داشته باشد
            rng_sp = np.random.default_rng(seed)
            k_list = [e for e in train_episodes if e.is_known == 1]
            u_list = [e for e in train_episodes if e.is_known == 0]
            rng_sp.shuffle(k_list)
            rng_sp.shuffle(u_list)
            nk_v = max(4, int(round(0.20 * len(k_list))))
            nu_v = max(8, int(round(0.20 * len(u_list))))
            sub_val = k_list[:nk_v] + u_list[:nu_v]
            sub_train = k_list[nk_v:] + u_list[nu_v:]
        else:
            sub_train, sub_val = split_train_val_by_identity(train_episodes, val_frac=0.15, seed=seed)
    else:
        sub_train, sub_val = train_episodes, val_episodes

    mean, std = compute_twoshot_stats(sub_train)
    env = GoldenShotTwoShotEnv(sub_train, seed=seed, balance_classes=True, gallery_ctx=gallery_ctx)

    model = GoldenShotActorCritic(
        state_dim=TWOSHOT_STATE_DIM, hidden_dim=hidden_dim, num_actions=TWOSHOT_NUM_ACTIONS
    ).to(device)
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

        buf_states = np.zeros((steps_per_iter, TWOSHOT_STATE_DIM), dtype=np.float32)
        buf_masks = np.zeros((steps_per_iter, TWOSHOT_NUM_ACTIONS), dtype=np.bool_)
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

                s_next, rew, done, mask_next, _ = env.step(act_i)
                buf_rewards[step] = float(rew)
                buf_dones[step] = 1.0 if done else 0.0

                if done:
                    s, mask = env.reset()
                else:
                    s, mask = s_next, mask_next

            sn_last = normalize_state(s, mean, std)
            _, next_val_t = model(torch.from_numpy(sn_last).unsqueeze(0).to(device))
            next_value = float(next_val_t.item())

        adv = np.zeros(steps_per_iter, dtype=np.float32)
        last_gae = 0.0
        for step in reversed(range(steps_per_iter)):
            next_nt = 1.0 - buf_dones[step]
            nv = next_value if step == steps_per_iter - 1 else buf_values[step + 1]
            delta = buf_rewards[step] + gamma * nv * next_nt - buf_values[step]
            last_gae = delta + gamma * gae_lambda * next_nt * last_gae
            adv[step] = last_gae
        returns = adv + buf_values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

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
            val_metrics, act_cnt = evaluate_twoshot_greedy(
                model, sub_val, mean, std, device, name=f"Iter-{it}", gallery_ctx=gallery_ctx
            )
            history.append({
                "iter": float(it),
                "val_reward": val_metrics["balanced_reward"],
                "val_known_acc": val_metrics["known_acc_pct"],
                "val_known_sim": val_metrics["known_mean_sim"],
                "val_unk_far": val_metrics["unk_far_pct"],
                "val_shots": val_metrics["mean_shots_per_track"],
                "val_wait_frames": val_metrics["mean_wait_frames"],
            })
            if it >= max(20, iterations // 5) and val_metrics["balanced_reward"] >= best_val_reward:
                best_val_reward = val_metrics["balanced_reward"]
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if verbose:
                print(
                    f"  [Iter {it:3d}/{iterations}] BalRew={val_metrics['balanced_reward']:6.3f} | "
                    f"KnownAcc={val_metrics['known_acc_pct']:5.1f}% | UnkFAR={val_metrics['unk_far_pct']:4.2f}% | "
                    f"Shots={val_metrics['mean_shots_per_track']:.2f} ({val_metrics['second_shot_pct']:.0f}% 2nd) | "
                    f"Rescued={val_metrics['rescued_known_count']} | Acts(V/C/B/D)={act_cnt[0]}/{act_cnt[1]}/{act_cnt[2]}/{act_cnt[3]}"
                )

    best_model = GoldenShotActorCritic(
        state_dim=TWOSHOT_STATE_DIM, hidden_dim=hidden_dim, num_actions=TWOSHOT_NUM_ACTIONS
    ).to(device)
    best_model.load_state_dict(best_state_dict)
    best_model.eval()
    return {
        "model": best_model,
        "state_dict": best_state_dict,
        "mean": mean,
        "std": std,
        "hidden_dim": hidden_dim,
        "history": history,
        "train_sec": time.time() - t_start,
    }


def plot_comparison_chart(summary_rows: List[Dict[str, object]], out_path: Path) -> None:
    """نمودار واضح مقایسه ۱-شاته در برابر ۲-شاته تطبیقی و C++ قدیمی."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    fig.suptitle("1-Shot RL vs Adaptive 2-Shot RL Comparison (Accuracy, False Alarm & Efficiency)", fontsize=13.5, fontweight="bold")

    labels = [r["label"] for r in summary_rows]
    accs = [float(r["known_acc_pct"]) for r in summary_rows]
    fars = [float(r["unk_far_pct"]) for r in summary_rows]
    shots = [float(r.get("mean_shots_per_track", 1.0)) for r in summary_rows]
    colors = [r["color"] for r in summary_rows]

    x = np.arange(len(labels))
    for ax, vals, title, ylim, fmt in [
        (axes[0], accs, "Known ID Accuracy (%) - Higher is Better", (0, 108), "{:.1f}%"),
        (axes[1], fars, "Unknown False Alarm (%) - Lower is Better", (0, max(7.0, max(fars) + 1.5)), "{:.2f}%"),
        (axes[2], shots, "Mean ArcFace Shots per Track", (0.0, 2.2), "{:.2f}x"),
    ]:
        bars = ax.bar(x, vals, width=0.58, color=colors, edgecolor="#222222", linewidth=0.7)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.8)
        ax.set_ylim(*ylim)
        ax.grid(True, axis="y", alpha=0.25, linestyle="--")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + (ylim[1] - ylim[0]) * 0.02, fmt.format(v),
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_regressor_quality(episodes) -> Dict[str, float]:
    """ارزیابی همبستگی و دقت رتبه‌بندی درون‌تراکی رگرسور روی دوربین‌های تست."""
    known_r, pair_acc_k, pair_acc_u = [], [], []
    for ep in episodes:
        if ep.length < 3:
            continue
        pq = ep.proxy_q.astype(np.float32)
        if ep.is_known == 1:
            tgt = ep.gt_sim.astype(np.float32)
            if np.std(pq) > 1e-5 and np.std(tgt) > 1e-5:
                known_r.append(float(np.corrcoef(pq, tgt)[0, 1]))
            ok_p, tot_p = 0, 0
            for i in range(ep.length):
                for j in range(i + 1, ep.length):
                    if abs(float(tgt[i] - tgt[j])) >= 0.06:
                        tot_p += 1
                        if (pq[i] - pq[j]) * (tgt[i] - tgt[j]) > 0:
                            ok_p += 1
            if tot_p > 0:
                pair_acc_k.append(ok_p / tot_p)
        else:
            tgt = (0.55 * np.clip((ep.self_sim - 0.35) / 0.55, 0.0, 1.0) + 0.45 * np.clip(ep.heuristic_q / 100.0, 0.0, 1.0)).astype(np.float32)
            ok_p, tot_p = 0, 0
            for i in range(ep.length):
                for j in range(i + 1, ep.length):
                    if abs(float(tgt[i] - tgt[j])) >= 0.08:
                        tot_p += 1
                        if (pq[i] - pq[j]) * (tgt[i] - tgt[j]) > 0:
                            ok_p += 1
            if tot_p > 0:
                pair_acc_u.append(ok_p / tot_p)
    return {
        "known_mean_pearson_r": float(np.mean(known_r)) if known_r else 0.0,
        "known_pair_rank_acc_pct": 100.0 * float(np.mean(pair_acc_k)) if pair_acc_k else 0.0,
        "unknown_pair_rank_acc_pct": 100.0 * float(np.mean(pair_acc_u)) if pair_acc_u else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Adaptive 2-Shot Fusion RL & 1-Shot RL on target profile")
    parser.add_argument("--data", type=str, default="data/episodes_720p_s2.npz")
    parser.add_argument("--index-prefix", type=str, default="data/rl_face")
    parser.add_argument("--tag", type=str, default="720p_s2")
    parser.add_argument("--iterations", type=int, default=160)
    args = parser.parse_args()

    def _resolve(p_str: str, check_prefix: bool = False) -> Path:
        p = Path(p_str)
        if p.is_absolute():
            return p
        for base in (Path.cwd(), RL_DIR, ROOT_DIR):
            cand = base / p
            if check_prefix:
                if Path(str(cand) + "_index.bin").is_file() or cand.exists():
                    return cand
            elif cand.exists():
                return cand
        return RL_DIR / p

    data_path = _resolve(args.data)
    idx_prefix = _resolve(args.index_prefix, check_prefix=True)
    episodes = load_episodes(data_path, load_embs=True)
    gallery_ctx = load_gallery_context(idx_prefix)
    print(
        f"Loaded {len(episodes)} episodes from {data_path.name} "
        f"(stride={episodes[0].stride if episodes else 2}, embs={'OK' if episodes and episodes[0].embs is not None else 'NO'}, "
        f"gallery_vecs={len(gallery_ctx.meta) if gallery_ctx else 0})"
    )

    # Fold A: Train on representative cameras (cam04, cam05, head-pose, voxel51 cams 0/1/2, intel_retail clip1..7)
    # Test on COMPLETELY UNSEEN cameras (01, 02, 03, 06, new2, new3, voxel51 cams 4/5/6/7, intel_retail clip8..15, humyn, walking)
    def _is_fold_a_train(vname: str) -> bool:
        if vname in {
            "cctv_test_04.mkv", "cctv_test_05.mkv",
            "head-pose-face-detection-female-and-male.mp4",
            "head-pose-face-detection-female.mp4",
            "head-pose-face-detection-male.mp4",
            "classroom.mp4",
        }:
            return True
        if vname.startswith(("0_", "1_", "2_")):
            return True
        if vname in {"clip1.mp4", "clip2.mp4", "clip3.mp4", "clip4.mp4", "clip5.mp4", "clip6.mp4", "clip7.mp4"}:
            return True
        return False

    fold_a_train_raw = [e for e in episodes if _is_fold_a_train(e.video_name)]
    fold_a_test_raw = [e for e in episodes if not _is_fold_a_train(e.video_name)]

    cam04_eps = [e for e in episodes if e.video_name == "cctv_test_04.mkv"]
    other_eps = [e for e in episodes if e.video_name != "cctv_test_04.mkv"]

    def _run_baselines(eps_list):
        imm = [(0, 0, False) for _ in eps_list]
        cpp = [run_cpp_baseline_episode(e) for e in eps_list]
        orc = [run_oracle_episode(e) for e in eps_list]
        return (
            evaluate_policy_outcomes(eps_list, imm, "Immediate (Frame 0)"),
            evaluate_policy_outcomes(eps_list, cpp, "C++ Production Baseline"),
            evaluate_policy_outcomes(eps_list, orc, "Theoretical Oracle Ceiling"),
        )

    # Fold A: Train on cam04/03/05 + headpose -> Test on ALL unseen cams (01, 02, 06, new2, new3, voxel51, intel_retail, humyn)
    print(f"\n[Fold A] Train={len(fold_a_train_raw)} eps ({sum(e.is_known for e in fold_a_train_raw)} K) -> Unseen Holdout={len(fold_a_test_raw)} eps ({sum(e.is_known for e in fold_a_test_raw)} K across {len({e.video_name for e in fold_a_test_raw})} unseen videos)")
    reg_a = train_similarity_regressor(fold_a_train_raw, epochs=400, seed=42)
    fold_a_train = score_episodes_with_regressor(fold_a_train_raw, reg_a)
    fold_a_test = score_episodes_with_regressor(fold_a_test_raw, reg_a)
    reg_a_eval = evaluate_regressor_quality(fold_a_test)
    print(f"  Regressor Holdout (Fold A): pearson_r={reg_a_eval['known_mean_pearson_r']:.3f} | pair_acc_K={reg_a_eval['known_pair_rank_acc_pct']:.1f}% | pair_acc_U={reg_a_eval['unknown_pair_rank_acc_pct']:.1f}%")

    res_a_1s = train_masked_ppo(fold_a_train, iterations=args.iterations, seed=42, gamma=1.0, verbose=False)
    m_a_1s, act_a_1s = eval_oneshot_greedy(res_a_1s["model"], fold_a_test, res_a_1s["mean"], res_a_1s["std"], torch.device("cpu"), "1-Shot RL (Unseen Multi-Cam)")
    res_a_2s = train_twoshot_ppo(fold_a_train, iterations=args.iterations, seed=42, gamma=1.0, verbose=True, gallery_ctx=gallery_ctx)
    m_a_2s, act_a_2s = evaluate_twoshot_greedy(res_a_2s["model"], fold_a_test, res_a_2s["mean"], res_a_2s["std"], torch.device("cpu"), "2-Shot Fusion RL (Unseen Multi-Cam)", gallery_ctx=gallery_ctx)
    imm_a, cpp_a, orc_a = _run_baselines(fold_a_test)

    # Fold B: Train on everything except cam04 -> Test strictly on Unseen Cam04
    print(f"\n[Fold B] Train={len(other_eps)} eps ({sum(e.is_known for e in other_eps)} K) -> Unseen Cam04={len(cam04_eps)} eps ({sum(e.is_known for e in cam04_eps)} K)")
    reg_b = train_similarity_regressor(other_eps, epochs=400, seed=42)
    fold_b_train = score_episodes_with_regressor(other_eps, reg_b)
    fold_b_test = score_episodes_with_regressor(cam04_eps, reg_b)
    reg_b_eval = evaluate_regressor_quality(fold_b_test)
    print(f"  Regressor Holdout (Fold B): pearson_r={reg_b_eval['known_mean_pearson_r']:.3f} | pair_acc_K={reg_b_eval['known_pair_rank_acc_pct']:.1f}% | pair_acc_U={reg_b_eval['unknown_pair_rank_acc_pct']:.1f}%")

    res_b_1s = train_masked_ppo(fold_b_train, iterations=args.iterations, seed=42, gamma=1.0, verbose=False)
    m_b_1s, act_b_1s = eval_oneshot_greedy(res_b_1s["model"], fold_b_test, res_b_1s["mean"], res_b_1s["std"], torch.device("cpu"), "1-Shot RL (Unseen Cam04)")
    res_b_2s = train_twoshot_ppo(fold_b_train, iterations=args.iterations, seed=42, gamma=1.0, verbose=True, gallery_ctx=gallery_ctx)
    m_b_2s, act_b_2s = evaluate_twoshot_greedy(res_b_2s["model"], fold_b_test, res_b_2s["mean"], res_b_2s["std"], torch.device("cpu"), "2-Shot Fusion RL (Unseen Cam04)", gallery_ctx=gallery_ctx)
    imm_b, cpp_b, orc_b = _run_baselines(fold_b_test)

    # Full Multi-seed (42, 101, 2026) -> Save 1-Shot & 2-Shot Fusion checkpoints
    print(f"\n[Full {args.tag}] Training 1-Shot & 2-Shot Fusion RL (3 seeds: 42, 101, 2026)...")
    reg_full = train_similarity_regressor(episodes, epochs=400, seed=42)
    eps_full = score_episodes_with_regressor(episodes, reg_full)
    imm_f, cpp_f, orc_f = _run_baselines(eps_full)

    best_1s_res, best_1s_m, best_1s_act = None, None, None
    seeds_1s_m = []
    best_2s_res, best_2s_m, best_2s_act = None, None, None
    seeds_2s_m = []
    for sd in (42, 101, 2026):
        r1 = train_masked_ppo(eps_full, iterations=args.iterations, seed=sd, gamma=1.0, verbose=False)
        m1, a1 = eval_oneshot_greedy(r1["model"], eps_full, r1["mean"], r1["std"], torch.device("cpu"), f"1-Shot RL (seed={sd})")
        seeds_1s_m.append(m1)
        if best_1s_m is None or m1["balanced_reward"] > best_1s_m["balanced_reward"]:
            best_1s_m, best_1s_res, best_1s_act = m1, r1, a1

        r2 = train_twoshot_ppo(eps_full, iterations=args.iterations, seed=sd, gamma=1.0, verbose=(sd == 42), gallery_ctx=gallery_ctx)
        m2, a2 = evaluate_twoshot_greedy(r2["model"], eps_full, r2["mean"], r2["std"], torch.device("cpu"), f"2-Shot Fusion RL (seed={sd})", gallery_ctx=gallery_ctx)
        seeds_2s_m.append(m2)
        print(
            f"  Seed {sd:4d} | 1-Shot: KAcc={m1['known_acc_pct']:.2f}% FAR={m1['unk_far_pct']:.2f}% Van={m1['vanish_pct']:.2f}% Wait={m1['mean_wait_frames']:.2f}f | "
            f"2-Shot: KAcc={m2['known_acc_pct']:.2f}% Sim={m2['known_mean_sim']:.3f} FAR={m2['unk_far_pct']:.2f}% Shots={m2['mean_shots_per_track']:.2f} Resc={m2['rescued_known_count']} Van={m2['vanish_pct']:.2f}%"
        )
        if best_2s_m is None or m2["balanced_reward"] > best_2s_m["balanced_reward"]:
            best_2s_m, best_2s_res, best_2s_act = m2, r2, a2

    ckpt_dir = RL_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_1s_out = ckpt_dir / f"ppo_1shot_{args.tag}_best.pt"
    torch.save({
        "state_dict": best_1s_res["state_dict"],
        "reg_state_dict": {k: v.detach().cpu().clone() for k, v in reg_full.state_dict().items()},
        "mean": best_1s_res["mean"],
        "std": best_1s_res["std"],
        "state_dim": 18,
        "hidden_dim": best_1s_res["hidden_dim"],
        "num_actions": 3,
        "history": best_1s_res["history"],
    }, ckpt_1s_out)

    ckpt_2s_out = ckpt_dir / f"ppo_twoshot_{args.tag}_best.pt"
    torch.save({
        "state_dict": best_2s_res["state_dict"],
        "reg_state_dict": {k: v.detach().cpu().clone() for k, v in reg_full.state_dict().items()},
        "mean": best_2s_res["mean"],
        "std": best_2s_res["std"],
        "state_dim": TWOSHOT_STATE_DIM,
        "hidden_dim": best_2s_res["hidden_dim"],
        "num_actions": TWOSHOT_NUM_ACTIONS,
        "history": best_2s_res["history"],
    }, ckpt_2s_out)

    def _rel_str(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(RL_DIR.resolve()))
        except ValueError:
            return str(p)

    report = {
        "tag": args.tag,
        "dataset": _rel_str(data_path),
        "episodes_total": len(episodes),
        "known_total": sum(e.is_known for e in episodes),
        "unknown_total": sum(1 - e.is_known for e in episodes),
        "regressor_holdout": {"fold_a": reg_a_eval, "fold_b": reg_b_eval},
        "fold_a_unseen": {
            "immediate": imm_a,
            "cpp_baseline": cpp_a,
            "oneshot_rl": m_a_1s,
            "twoshot_rl": m_a_2s,
            "oracle": orc_a,
            "oneshot_actions": act_a_1s,
            "twoshot_actions": act_a_2s,
        },
        "fold_b_unseen_cam04": {
            "immediate": imm_b,
            "cpp_baseline": cpp_b,
            "oneshot_rl": m_b_1s,
            "twoshot_rl": m_b_2s,
            "oracle": orc_b,
            "oneshot_actions": act_b_1s,
            "twoshot_actions": act_b_2s,
        },
        "full_suite": {
            "immediate": imm_f,
            "cpp_baseline": cpp_f,
            "oneshot_rl_best": best_1s_m,
            "twoshot_rl_best": best_2s_m,
            "oracle": orc_f,
            "oneshot_actions": best_1s_act,
            "twoshot_actions": best_2s_act,
            "oneshot_3seed_mean": {
                "known_acc_pct": float(np.mean([m["known_acc_pct"] for m in seeds_1s_m])),
                "unk_far_pct": float(np.mean([m["unk_far_pct"] for m in seeds_1s_m])),
                "vanish_pct": float(np.mean([m["vanish_pct"] for m in seeds_1s_m])),
                "mean_reward": float(np.mean([m["mean_reward"] for m in seeds_1s_m])),
            },
            "twoshot_3seed_mean": {
                "known_acc_pct": float(np.mean([m["known_acc_pct"] for m in seeds_2s_m])),
                "unk_far_pct": float(np.mean([m["unk_far_pct"] for m in seeds_2s_m])),
                "vanish_pct": float(np.mean([m["vanish_pct"] for m in seeds_2s_m])),
                "mean_shots_per_track": float(np.mean([m["mean_shots_per_track"] for m in seeds_2s_m])),
                "mean_reward": float(np.mean([m["mean_reward"] for m in seeds_2s_m])),
            },
        },
        "checkpoints": {"oneshot": _rel_str(ckpt_1s_out), "twoshot": _rel_str(ckpt_2s_out)},
    }
    rep_path = RL_DIR / "results" / f"phase1b_{args.tag}_report.json"
    with open(rep_path, "w", encoding="utf-8") as jf:
        json.dump(report, jf, indent=2)

    chart_rows = [
        {"label": "C++ (Unseen Fold A)", "known_acc_pct": cpp_a["known_acc_pct"], "unk_far_pct": cpp_a["unk_far_pct"], "mean_shots_per_track": 1.0, "color": "#8c8c8c"},
        {"label": "1-Shot RL (Fold A)", "known_acc_pct": m_a_1s["known_acc_pct"], "unk_far_pct": m_a_1s["unk_far_pct"], "mean_shots_per_track": 1.0, "color": "#4c72b0"},
        {"label": "2-Shot Fusion (Fold A)", "known_acc_pct": m_a_2s["known_acc_pct"], "unk_far_pct": m_a_2s["unk_far_pct"], "mean_shots_per_track": m_a_2s["mean_shots_per_track"], "color": "#1f77b4"},
        {"label": "C++ (Unseen Cam04)", "known_acc_pct": cpp_b["known_acc_pct"], "unk_far_pct": cpp_b["unk_far_pct"], "mean_shots_per_track": 1.0, "color": "#a0a0a0"},
        {"label": "1-Shot RL (Cam04)", "known_acc_pct": m_b_1s["known_acc_pct"], "unk_far_pct": m_b_1s["unk_far_pct"], "mean_shots_per_track": 1.0, "color": "#55a868"},
        {"label": "2-Shot Fusion (Cam04)", "known_acc_pct": m_b_2s["known_acc_pct"], "unk_far_pct": m_b_2s["unk_far_pct"], "mean_shots_per_track": m_b_2s["mean_shots_per_track"], "color": "#2ca02c"},
        {"label": "C++ (All Full)", "known_acc_pct": cpp_f["known_acc_pct"], "unk_far_pct": cpp_f["unk_far_pct"], "mean_shots_per_track": 1.0, "color": "#6e6e6e"},
        {"label": "2-Shot Fusion (All)", "known_acc_pct": best_2s_m["known_acc_pct"], "unk_far_pct": best_2s_m["unk_far_pct"], "mean_shots_per_track": best_2s_m["mean_shots_per_track"], "color": "#d62728"},
    ]
    chart_path = RL_DIR / "results" / f"phase1b_{args.tag}_chart.png"
    plot_comparison_chart(chart_rows, chart_path)

    print(f"\n================ Phase 1B Summary ({args.tag}) ================")
    print(f"Fold A (Unseen Multi): C++={cpp_a['known_acc_pct']:.2f}% (Van={cpp_a['vanish_pct']:.1f}%) | 1-Shot={m_a_1s['known_acc_pct']:.2f}% (FAR={m_a_1s['unk_far_pct']:.2f}%, Van={m_a_1s['vanish_pct']:.1f}%) | 2-Shot={m_a_2s['known_acc_pct']:.2f}% (FAR={m_a_2s['unk_far_pct']:.2f}%, Shots={m_a_2s['mean_shots_per_track']:.2f}, Van={m_a_2s['vanish_pct']:.1f}%)")
    print(f"Fold B (Unseen Cam04): C++={cpp_b['known_acc_pct']:.2f}% (Van={cpp_b['vanish_pct']:.1f}%) | 1-Shot={m_b_1s['known_acc_pct']:.2f}% (FAR={m_b_1s['unk_far_pct']:.2f}%, Van={m_b_1s['vanish_pct']:.1f}%) | 2-Shot={m_b_2s['known_acc_pct']:.2f}% (FAR={m_b_2s['unk_far_pct']:.2f}%, Shots={m_b_2s['mean_shots_per_track']:.2f}, Van={m_b_2s['vanish_pct']:.1f}%)")
    print(f"Full Best            : C++={cpp_f['known_acc_pct']:.2f}% (Van={cpp_f['vanish_pct']:.1f}%) | 1-Shot={best_1s_m['known_acc_pct']:.2f}% (FAR={best_1s_m['unk_far_pct']:.2f}%, Van={best_1s_m['vanish_pct']:.1f}%) | 2-Shot={best_2s_m['known_acc_pct']:.2f}% (FAR={best_2s_m['unk_far_pct']:.2f}%, Shots={best_2s_m['mean_shots_per_track']:.2f}, Rescued={best_2s_m['rescued_known_count']}, Van={best_2s_m['vanish_pct']:.1f}%) | Oracle={orc_f['known_acc_pct']:.2f}%")
    print(f"Saved -> {ckpt_1s_out}, {ckpt_2s_out}, {rep_path}, {chart_path}")


if __name__ == "__main__":
    main()

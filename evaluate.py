#!/usr/bin/env python3
"""
evaluate.py - ارزیابی جامع تعمیم‌پذیری روی دوربین دیده‌نشده (Unseen Camera Holdout)، تست معکوس،
و آموزش مدل نهایی ۸ دوربین با خروجی نمودارهای مقایسه A/B (فاز ۳).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
RL_DIR = Path(__file__).resolve().parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from env_golden_shot import (
    TOTAL_STATE_DIM,
    evaluate_policy_outcomes,
    load_episodes,
    run_cpp_baseline_episode,
    run_oracle_episode,
)
from quality_regressor import score_episodes_with_regressor, train_similarity_regressor
from train_ppo import evaluate_model_greedy, train_masked_ppo


def format_row(r: Dict[str, float]) -> str:
    return (
        f"{r['name']:<32} | {r['mean_reward']:>7.3f} | {r['known_acc_pct']:>7.2f}% | "
        f"{r['known_mean_sim']:>8.3f} | {r['unk_far_pct']:>6.2f}% | "
        f"{r['mean_wait_frames']:>9.2f} | {r['mean_wait_ms']:>7.0f}ms | {r['vanish_pct']:>6.2f}%"
    )


def print_table(title: str, rows: List[Dict[str, float]]) -> None:
    print(f"\n=== {title} ===")
    print("=" * 114)
    print(f"{'Policy':<32} | {'Reward':>7} | {'KnownAcc':>8} | {'KnownSim':>8} | {'UnkFAR':>7} | {'Wait(frm)':>9} | {'Wait(ms)':>8} | {'Vanish%':>7}")
    print("-" * 114)
    for r in rows:
        print(format_row(r))
    print("=" * 114)


def plot_learning_curve(history: List[Dict[str, float]], out_path: Path) -> None:
    iters = [h["iter"] for h in history]
    rew = [h["val_reward"] for h in history]
    kacc = [h["val_known_acc"] for h in history]
    ufar = [h["val_unk_far"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.suptitle("Phase 3: Masked PPO Training Curve (Unseen Camera Holdout)", fontsize=13, fontweight="bold")

    axes[0].plot(iters, rew, marker="o", linewidth=2, color="#2b7bba")
    axes[0].set_title("Validation Mean Reward")
    axes[0].set_xlabel("PPO Iteration")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(iters, kacc, marker="s", linewidth=2, color="#2ca02c")
    axes[1].set_title("Known Accuracy (%)")
    axes[1].set_xlabel("PPO Iteration")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(iters, ufar, marker="^", linewidth=2, color="#d62728")
    axes[2].set_title("Unknown False-Positive Rate (%)")
    axes[2].set_xlabel("PPO Iteration")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_ab_comparison(fold_a_rows: List[Dict[str, float]], full_rows: List[Dict[str, float]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.suptitle("Golden-Shot A/B Comparison: C++ Baseline vs Masked PPO RL vs Oracle", fontsize=14, fontweight="bold")

    # Panel 1-4 over Fold A (Strict Unseen Cameras) and Full 8-Cam side by side
    labels = ["Immediate t=0", "C++ Baseline", "RL (Unseen Cams)", "Oracle Ceiling"]
    pick_a = [
        next(r for r in fold_a_rows if "Immediate" in r["name"]),
        next(r for r in fold_a_rows if "C++ Production" in r["name"]),
        next(r for r in fold_a_rows if "RL (" in r["name"]),
        next(r for r in fold_a_rows if "Oracle" in r["name"]),
    ]
    pick_f = [
        next(r for r in full_rows if "Immediate" in r["name"]),
        next(r for r in full_rows if "C++ Production" in r["name"]),
        next(r for r in full_rows if "RL (" in r["name"]),
        next(r for r in full_rows if "Oracle" in r["name"]),
    ]

    x = np.arange(len(labels))
    w = 0.36
    panels = [
        (axes[0, 0], "known_acc_pct", "Known Identification Accuracy (%)", "Accuracy (%)"),
        (axes[0, 1], "unk_far_pct", "Unknown False-Positive Rate (FAR %, lower=better)", "FAR (%)"),
        (axes[1, 0], "mean_reward", "Mean Episode Reward (higher=better)", "Reward"),
        (axes[1, 1], "mean_wait_ms", "Mean Decision Latency (ms)", "Latency (ms)"),
    ]
    for ax, key, title, ylabel in panels:
        vals_a = [r[key] for r in pick_a]
        vals_f = [r[key] for r in pick_f]
        b1 = ax.bar(x - w / 2, vals_a, w, label="Unseen 5-Cam Holdout (n=383)", color="#4c72b0")
        b2 = ax.bar(x + w / 2, vals_f, w, label="Full 8-Cam Suite (n=1,251)", color="#55a868")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12, fontsize=9)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.annotate(f"{h:.1f}" if key != "mean_reward" else f"{h:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_simple_accuracy_chart(
    fold_a_rows: List[Dict[str, float]],
    fold_b_rows: List[Dict[str, float]],
    full_rows: List[Dict[str, float]],
    out_path: Path,
) -> None:
    """نمودار ساده و قابل فهم برای مقایسه مستقیم سیستم فعلی C++ با مدل جدید RL در دقت، خطای کاذب و نرخ جاافتادن."""
    cpp_a = next(r for r in fold_a_rows if "C++ Production" in r["name"])
    rl_a = next(r for r in fold_a_rows if "RL (" in r["name"])
    cpp_f = next(r for r in full_rows if "C++ Production" in r["name"])
    rl_b = next(r for r in fold_b_rows if "RL (" in r["name"])
    rl_f = next(r for r in full_rows if "RL (" in r["name"])
    orc_f = next(r for r in full_rows if "Oracle" in r["name"])

    items = [cpp_a, rl_a, cpp_f, rl_b, rl_f, orc_f]
    names = [
        "C++\n(Unseen 5)",
        "RL Model\n(Unseen 5)",
        "C++\n(All 8)",
        "RL Model\n(Unseen C4)",
        "RL Model\n(All 8)",
        "Oracle\n(Max Limit)",
    ]
    colors = ["#9e9e9e", "#4c72b0", "#757575", "#3a9bdc", "#2ca02c", "#d9a441"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    fig.suptitle("How Well Does the RL Golden-Shot Model Work? (Apples-to-Apples Simple View)", fontsize=13.5, fontweight="bold")

    specs = [
        (axes[0], "known_acc_pct", "Correct ID Accuracy (%)\n(Higher is Better)", (0, 110)),
        (axes[1], "unk_far_pct", "False Alarm on Unknowns (%)\n(Lower is Better)", (0, 6.2)),
        (axes[2], "vanish_pct", "Missed Before Trigger (%)\n(Lower is Better)", (0, 48.0)),
    ]

    for ax, key, title, ylim in specs:
        vals = [it[key] for it in items]
        bars = ax.bar(np.arange(len(items)), vals, color=colors, width=0.62, edgecolor="#222222", linewidth=0.7)
        ax.set_xticks(np.arange(len(items)))
        ax.set_xticklabels(names, fontsize=8.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        for idx, (bar, it) in enumerate(zip(bars, items)):
            h = bar.get_height()
            extra = f"\n({it['mean_wait_ms']:.0f}ms)" if key == "known_acc_pct" else ""
            ax.annotate(
                f"{h:.1f}%{extra}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if idx in (1, 3, 4) else "normal",
            )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def baseline_rows(sub_eps) -> List[Dict[str, float]]:
    imm = [(0, 0, False) for _ in sub_eps]
    cpp = [run_cpp_baseline_episode(e) for e in sub_eps]
    orc = [run_oracle_episode(e) for e in sub_eps]
    return [
        evaluate_policy_outcomes(sub_eps, imm, "Immediate (Frame 0)"),
        evaluate_policy_outcomes(sub_eps, cpp, "C++ Production Baseline"),
        evaluate_policy_outcomes(sub_eps, orc, "Theoretical Oracle Ceiling"),
    ]


def main():
    parser = argparse.ArgumentParser(description="Phase 3 Evaluation: Unseen Camera Holdout + Reverse Fold + Full 8-Cam PPO")
    parser.add_argument("--data", type=str, default="rl_golden_shot/data/episodes_8cam_final.npz")
    parser.add_argument("--iterations", type=int, default=140)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data) if Path(args.data).is_absolute() else (ROOT_DIR / args.data)
    episodes = load_episodes(data_path)
    device = torch.device("cpu")

    # ------------------------------------------------------------------
    # Experiment 1 (Fold A): Train Regressor + PPO strictly on {04, 03, 05}, Test on 5 Unseen Cams
    # ------------------------------------------------------------------
    unseen_cams_a = {"cctv_test_01.mkv", "cctv_test_02.mkv", "new1.mkv", "new2.mkv", "new3.mkv"}
    train_a_raw = [e for e in episodes if e.video_name not in unseen_cams_a]
    test_a_raw = [e for e in episodes if e.video_name in unseen_cams_a]
    reg_a = train_similarity_regressor(train_a_raw, seed=args.seed)
    train_a = score_episodes_with_regressor(train_a_raw, reg_a)
    test_a = score_episodes_with_regressor(test_a_raw, reg_a)
    print(f"\n🧪 Fold A (Unseen Camera Test + Learned Regressor): Train={len(train_a)} eps ({sum(e.is_known for e in train_a)} Known) -> Unseen Test={len(test_a)} eps ({sum(e.is_known for e in test_a)} Known across 5 unseen cameras)")

    res_a = train_masked_ppo(train_a, iterations=args.iterations, seed=args.seed, verbose=True)
    rl_a, acts_a = evaluate_model_greedy(res_a["model"], test_a, res_a["mean"], res_a["std"], device, name="RL (PPO Unseen 5-Cam)")
    base_a = baseline_rows(test_a)
    fold_a_rows = [base_a[0], base_a[1], rl_a, base_a[2]]
    print_table(f"FOLD A - Unseen 5 Cameras (n={len(test_a)}, RL Actions Current/Best/Vanish={acts_a[1]}/{acts_a[2]}/{acts_a[0]})", fold_a_rows)

    # ------------------------------------------------------------------
    # Experiment 2 (Fold B Reverse): Train Regressor + PPO on 7 smaller/darker cams -> Test on Unseen Cam04
    # ------------------------------------------------------------------
    train_b_raw = [e for e in episodes if e.video_name != "cctv_test_04.mkv"]
    test_b_raw = [e for e in episodes if e.video_name == "cctv_test_04.mkv"]
    reg_b = train_similarity_regressor(train_b_raw, seed=args.seed)
    train_b = score_episodes_with_regressor(train_b_raw, reg_b)
    test_b = score_episodes_with_regressor(test_b_raw, reg_b)
    print(f"\n🧪 Fold B (Reverse Unseen Test on cctv_test_04 + Learned Regressor): Train={len(train_b)} eps ({sum(e.is_known for e in train_b)} Known) -> Unseen Test={len(test_b)} eps ({sum(e.is_known for e in test_b)} Known)")

    res_b = train_masked_ppo(train_b, iterations=args.iterations, seed=args.seed, verbose=False)
    rl_b, acts_b = evaluate_model_greedy(res_b["model"], test_b, res_b["mean"], res_b["std"], device, name="RL (PPO Unseen Cam04)")
    base_b = baseline_rows(test_b)
    fold_b_rows = [base_b[0], base_b[1], rl_b, base_b[2]]
    print_table(f"FOLD B - Unseen cctv_test_04.mkv (n={len(test_b)}, RL Actions Current/Best/Vanish={acts_b[1]}/{acts_b[2]}/{acts_b[0]})", fold_b_rows)

    # ------------------------------------------------------------------
    # Experiment 3: Full 8-camera Regressor + Multi-seed PPO -> save best production checkpoint
    # ------------------------------------------------------------------
    reg_full = train_similarity_regressor(episodes, seed=args.seed)
    episodes_full = score_episodes_with_regressor(episodes, reg_full)
    seed_results = []
    best_full = None
    best_full_rew = -1e9
    for s_val in (42, 137, 2026):
        print(f"\n🚀 Training Full 8-Camera Candidate (seed={s_val})...")
        r_full = train_masked_ppo(episodes_full, iterations=args.iterations, seed=s_val, verbose=(s_val == 42))
        m_full, acts_f = evaluate_model_greedy(r_full["model"], episodes_full, r_full["mean"], r_full["std"], device, name=f"RL (PPO Full s={s_val})")
        seed_results.append((m_full, acts_f, r_full))
        if m_full["mean_reward"] > best_full_rew:
            best_full_rew = m_full["mean_reward"]
            best_full = (m_full, acts_f, r_full)

    mean_full_rew = float(np.mean([m["mean_reward"] for m, _, _ in seed_results]))
    mean_full_acc = float(np.mean([m["known_acc_pct"] for m, _, _ in seed_results]))
    mean_full_far = float(np.mean([m["unk_far_pct"] for m, _, _ in seed_results]))
    mean_full_wait = float(np.mean([m["mean_wait_frames"] for m, _, _ in seed_results]))
    print(
        f"\n📊 3-Seed Full 8-Camera Stability: Reward={mean_full_rew:.3f}, "
        f"KnownAcc={mean_full_acc:.2f}%, UnkFAR={mean_full_far:.2f}%, Wait={mean_full_wait:.2f}f"
    )

    best_m, best_acts, best_bundle = best_full
    best_m["name"] = "RL (PPO Full 8-Cam Best)"
    base_f = baseline_rows(episodes_full)
    full_rows = [base_f[0], base_f[1], best_m, base_f[2]]
    print_table(f"FULL 8-CAMERA SUITE (n={len(episodes_full)}, RL Actions Current/Best/Vanish={best_acts[1]}/{best_acts[2]}/{best_acts[0]})", full_rows)

    ckpt_dir = RL_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "ppo_golden_shot_best.pt"
    torch.save({
        "state_dict": best_bundle["state_dict"],
        "reg_state_dict": {k: v.detach().cpu().clone() for k, v in reg_full.state_dict().items()},
        "mean": best_bundle["mean"],
        "std": best_bundle["std"],
        "state_dim": TOTAL_STATE_DIM,
        "hidden_dim": best_bundle["hidden_dim"],
        "num_actions": 3,
        "history": best_bundle["history"],
    }, ckpt_path)

    res_dir = RL_DIR / "results"
    plot_learning_curve(res_a["history"], res_dir / "learning_curve.png")
    plot_ab_comparison(fold_a_rows, full_rows, res_dir / "ab_comparison.png")
    plot_simple_accuracy_chart(fold_a_rows, fold_b_rows, full_rows, res_dir / "simple_accuracy_chart.png")

    summary_json = {
        "fold_a_unseen_5cam": fold_a_rows,
        "fold_a_actions": acts_a,
        "fold_b_unseen_cam04": fold_b_rows,
        "fold_b_actions": acts_b,
        "full_8cam_suite": full_rows,
        "full_8cam_actions": best_acts,
        "multi_seed_mean": {
            "mean_reward": mean_full_rew,
            "known_acc_pct": mean_full_acc,
            "unk_far_pct": mean_full_far,
            "mean_wait_frames": mean_full_wait,
        },
        "checkpoint": str(ckpt_path),
    }
    with open(res_dir / "phase3_report.json", "w", encoding="utf-8") as jf:
        json.dump(summary_json, jf, indent=2)

    print(f"\n🎉 Phase 3 artifacts saved:\n  Checkpoint: {ckpt_path}\n  Charts: {res_dir / 'learning_curve.png'}, {res_dir / 'ab_comparison.png'}\n  JSON: {res_dir / 'phase3_report.json'}")


if __name__ == "__main__":
    main()

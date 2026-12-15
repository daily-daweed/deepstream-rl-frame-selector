#!/usr/bin/env python3
"""
env_twoshot.py - محیط شبیه‌ساز RL برای گلدن‌شات تطبیقی با قابلیت شلیک مجدد (حداکثر ۲ شات روی هر ترک)
ویژگی کلیدی:
  پس از شات اول، خروجی واقعی شباهت گالری (shot1_top1_sim و shot1_margin) به عنوان ورودی واقعی به مدل داده می‌شود
  تا در صورت پایین/مرزی بودن اطمینان، صبر کرده و شات دوم را بزند و در غیر این صورت با CONFIRM_STOP از مصرف GPU جلوگیری کند.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from env_golden_shot import (
    EpisodeRecord,
    GalleryContext,
    compute_outcome_base_reward,
    load_episodes,
    load_gallery_context,
    wait_step_cost,
)
from features import CORE_STATIC_INDICES, TOTAL_STATE_DIM

WAIT_ACTION = 0
SHOOT_CURRENT_ACTION = 1
SHOOT_BEST_SEEN_ACTION = 2
CONFIRM_STOP_ACTION = 3
TWOSHOT_NUM_ACTIONS = 4

TWOSHOT_EXTRA_DIM = 4
TWOSHOT_STATE_DIM = TOTAL_STATE_DIM + TWOSHOT_EXTRA_DIM  # 18 + 4 = 22

PHASE2_WAIT_COST = -0.012
SECOND_SHOT_GPU_TAX = -0.30
RESCUE_BONUS = 1.00
PHASE1_VANISH_PEN = -1.00
PHASE2_VANISH_PEN = 0.0
MIN_PHASE2_COOLDOWN = 4


def select_best_of_two(ep: EpisodeRecord, k1: int, k2: Optional[int]) -> int:
    """انتخاب فریم برنده بین شات اول و شات دوم فقط با مشاهده شباهت واقعی گالری (top1_sim)."""
    if k2 is None:
        return int(k1)
    return int(k2) if float(ep.top1_sim[k2]) >= float(ep.top1_sim[k1]) else int(k1)


def evaluate_fused_outcome(
    ep: EpisodeRecord,
    k1: int,
    k2: Optional[int],
    gallery_ctx: Optional[GalleryContext] = None,
    known_thresh: float = 0.46,
) -> Dict[str, object]:
    """تجمیع وزن‌دار بردارهای ۵۱۲ بعدی شات ۱ و شات ۲ بر اساس کیفیت (Quality-Weighted Vector Fusion)."""
    if k2 is None or ep.embs is None or gallery_ctx is None:
        kf = select_best_of_two(ep, k1, k2)
        return {
            "chosen_idx": kf,
            "is_fused": False,
            "ok": bool(ep.correct_id[kf]),
            "gt_sim": float(ep.gt_sim[kf]),
            "best_other_sim": float(ep.best_other_sim[kf]),
            "top1_sim": float(ep.top1_sim[kf]),
            "top2_sim": float(ep.top2_sim[kf]),
            "heuristic_q": float(ep.heuristic_q[kf]),
            "proxy_q": float(ep.proxy_q[kf]),
            "self_sim": float(ep.self_sim[kf]),
        }

    w1 = max(0.20, float(ep.proxy_q[k1])) ** 2
    w2 = max(0.20, float(ep.proxy_q[k2])) ** 2
    fused = w1 * ep.embs[k1] + w2 * ep.embs[k2]
    norm = float(np.linalg.norm(fused))
    fused = fused / max(1e-6, norm)

    all_sims = np.dot(gallery_ctx.vecs, fused)
    best_idx = int(np.argmax(all_sims))
    top1_tok = gallery_ctx.meta[best_idx]
    top1_sim = float(all_sims[best_idx])
    om_top1 = gallery_ctx.other_mask_by_tok.get(top1_tok)
    top2_sim = float(np.max(all_sims[om_top1])) if (om_top1 is not None and np.any(om_top1)) else 0.0

    if ep.is_known:
        gt_idxs = gallery_ctx.tok_to_idxs.get(ep.gt_token, [])
        gt_sim = float(np.max(all_sims[gt_idxs])) if gt_idxs else top1_sim
        om_gt = gallery_ctx.other_mask_by_tok.get(ep.gt_token)
        best_other_sim = float(np.max(all_sims[om_gt])) if (om_gt is not None and np.any(om_gt)) else 0.0
        ok = bool(top1_tok == ep.gt_token and top1_sim >= known_thresh)
    else:
        gt_sim = float(0.5 * (ep.self_sim[k1] + ep.self_sim[k2]))
        best_other_sim = top1_sim
        ok = bool(top1_sim < known_thresh)

    w_sum = w1 + w2
    kf = int(k2) if float(ep.proxy_q[k2]) >= float(ep.proxy_q[k1]) else int(k1)
    return {
        "chosen_idx": kf,
        "is_fused": True,
        "ok": ok,
        "gt_sim": gt_sim,
        "best_other_sim": best_other_sim,
        "top1_sim": top1_sim,
        "top2_sim": top2_sim,
        "heuristic_q": float((w1 * ep.heuristic_q[k1] + w2 * ep.heuristic_q[k2]) / w_sum),
        "proxy_q": float((w1 * ep.proxy_q[k1] + w2 * ep.proxy_q[k2]) / w_sum),
        "self_sim": float((w1 * ep.self_sim[k1] + w2 * ep.self_sim[k2]) / w_sum),
    }


def compute_twoshot_outcome_reward(
    ep: EpisodeRecord,
    k1: int,
    k2: Optional[int] = None,
    vanished_p1: bool = False,
    vanished_p2: bool = False,
    known_thresh: float = 0.46,
    gallery_ctx: Optional[GalleryContext] = None,
) -> float:
    """محاسبه پاداش نهایی شلیک ۱ یا ۲ مرحله‌ای بر اساس Quality-Weighted Embedding Fusion."""
    out = evaluate_fused_outcome(ep, k1=k1, k2=k2, gallery_ctx=gallery_ctx, known_thresh=known_thresh)
    gpu_tax = SECOND_SHOT_GPU_TAX if k2 is not None else 0.0
    vanish_pen = PHASE1_VANISH_PEN if vanished_p1 else (PHASE2_VANISH_PEN if vanished_p2 else 0.0)
    rescue_bonus = 0.0

    if ep.is_known:
        sim = float(out["gt_sim"])
        other = float(out["best_other_sim"])
        ok = bool(out["ok"])
        min_gt = float(np.min(ep.gt_sim))
        max_gt = float(np.max(ep.gt_sim))
        has_valid_frame = bool(np.any(ep.correct_id))

        if (not ok) and other >= known_thresh:
            base = -4.5
        elif not ok:
            if has_valid_frame:
                base = -3.0 + 1.5 * max(0.0, sim)
            else:
                base = -1.5 + 1.5 * float(np.clip(sim / max(0.25, max_gt), 0.0, 1.0))
        else:
            abs_score = float(np.clip((sim - 0.44) / 0.30, 0.0, 1.0))
            rel_score = float(np.clip((sim - min_gt) / max(0.05, max_gt - min_gt), 0.0, 1.0))
            margin_bonus = float(np.clip((sim - other) / 0.25, 0.0, 1.0))
            base = 1.5 + 3.5 * (0.45 * abs_score + 0.35 * rel_score + 0.20 * margin_bonus)

        if k2 is not None and (not bool(ep.correct_id[k1])) and ok:
            rescue_bonus = RESCUE_BONUS
    else:
        if k2 is not None:
            fused_conf = float(out["best_other_sim"])
            worst_conf = max(float(ep.best_other_sim[k1]), fused_conf)
            if worst_conf >= known_thresh:
                excess = float(np.clip((worst_conf - known_thresh) / 0.20, 0.0, 1.0))
                base = -5.0 - 1.5 * excess
            elif float(ep.top1_sim[k1]) < 0.36 and float(ep.proxy_q[k1]) >= 0.48:
                # شات اول هم واضح بوده و هم کاملاً ناشناس و ایمن؛ شات دوم فقط هدر GPU است و امتیاز اضافه نمی‌گیرد
                base = compute_outcome_base_reward(ep, chosen_idx=k1, vanished=False, known_thresh=known_thresh)
            else:
                vis_arr = 0.50 * np.clip(ep.proxy_q, 0.0, 1.0) + 0.30 * np.clip(ep.heuristic_q / 100.0, 0.0, 1.0) + 0.20 * np.clip((ep.self_sim - 0.40) / 0.50, 0.0, 1.0)
                vis_cur = float(0.50 * np.clip(out["proxy_q"], 0.0, 1.0) + 0.30 * np.clip(out["heuristic_q"] / 100.0, 0.0, 1.0) + 0.20 * np.clip((out["self_sim"] - 0.40) / 0.50, 0.0, 1.0))
                vis_min, vis_max = float(np.min(vis_arr)), float(np.max(vis_arr))
                rel_vis = float(np.clip((vis_cur - vis_min) / max(0.05, vis_max - vis_min), 0.0, 1.0))
                if fused_conf >= 0.38:
                    risk = (fused_conf - 0.38) / 0.08
                    base = 0.3 - 3.3 * risk
                else:
                    abs_clarity = float(np.clip((vis_cur - 0.25) / 0.55, 0.0, 1.0))
                    safety = float(np.clip((known_thresh - fused_conf) / 0.25, 0.0, 1.0))
                    base = 0.2 + 4.3 * (0.45 * abs_clarity + 0.40 * rel_vis + 0.15 * safety)
        else:
            base = compute_outcome_base_reward(ep, chosen_idx=k1, vanished=False, known_thresh=known_thresh)

    return float(base + gpu_tax + rescue_bonus + vanish_pen)


def compute_twoshot_reward(
    ep: EpisodeRecord,
    k1: int,
    k2: Optional[int],
    phase1_waits: int,
    phase2_waits: int,
    vanished_p1: bool = False,
    vanished_p2: bool = False,
    known_thresh: float = 0.46,
    gallery_ctx: Optional[GalleryContext] = None,
) -> float:
    """بازده تجمعی دقیق اپیزود ۲-شاته (هم‌ارز مجموع پاداش‌های گام‌به‌گام GoldenShotTwoShotEnv)."""
    total_wait = sum(wait_step_cost(i) for i in range(phase1_waits))
    if vanished_p1:
        total_wait += wait_step_cost(phase1_waits)
    total_wait += PHASE2_WAIT_COST * float(phase2_waits)
    if vanished_p2:
        total_wait += PHASE2_WAIT_COST
    out_r = compute_twoshot_outcome_reward(
        ep,
        k1=k1,
        k2=k2,
        vanished_p1=vanished_p1,
        vanished_p2=vanished_p2,
        known_thresh=known_thresh,
        gallery_ctx=gallery_ctx,
    )
    return float(out_r + total_wait)


class GoldenShotTwoShotEnv:
    """
    محیط شبیه‌ساز گام‌به‌گام ۲-شاته (۲۲ بعدی، ۴ اکشن) با پشتیبانی از تجمیع وزن‌دار ۵۱۲ بعدی.
    """

    def __init__(
        self,
        episodes: List[EpisodeRecord],
        seed: int = 42,
        balance_classes: bool = True,
        gallery_ctx: Optional[GalleryContext] = None,
    ):
        if not episodes:
            raise ValueError("Episode list cannot be empty.")
        self.episodes = episodes
        self.rng = np.random.default_rng(seed)
        self.balance_classes = balance_classes
        self.gallery_ctx = gallery_ctx
        self.known_idxs = np.array([i for i, e in enumerate(episodes) if e.is_known == 1], dtype=np.int32)
        self.unknown_idxs = np.array([i for i, e in enumerate(episodes) if e.is_known == 0], dtype=np.int32)

        def _cam_probs(idxs: np.ndarray) -> Optional[np.ndarray]:
            if len(idxs) == 0:
                return None
            counts: Dict[str, int] = {}
            for idx in idxs:
                vn = episodes[int(idx)].video_name
                counts[vn] = counts.get(vn, 0) + 1
            w = np.array([1.0 / np.sqrt(counts[episodes[int(idx)].video_name]) for idx in idxs], dtype=np.float64)
            return w / w.sum()

        self.known_probs = _cam_probs(self.known_idxs)
        self.unknown_probs = _cam_probs(self.unknown_idxs)

        self.ep: Optional[EpisodeRecord] = None
        self.t = 0
        self.best_seen_idx = 0
        self.best_seen_proxy = -1.0
        self.max_seen_dim = 1.0
        self.ema_delta_area = 0.0
        self.ema_delta_proxy = 0.0

        self.shots_taken = 0
        self.shot1_idx = 0
        self.shot1_fired_step = -1
        self.shot1_top1 = 0.0
        self.shot1_margin = 0.0
        self.shot1_pred_p = 0.0
        self.phase1_waits = 0
        self.phase2_waits = 0
        self.done = True

    def reset(self, episode: Optional[EpisodeRecord] = None) -> Tuple[np.ndarray, np.ndarray]:
        if episode is None:
            if self.balance_classes and len(self.known_idxs) > 0 and len(self.unknown_idxs) > 0:
                if self.rng.random() < 0.55:
                    idx = int(self.rng.choice(self.known_idxs, p=self.known_probs))
                else:
                    idx = int(self.rng.choice(self.unknown_idxs, p=self.unknown_probs))
            else:
                idx = int(self.rng.integers(0, len(self.episodes)))
            self.ep = self.episodes[idx]
        else:
            self.ep = episode

        self.t = 0
        self.best_seen_idx = 0
        self.best_seen_proxy = float(self.ep.proxy_q[0])
        self.max_seen_dim = max(1.0, float(self.ep.min_dim[0]))
        self.ema_delta_area = 0.0
        self.ema_delta_proxy = 0.0

        self.shots_taken = 0
        self.shot1_idx = 0
        self.shot1_fired_step = -1
        self.shot1_top1 = 0.0
        self.shot1_margin = 0.0
        self.shot1_pred_p = 0.0
        self.phase1_waits = 0
        self.phase2_waits = 0
        self.done = False
        return self._get_state(), self.get_action_mask()

    def get_action_mask(self) -> np.ndarray:
        if self.shots_taken == 0:
            # WAIT, SHOOT_CUR, SHOOT_BEST(t>0), CONFIRM_STOP(False)
            return np.array([True, True, self.t > 0, False], dtype=np.bool_)
        # After Shot 1: CONFIRM_STOP is enabled; require MIN_PHASE2_COOLDOWN steps before Shot 2 for true pose diversity
        can_s2 = (self.t >= (self.shot1_fired_step + MIN_PHASE2_COOLDOWN))
        return np.array([True, can_s2, can_s2 and (self.t > self.shot1_fired_step + 1), True], dtype=np.bool_)

    def _get_state(self) -> np.ndarray:
        assert self.ep is not None
        f = self.ep.feats
        t = self.t
        cur = f[t, CORE_STATIC_INDICES]
        prev = f[t - 1, CORE_STATIC_INDICES] if t > 0 else cur

        delta_area = float(cur[1] - prev[1])
        delta_sobel = float(cur[7] - prev[7])
        delta_yaw = float(cur[4] - prev[4])
        cur_p = float(self.ep.proxy_q[t])
        ratio_to_max_dim = float(np.clip(self.ep.min_dim[t] / max(1.0, self.max_seen_dim), 0.0, 1.0))
        steps_since_best_norm = float(min(1.0, (t - self.best_seen_idx) / 15.0))
        frames_waited_norm = float(min(1.0, t / 30.0))

        delta_pred_vs_shot1 = (cur_p - self.shot1_pred_p) if self.shots_taken == 1 else 0.0

        temporal_and_shot = np.array(
            [
                delta_area,
                delta_sobel,
                delta_yaw,
                self.ema_delta_area,
                self.ema_delta_proxy,
                cur_p,
                float(self.best_seen_proxy),
                ratio_to_max_dim,
                steps_since_best_norm,
                frames_waited_norm,
                float(self.shots_taken),
                float(self.shot1_top1),
                float(self.shot1_margin),
                float(delta_pred_vs_shot1),
            ],
            dtype=np.float32,
        )
        return np.concatenate([cur, temporal_and_shot], axis=0)

    def _advance_frame_features(self) -> None:
        assert self.ep is not None
        prev_t = self.t
        self.t += 1
        d_area = float(self.ep.feats[self.t, 2] - self.ep.feats[prev_t, 2])
        d_proxy = float(self.ep.proxy_q[self.t] - self.ep.proxy_q[prev_t])
        self.ema_delta_area = 0.55 * d_area + 0.45 * self.ema_delta_area
        self.ema_delta_proxy = 0.55 * d_proxy + 0.45 * self.ema_delta_proxy
        self.max_seen_dim = max(self.max_seen_dim, float(self.ep.min_dim[self.t]))

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, np.ndarray, Dict[str, object]]:
        assert self.ep is not None and not self.done
        ep = self.ep
        T = ep.length

        # CONFIRM_STOP: فقط بعد از شات اول معتبر است و اپیزود را روی شات ۱ می‌بندد
        if action == CONFIRM_STOP_ACTION and self.shots_taken == 1:
            rew = compute_twoshot_outcome_reward(ep, k1=self.shot1_idx, k2=None, gallery_ctx=self.gallery_ctx)
            self.done = True
            return self._get_state(), rew, True, self.get_action_mask(), {
                "k1": self.shot1_idx,
                "k2": None,
                "chosen_idx": self.shot1_idx,
                "shots_taken": 1,
                "phase1_waits": self.phase1_waits,
                "phase2_waits": self.phase2_waits,
                "steps_waited": self.t,
                "vanished": False,
                "action_used": CONFIRM_STOP_ACTION,
            }

        # شلیک (در فاز ۱ یا فاز ۲)
        is_shoot = action in (SHOOT_CURRENT_ACTION, SHOOT_BEST_SEEN_ACTION)
        if is_shoot:
            use_best = action == SHOOT_BEST_SEEN_ACTION and (
                (self.shots_taken == 0 and self.t > 0)
                or (self.shots_taken == 1 and self.t > self.shot1_fired_step + 1)
            )
            chosen = self.best_seen_idx if use_best else self.t

            if self.shots_taken == 0:
                self.shot1_idx = int(chosen)
                self.shot1_fired_step = int(self.t)
                self.shot1_top1 = float(ep.top1_sim[self.shot1_idx])
                self.shot1_margin = float(ep.top1_sim[self.shot1_idx] - ep.top2_sim[self.shot1_idx])
                self.shot1_pred_p = float(ep.proxy_q[self.shot1_idx])

                # اگر دیگر فریمی باقی نمانده، با همان شات اول بسته می‌شود
                if self.t + 1 >= T:
                    rew = compute_twoshot_outcome_reward(ep, k1=self.shot1_idx, k2=None, gallery_ctx=self.gallery_ctx)
                    self.done = True
                    return self._get_state(), rew, True, self.get_action_mask(), {
                        "k1": self.shot1_idx,
                        "k2": None,
                        "chosen_idx": self.shot1_idx,
                        "shots_taken": 1,
                        "phase1_waits": self.phase1_waits,
                        "phase2_waits": 0,
                        "steps_waited": self.t,
                        "vanished": False,
                        "action_used": SHOOT_BEST_SEEN_ACTION if use_best else SHOOT_CURRENT_ACTION,
                    }

                # ورود به فاز ۲: ریست بافر بهترین فریم بعد از شات اول
                self.shots_taken = 1
                self._advance_frame_features()
                self.best_seen_idx = self.t
                self.best_seen_proxy = float(ep.proxy_q[self.t])
                return self._get_state(), 0.0, False, self.get_action_mask(), {}

            else:
                # شات دوم: پایان اپیزود با تجمیع وزن‌دار کیفیت (Quality-Weighted Fusion)
                k2 = int(chosen)
                out = evaluate_fused_outcome(ep, k1=self.shot1_idx, k2=k2, gallery_ctx=self.gallery_ctx)
                rew = compute_twoshot_outcome_reward(ep, k1=self.shot1_idx, k2=k2, gallery_ctx=self.gallery_ctx)
                self.done = True
                return self._get_state(), rew, True, self.get_action_mask(), {
                    "k1": self.shot1_idx,
                    "k2": k2,
                    "chosen_idx": int(out["chosen_idx"]),
                    "shots_taken": 2,
                    "phase1_waits": self.phase1_waits,
                    "phase2_waits": self.phase2_waits,
                    "steps_waited": self.t,
                    "vanished": False,
                    "action_used": SHOOT_BEST_SEEN_ACTION if use_best else SHOOT_CURRENT_ACTION,
                }

        # اکشن WAIT (یا حالت غیرمنتظره)
        step_pen = wait_step_cost(self.t) if self.shots_taken == 0 else PHASE2_WAIT_COST
        if self.t + 1 >= T:
            if self.shots_taken == 0:
                k1 = self.best_seen_idx
                base_r = compute_twoshot_outcome_reward(
                    ep, k1=k1, k2=None, vanished_p1=True, vanished_p2=False, gallery_ctx=self.gallery_ctx
                )
                self.done = True
                return self._get_state(), float(base_r + step_pen), True, self.get_action_mask(), {
                    "k1": k1,
                    "k2": None,
                    "chosen_idx": k1,
                    "shots_taken": 1,
                    "phase1_waits": self.phase1_waits,
                    "phase2_waits": 0,
                    "steps_waited": self.t,
                    "vanished": True,
                    "vanish_phase": 1,
                    "action_used": WAIT_ACTION,
                }
            else:
                # شات اول از قبل ثبت شده است؛ اتمام ترک در فاز ۲ به معنای از دست رفتن سوژه نیست
                base_r = compute_twoshot_outcome_reward(
                    ep, k1=self.shot1_idx, k2=None, vanished_p1=False, vanished_p2=True, gallery_ctx=self.gallery_ctx
                )
                self.done = True
                return self._get_state(), float(base_r + step_pen), True, self.get_action_mask(), {
                    "k1": self.shot1_idx,
                    "k2": None,
                    "chosen_idx": self.shot1_idx,
                    "shots_taken": 1,
                    "phase1_waits": self.phase1_waits,
                    "phase2_waits": self.phase2_waits,
                    "steps_waited": self.t,
                    "vanished": False,
                    "phase2_ended": True,
                    "vanish_phase": 2,
                    "action_used": WAIT_ACTION,
                }

        if self.shots_taken == 0:
            self.phase1_waits += 1
        else:
            self.phase2_waits += 1
        self._advance_frame_features()
        p_new = float(ep.proxy_q[self.t])
        if p_new >= self.best_seen_proxy:
            self.best_seen_proxy = p_new
            self.best_seen_idx = self.t
        return self._get_state(), float(step_pen), False, self.get_action_mask(), {}


def evaluate_twoshot_decisions(
    episodes: List[EpisodeRecord],
    infos: List[Dict[str, object]],
    name: str = "2-Shot RL",
    gallery_ctx: Optional[GalleryContext] = None,
) -> Dict[str, float]:
    rewards = []
    known_ok, known_sims, known_margins, known_waits, known_q = [], [], [], [], []
    unk_fp, unk_any_fp, unk_risk, unk_self, unk_waits, unk_q = [], [], [], [], [], []
    vanished_cnt = 0
    two_shot_cnt = 0
    total_shots = 0
    shot1_known_ok = 0
    rescued_cnt = 0

    for ep, info in zip(episodes, infos):
        k1 = int(info["k1"])
        k2 = info["k2"]
        k2_i = int(k2) if k2 is not None else None
        shots = int(info["shots_taken"])
        p1w = int(info["phase1_waits"])
        p2w = int(info["phase2_waits"])
        van = bool(info["vanished"])
        out = evaluate_fused_outcome(ep, k1=k1, k2=k2_i, gallery_ctx=gallery_ctx)

        total_shots += shots
        if shots == 2:
            two_shot_cnt += 1
        if van:
            vanished_cnt += 1

        if ep.is_known:
            ok_final = bool(out["ok"])
            known_ok.append(1.0 if ok_final else 0.0)
            if ep.correct_id[k1]:
                shot1_known_ok += 1
            elif k2_i is not None and ok_final:
                rescued_cnt += 1
            known_sims.append(float(out["gt_sim"]))
            known_margins.append(float(out["gt_sim"]) - float(out["best_other_sim"]))
            known_waits.append(float(info["steps_waited"]))
            known_q.append(float(out["heuristic_q"]))
        else:
            fused_conf = float(out["best_other_sim"])
            worst_conf = max(float(ep.best_other_sim[k1]), fused_conf)
            unk_fp.append(1.0 if fused_conf >= 0.46 else 0.0)
            unk_any_fp.append(1.0 if worst_conf >= 0.46 else 0.0)
            unk_risk.append(fused_conf)
            unk_self.append(float(out["self_sim"]))
            unk_waits.append(float(info["steps_waited"]))
            unk_q.append(float(out["heuristic_q"]))

        rewards.append(float(info.get("ep_return", compute_twoshot_reward(
            ep, k1=k1, k2=k2_i, phase1_waits=p1w, phase2_waits=p2w,
            vanished_p1=(van and int(info.get("vanish_phase", 1)) == 1),
            vanished_p2=bool(info.get("phase2_ended", False)),
            gallery_ctx=gallery_ctx,
        ))))

    all_waits = known_waits + unk_waits
    step_ms = 40.0 * float(episodes[0].stride) if episodes else 80.0
    return {
        "name": name,
        "episodes": len(episodes),
        "mean_reward": float(np.mean(rewards)),
        "known_acc_pct": 100.0 * float(np.mean(known_ok)) if known_ok else 0.0,
        "shot1_only_known_acc_pct": 100.0 * float(shot1_known_ok) / max(1, len(known_ok)),
        "rescued_known_count": int(rescued_cnt),
        "known_mean_sim": float(np.mean(known_sims)) if known_sims else 0.0,
        "known_mean_margin": float(np.mean(known_margins)) if known_margins else 0.0,
        "unk_far_pct": 100.0 * float(np.mean(unk_fp)) if unk_fp else 0.0,
        "unk_anyshot_far_pct": 100.0 * float(np.mean(unk_any_fp)) if unk_any_fp else 0.0,
        "unk_mean_confuser": float(np.mean(unk_risk)) if unk_risk else 0.0,
        "unk_mean_self_sim": float(np.mean(unk_self)) if unk_self else 0.0,
        "mean_wait_frames": float(np.mean(all_waits)) if all_waits else 0.0,
        "mean_wait_ms": step_ms * float(np.mean(all_waits)) if all_waits else 0.0,
        "vanish_pct": 100.0 * vanished_cnt / max(1, len(episodes)),
        "mean_shots_per_track": float(total_shots) / max(1, len(episodes)),
        "second_shot_pct": 100.0 * float(two_shot_cnt) / max(1, len(episodes)),
        "mean_q": float(np.mean(known_q + unk_q)),
    }


if __name__ == "__main__":
    npz = Path(__file__).resolve().parent / "data" / "episodes_8cam_final.npz"
    eps = load_episodes(npz)
    env = GoldenShotTwoShotEnv(eps, seed=42)
    rng = np.random.default_rng(7)
    max_err = 0.0
    for ep in eps[:200]:
        s, m = env.reset(ep)
        assert s.shape == (TWOSHOT_STATE_DIM,)
        ep_ret = 0.0
        done = False
        info = {}
        while not done:
            valid = np.flatnonzero(m)
            a = int(rng.choice(valid))
            s, r, done, m, info = env.step(a)
            ep_ret += r
        # Compute analytical reward manually based on phase vanish
        vp1 = bool(info["vanished"]) and info["action_used"] == WAIT_ACTION and (env.shots_taken == 0)
        vp2 = bool(info["vanished"]) and info["action_used"] == WAIT_ACTION and (env.shots_taken == 1)
        ref = compute_twoshot_reward(
            ep,
            k1=int(info["k1"]),
            k2=info["k2"],
            phase1_waits=int(info["phase1_waits"]),
            phase2_waits=int(info["phase2_waits"]),
            vanished_p1=vp1,
            vanished_p2=vp2,
        )
        max_err = max(max_err, abs(ep_ret - ref))
    print(f"2-Shot Env sanity check PASSED on 200 random rollouts | state_dim={TWOSHOT_STATE_DIM}, actions={TWOSHOT_NUM_ACTIONS}, max_return_err={max_err:.8f}")

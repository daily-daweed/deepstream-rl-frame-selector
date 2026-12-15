#!/usr/bin/env python3
"""
env_golden_shot.py - محیط شبیه‌ساز RL برای انتخاب گلدن‌شات (فاز ۲)
شامل:
  1. ساخت بردار ۲۶ بعدی حالت (۲۰ ویژگی ایستای مستقل از دوربین + ۶ ویژگی حرکت/تاریخچه زمانی)
  2. پیاده‌سازی تابع پاداش ۰ تا ۵ برای Known و جریمه خطای کاذب/تشابه برای Unknown
  3. شبیه‌سازی دقیق الگوریتم فعلی C++ (main_v4_optimized.cpp) و حد بالای تئوری (Oracle) برای مقایسه Baseline
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from features import CORE_STATIC_DIM, CORE_STATIC_INDICES, TEMPORAL_FEATURE_DIM, TOTAL_STATE_DIM


WAIT_ACTION = 0
SHOOT_CURRENT_ACTION = 1
SHOOT_BEST_SEEN_ACTION = 2
NUM_ACTIONS = 3

ACTION_NAMES = {
    WAIT_ACTION: "WAIT",
    SHOOT_CURRENT_ACTION: "SHOOT_CURRENT",
    SHOOT_BEST_SEEN_ACTION: "SHOOT_BEST_SEEN",
}


@dataclass
class EpisodeRecord:
    index: int
    cam_index: int
    video_name: str
    is_known: int
    is_real_known: int
    gt_token: str
    feats: np.ndarray            # (T, 20) float32
    heuristic_q: np.ndarray      # (T,) float32
    min_dim: np.ndarray          # (T,) float32
    yaw_sym: np.ndarray          # (T,) float32
    top1_sim: np.ndarray         # (T,) float32
    top2_sim: np.ndarray         # (T,) float32
    gt_sim: np.ndarray           # (T,) float32
    best_other_sim: np.ndarray   # (T,) float32
    self_sim: np.ndarray         # (T,) float32
    correct_id: np.ndarray       # (T,) bool
    proxy_q: np.ndarray          # (T,) float32 - امتیاز قابل مشاهده لحظه‌ای برای نگهداری بهترین بافر
    box_norm: Optional[np.ndarray] = None  # (T, 4) float32
    embs: Optional[np.ndarray] = None      # (T, 512) float16 or float32 normalized
    stride: int = 2

    @property
    def length(self) -> int:
        return len(self.heuristic_q)


@dataclass
class GalleryContext:
    vecs: np.ndarray                         # (G, 512) float32 L2-normalized
    meta: List[str]                          # length G
    tok_to_idxs: Dict[str, List[int]]
    other_mask_by_tok: Dict[str, np.ndarray]


def load_gallery_context(index_prefix: Path) -> Optional[GalleryContext]:
    """بارگذاری بردارهای گالری (rl_face_index.bin + _meta.json) برای شبیه‌سازی دقیق تجمیع ۲-شاته."""
    idx_path = Path(str(index_prefix) + "_index.bin")
    meta_path = Path(str(index_prefix) + "_meta.json")
    if not idx_path.is_file() or not meta_path.is_file():
        return None
    root_dir = Path(__file__).resolve().parent.parent
    lcc_site = str(root_dir / "lcc_server" / "venv" / "lib" / "python3.12" / "site-packages")
    if Path(lcc_site).is_dir() and lcc_site not in sys.path:
        sys.path.append(lcc_site)
    import faiss

    idx = faiss.read_index(str(idx_path))
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = [str(m).strip() for m in json.load(f)]
    nt = idx.ntotal
    vecs = np.asarray([idx.reconstruct(i) for i in range(nt)], dtype=np.float32)
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
    meta = meta[:nt]
    unique_toks = sorted(set(meta))
    tok_to_idxs: Dict[str, List[int]] = {t: [] for t in unique_toks}
    for i, t in enumerate(meta):
        tok_to_idxs[t].append(i)
    other_mask_by_tok = {t: np.array([m != t for m in meta], dtype=bool) for t in unique_toks}
    return GalleryContext(vecs=vecs, meta=meta, tok_to_idxs=tok_to_idxs, other_mask_by_tok=other_mask_by_tok)


def compute_observable_proxy_quality(feats: np.ndarray) -> np.ndarray:
    """
    امتیاز کیفیت قابل مشاهده در لحظه (بدون نیاز به گالری یا GT) برای انتخاب بهترین کاندیدای بافر (SHOOT_BEST_SEEN).
    تنظیم‌شده بر اساس همبستگی واقعی با دقت ArcFace روی ویدیوها:
      تیزی لبه و بلور (sobel/laplacian)، نسبت فاصله چشم و تمام‌رخی، اطمینان دیتکتور، روشنایی مناسب (کم نبودن هیستوگرام تیره)، و سر صاف.
    """
    dim_norm = np.clip(feats[:, 0] / 0.85, 0.0, 1.0)
    det_conf = np.clip((feats[:, 4] - 0.35) / 0.65, 0.0, 1.0)
    roll_good = np.clip(1.0 - feats[:, 5] / 0.45, 0.0, 1.0)
    yaw_sym = np.clip(feats[:, 6], 0.0, 1.0)
    pitch_good = np.clip(1.0 - np.maximum(0.0, feats[:, 7] - 0.55) / 0.45, 0.0, 1.0)
    eye_ratio = np.clip((feats[:, 8] - 0.25) / 0.35, 0.0, 1.0)
    blur_good = np.clip(feats[:, 9] / 1.05, 0.0, 1.0)
    sobel_good = np.clip(feats[:, 10] / 0.90, 0.0, 1.0)
    luma_good = np.clip(feats[:, 11] / 0.55, 0.0, 1.0) * np.clip(1.0 - np.maximum(0.0, feats[:, 11] - 0.80) / 0.20, 0.0, 1.0)
    dark_hist_pen = np.clip(feats[:, 16] - 0.30, 0.0, 0.70)

    score = (
        0.22 * sobel_good
        + 0.20 * blur_good
        + 0.16 * eye_ratio
        + 0.14 * yaw_sym
        + 0.10 * det_conf
        + 0.08 * dim_norm
        + 0.06 * luma_good
        + 0.04 * pitch_good
        + 0.04 * roll_good
        - 0.12 * dark_hist_pen
    )
    return np.clip(score, 0.01, 1.0).astype(np.float32)


def load_episodes(npz_path: Path, load_embs: bool = False) -> List[EpisodeRecord]:
    d = np.load(str(npz_path), allow_pickle=False)
    offsets = d["offsets"]
    cam_index = d["cam_index"]
    is_known = d["is_known"]
    is_real_known = d["is_real_known"] if "is_real_known" in d else is_known
    gt_token = d["gt_token"]
    video_name = d["video_name"]
    stride_val = int(d["stride"][0]) if "stride" in d else 3

    feats = d["feats"].astype(np.float32)
    box_norm = d["box_norm"].astype(np.float32) if "box_norm" in d else None
    heuristic_q = d["heuristic_q"].astype(np.float32)
    min_dim = d["min_dim"].astype(np.float32)
    yaw_sym = d["yaw_sym"].astype(np.float32)
    top1_sim = d["top1_sim"].astype(np.float32)
    top2_sim = d["top2_sim"].astype(np.float32)
    gt_sim = d["gt_sim"].astype(np.float32)
    best_other_sim = d["best_other_sim"].astype(np.float32)
    self_sim = d["self_sim"].astype(np.float32)
    correct_id = d["correct_id"].astype(np.bool_)

    embs_all = None
    if load_embs:
        embs_path = Path(npz_path).with_name(Path(npz_path).stem + "_embs.npy")
        if embs_path.is_file():
            embs_all = np.load(str(embs_path), mmap_mode="r")

    episodes: List[EpisodeRecord] = []
    for i in range(len(offsets) - 1):
        s, t = int(offsets[i]), int(offsets[i + 1])
        ep_feats = feats[s:t]
        ep_embs = np.asarray(embs_all[s:t], dtype=np.float32) if embs_all is not None else None
        episodes.append(EpisodeRecord(
            index=i,
            cam_index=int(cam_index[i]),
            video_name=str(video_name[i]),
            is_known=int(is_known[i]),
            is_real_known=int(is_real_known[i]),
            gt_token=str(gt_token[i]),
            feats=ep_feats,
            heuristic_q=heuristic_q[s:t],
            min_dim=min_dim[s:t],
            yaw_sym=yaw_sym[s:t],
            top1_sim=top1_sim[s:t],
            top2_sim=top2_sim[s:t],
            gt_sim=gt_sim[s:t],
            best_other_sim=best_other_sim[s:t],
            self_sim=self_sim[s:t],
            correct_id=correct_id[s:t],
            proxy_q=compute_observable_proxy_quality(ep_feats),
            box_norm=box_norm[s:t] if box_norm is not None else None,
            embs=ep_embs,
            stride=stride_val,
        ))
    return episodes


def compute_outcome_base_reward(
    ep: EpisodeRecord,
    chosen_idx: int,
    vanished: bool = False,
    known_thresh: float = 0.46,
) -> float:
    """
    پاداش پایه کیفیت شلیک (بدون هزینه زمانی هر گام WAIT):
      - افراد Known: دقت شناسایی + کیفیت مطلق و نسبی شباهت کسینوسی در ترک + حاشیه اطمینان (تا +5.0)
      - افراد Unknown: پاداش وضوح بدون شباهت اشتباه به گالری (تا +4.5) و جریمه سنگین False Positive (تا -6.5)
      - در صورت از دست رفتن ترک (vanished=True): جریمه تاخیر/از دست دادن (-1.0)
    """
    vanish_pen = 1.00 if vanished else 0.0

    if ep.is_known:
        sim = float(ep.gt_sim[chosen_idx])
        other = float(ep.best_other_sim[chosen_idx])
        ok = bool(ep.correct_id[chosen_idx])
        min_gt = float(np.min(ep.gt_sim))
        max_gt = float(np.max(ep.gt_sim))
        has_valid_frame = bool(np.any(ep.correct_id))

        if (not ok) and other >= known_thresh:
            # شناسایی غلط فرد شناخته‌شده به جای فرد دیگر گالری
            base = -4.5
        elif not ok:
            if has_valid_frame:
                # فریم درست در ترک موجود بوده ولی شات بد انتخاب شده است
                base = -3.0 + 1.5 * max(0.0, sim)
            else:
                # هیچ فریم بالای آستانه در ترک نبوده؛ بر اساس نزدیکی به سقف ترک نمره می‌گیرد
                base = -1.5 + 1.5 * float(np.clip(sim / max(0.25, max_gt), 0.0, 1.0))
        else:
            abs_score = float(np.clip((sim - 0.44) / 0.30, 0.0, 1.0))
            rel_score = float(np.clip((sim - min_gt) / max(0.05, max_gt - min_gt), 0.0, 1.0))
            margin_bonus = float(np.clip((sim - other) / 0.25, 0.0, 1.0))
            base = 1.5 + 3.5 * (0.45 * abs_score + 0.35 * rel_score + 0.20 * margin_bonus)
    else:
        conf_sim = float(ep.best_other_sim[chosen_idx])
        vis_arr = 0.50 * np.clip(ep.proxy_q, 0.0, 1.0) + 0.30 * np.clip(ep.heuristic_q / 100.0, 0.0, 1.0) + 0.20 * np.clip((ep.self_sim - 0.40) / 0.50, 0.0, 1.0)
        vis_cur = float(vis_arr[chosen_idx])
        vis_min = float(np.min(vis_arr))
        vis_max = float(np.max(vis_arr))
        rel_vis = float(np.clip((vis_cur - vis_min) / max(0.05, vis_max - vis_min), 0.0, 1.0))

        if conf_sim >= known_thresh:
            # خطای کاذب (False Positive): شات بدِ ناشناس به اشتباه شبیه فرد گالری شد
            excess = float(np.clip((conf_sim - known_thresh) / 0.20, 0.0, 1.0))
            base = -5.0 - 1.5 * excess
        elif conf_sim >= 0.38:
            # ناحیه پرریسک نزدیک آستانه تشخیص (شباهت خطرناک به فرد شناخته‌شده)
            risk = (conf_sim - 0.38) / 0.08
            base = 0.3 - 3.3 * risk
        else:
            # ناشناس ایمن: پاداش شدیداً وابسته به کیفیت تصویر و رسیدن به قله وضوح ترک (جلوگیری از شلیک تنبل روی فریم 0 تار)
            abs_clarity = float(np.clip((vis_cur - 0.25) / 0.55, 0.0, 1.0))
            safety = float(np.clip((known_thresh - conf_sim) / 0.25, 0.0, 1.0))
            base = 0.2 + 4.3 * (0.45 * abs_clarity + 0.40 * rel_vis + 0.15 * safety)

    return float(base - vanish_pen)


def wait_step_cost(t: int) -> float:
    # صبر ارزان در ~۱.۶ ثانیه اول (۲۰ گام با استراید ۲)، سپس جریمه بیشتر برای جلوگیری از Vanish
    return -0.006 if t < 20 else -0.028


def compute_reward(
    ep: EpisodeRecord,
    chosen_idx: int,
    steps_waited: int,
    vanished: bool = False,
    known_thresh: float = 0.46,
) -> float:
    """بازده تجمعی دقیق اپیزود (هم‌ارز مجموع پاداش‌های گام‌به‌گام GoldenShotEnv)."""
    total_wait = sum(wait_step_cost(k) for k in range(steps_waited))
    if vanished:
        total_wait += wait_step_cost(steps_waited)
    return float(compute_outcome_base_reward(ep, chosen_idx, vanished=vanished, known_thresh=known_thresh) + total_wait)


class GoldenShotEnv:
    """
    محیط گام‌به‌گام RL روی اپیزودهای استخراج‌شده بدون هیچ‌گونه استفاده از اطلاعات آینده یا GT در بردار State.
    """

    def __init__(self, episodes: List[EpisodeRecord], seed: int = 42, balance_classes: bool = True):
        if not episodes:
            raise ValueError("Episode list cannot be empty.")
        self.episodes = episodes
        self.rng = np.random.default_rng(seed)
        self.balance_classes = balance_classes
        self.known_idxs = np.array([i for i, e in enumerate(episodes) if e.is_known == 1], dtype=np.int32)
        self.unknown_idxs = np.array([i for i, e in enumerate(episodes) if e.is_known == 0], dtype=np.int32)

        # وزن‌دهی ملایم برای جلوگیری از غلبه یک دوربین پرجمعیت روی دوربین‌های کوچک‌تر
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
        self.done = False
        return self._get_state(), self.get_action_mask()

    def get_action_mask(self) -> np.ndarray:
        """
        توجه: عامل در محیط واقعی نمی‌داند ترک چه زمانی تمام می‌شود، پس WAIT هرگز روی t==T-1 از روی تقلب مسدود نمی‌شود.
        تنها در فریم 0، اکشن SHOOT_BEST_SEEN تکراری است و مسدود می‌شود.
        """
        if self.t == 0:
            return np.array([True, True, False], dtype=np.bool_)
        return np.array([True, True, True], dtype=np.bool_)

    def _get_state(self) -> np.ndarray:
        assert self.ep is not None
        f = self.ep.feats
        t = self.t
        cur = f[t, CORE_STATIC_INDICES]
        prev = f[t - 1, CORE_STATIC_INDICES] if t > 0 else cur

        # 8 ویژگی هسته‌ای + 10 ویژگی زمانی: [delta_area, delta_sobel, delta_yaw, ema_area, ema_proxy, pred_cur, pred_best, dim/max_dim, since_best, waited]
        delta_area = float(cur[1] - prev[1])
        delta_sobel = float(cur[7] - prev[7])
        delta_yaw = float(cur[4] - prev[4])
        cur_p = float(self.ep.proxy_q[t])
        ratio_to_max_dim = float(np.clip(self.ep.min_dim[t] / max(1.0, self.max_seen_dim), 0.0, 1.0))
        steps_since_best_norm = float(min(1.0, (t - self.best_seen_idx) / 15.0))
        frames_waited_norm = float(min(1.0, t / 30.0))

        temporal = np.array(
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
            ],
            dtype=np.float32,
        )
        return np.concatenate([cur, temporal], axis=0)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, np.ndarray, Dict[str, object]]:
        assert self.ep is not None and not self.done
        ep = self.ep
        T = ep.length

        if action == SHOOT_CURRENT_ACTION or (action == SHOOT_BEST_SEEN_ACTION and self.t == 0):
            chosen_idx = self.t
            rew = compute_outcome_base_reward(ep, chosen_idx=chosen_idx, vanished=False)
            self.done = True
            return self._get_state(), rew, True, self.get_action_mask(), {
                "chosen_idx": chosen_idx,
                "steps_waited": self.t,
                "vanished": False,
                "action_used": SHOOT_CURRENT_ACTION,
            }

        if action == SHOOT_BEST_SEEN_ACTION:
            chosen_idx = self.best_seen_idx
            rew = compute_outcome_base_reward(ep, chosen_idx=chosen_idx, vanished=False)
            self.done = True
            return self._get_state(), rew, True, self.get_action_mask(), {
                "chosen_idx": chosen_idx,
                "steps_waited": self.t,
                "vanished": False,
                "action_used": SHOOT_BEST_SEEN_ACTION,
            }

        # WAIT action
        step_pen = wait_step_cost(self.t)
        if self.t + 1 >= T:
            chosen_idx = self.best_seen_idx
            base_r = compute_outcome_base_reward(ep, chosen_idx=chosen_idx, vanished=True)
            self.done = True
            return self._get_state(), float(base_r + step_pen), True, self.get_action_mask(), {
                "chosen_idx": chosen_idx,
                "steps_waited": self.t,
                "vanished": True,
                "action_used": WAIT_ACTION,
            }

        prev_t = self.t
        self.t += 1
        d_area = float(ep.feats[self.t, 2] - ep.feats[prev_t, 2])
        d_proxy = float(ep.proxy_q[self.t] - ep.proxy_q[prev_t])
        self.ema_delta_area = 0.55 * d_area + 0.45 * self.ema_delta_area
        self.ema_delta_proxy = 0.55 * d_proxy + 0.45 * self.ema_delta_proxy
        self.max_seen_dim = max(self.max_seen_dim, float(ep.min_dim[self.t]))

        p_new = float(ep.proxy_q[self.t])
        if p_new >= self.best_seen_proxy:
            self.best_seen_proxy = p_new
            self.best_seen_idx = self.t

        return self._get_state(), float(step_pen), False, self.get_action_mask(), {}


def run_cpp_baseline_episode(ep: EpisodeRecord) -> Tuple[int, int, bool]:
    """
    شبیه‌سازی وفادار و خط‌به‌خط منطق Golden-Shot در face_tracking/main_v4_optimized.cpp (خطوط 1501 تا 1695):
      - آستانه حداقل کیفیت: 18.0
      - Early Trigger: (q >= 50 و dim >= 38) یا (45 <= dim <= 125 و q >= 40)
      - پنجره Fallback: 6 فریم مشاهده شده؛ اگر کاندیدا dim >= 24 و q >= 18 داشت شلیک می‌شود،
        وگرنه شمارنده ریست می‌شود. اگر کل ترک تمام شود و شلیک نشده باشد، فریم 0/بهترین کاندیدا به عنوان fallback/miss لحاظ می‌شود.
    خروجی: (chosen_idx, steps_waited, vanished_without_trigger)
    """
    golden_shot_thresh = 50.0
    golden_min_thresh = 18.0
    golden_window_frames = 6
    early_min_px = 38.0
    fallback_min_px = 24.0

    best_idx = -1
    best_q = -1.0
    best_dim = -1.0
    observed_in_win = 0

    T = ep.length
    for t in range(T):
        q = float(ep.heuristic_q[t])
        dim = float(ep.min_dim[t])
        geom_ok = q >= golden_min_thresh

        # ۲. شلیک فوری (Early Golden Trigger)
        if geom_ok:
            if (q >= golden_shot_thresh and dim >= early_min_px) or (45.0 <= dim <= 125.0 and q >= (golden_shot_thresh - 10.0)):
                return t, t, False

        # ۳. ذخیره بهترین کاندیدای میانی و ۴. بررسی انقضای پنجره ۶ فریمی
        if geom_ok and dim >= fallback_min_px:
            if best_idx < 0:
                best_idx = t
                best_q = q
                best_dim = dim
            elif q > best_q or (q >= best_q - 4.0 and dim > best_dim * 1.15):
                best_idx = t
                best_q = q
                best_dim = dim

        observed_in_win += 1
        if observed_in_win >= golden_window_frames:
            if best_idx >= 0 and best_q >= golden_min_thresh and best_dim >= fallback_min_px:
                return best_idx, t, False
            observed_in_win = 0

    # ترک تمام شد بدون اینکه پنجره یا شلیک فوری تریگر شود
    if best_idx >= 0:
        return best_idx, T - 1, True
    return int(np.argmax(ep.heuristic_q)), T - 1, True


def run_oracle_episode(ep: EpisodeRecord) -> Tuple[int, int, bool]:
    """حد بالای تئوری (Oracle دانا به GT): بهترین تصمیم ممکن با توجه به امتیاز پاداش واقعی همین محیط."""
    best_idx = 0
    best_wait = 0
    best_r = -1e9
    for t in range(ep.length):
        # انتخاب یا شلیک در همان فریم یا با بهترین حافظه تجمیعی از 0..t در گام t
        r_cur = compute_reward(ep, chosen_idx=t, steps_waited=t, vanished=False)
        if r_cur > best_r:
            best_r = r_cur
            best_idx = t
            best_wait = t
    return best_idx, best_wait, False


def evaluate_policy_outcomes(
    episodes: List[EpisodeRecord],
    decisions: List[Tuple[int, int, bool]],
    name: str = "Policy",
) -> Dict[str, float]:
    rewards = []
    known_ok, known_sims, known_margins, known_waits, known_q = [], [], [], [], []
    unk_fp, unk_risk, unk_self, unk_waits, unk_q = [], [], [], [], []
    vanished_cnt = 0

    for ep, (chosen_idx, waited, vanished) in zip(episodes, decisions):
        r = compute_reward(ep, chosen_idx=chosen_idx, steps_waited=waited, vanished=vanished)
        rewards.append(r)
        if vanished:
            vanished_cnt += 1
        if ep.is_known:
            known_ok.append(1.0 if ep.correct_id[chosen_idx] else 0.0)
            known_sims.append(float(ep.gt_sim[chosen_idx]))
            known_margins.append(float(ep.gt_sim[chosen_idx] - ep.best_other_sim[chosen_idx]))
            known_waits.append(float(waited))
            known_q.append(float(ep.heuristic_q[chosen_idx]))
        else:
            conf = float(ep.best_other_sim[chosen_idx])
            unk_fp.append(1.0 if conf >= 0.46 else 0.0)
            unk_risk.append(conf)
            unk_self.append(float(ep.self_sim[chosen_idx]))
            unk_waits.append(float(waited))
            unk_q.append(float(ep.heuristic_q[chosen_idx]))

    all_waits = known_waits + unk_waits
    step_ms = 40.0 * float(episodes[0].stride) if episodes else 80.0
    return {
        "name": name,
        "episodes": len(episodes),
        "mean_reward": float(np.mean(rewards)),
        "known_acc_pct": 100.0 * float(np.mean(known_ok)) if known_ok else 0.0,
        "known_mean_sim": float(np.mean(known_sims)) if known_sims else 0.0,
        "known_mean_margin": float(np.mean(known_margins)) if known_margins else 0.0,
        "unk_far_pct": 100.0 * float(np.mean(unk_fp)) if unk_fp else 0.0,
        "unk_mean_confuser": float(np.mean(unk_risk)) if unk_risk else 0.0,
        "unk_mean_self_sim": float(np.mean(unk_self)) if unk_self else 0.0,
        "mean_wait_frames": float(np.mean(all_waits)) if all_waits else 0.0,
        "mean_wait_ms": step_ms * float(np.mean(all_waits)) if all_waits else 0.0,
        "vanish_pct": 100.0 * vanished_cnt / max(1, len(episodes)),
        "mean_q": float(np.mean(known_q + unk_q)),
    }


def benchmark_baselines(episodes: List[EpisodeRecord], seed: int = 42) -> List[Dict[str, float]]:
    rng = np.random.default_rng(seed)

    # 1. Immediate Shoot (t=0)
    imm_dec = [(0, 0, False) for _ in episodes]

    # 2. Random step baseline
    rand_dec = []
    for ep in episodes:
        t = int(rng.integers(0, ep.length))
        rand_dec.append((t, t, False))

    # 3. Exact C++ Production Golden-Shot
    cpp_dec = [run_cpp_baseline_episode(ep) for ep in episodes]

    # 4. Heuristic-Max (wait all track, pick best proxy_q - shows latency cost if never stops early)
    proxy_full_dec = [(int(np.argmax(ep.proxy_q)), ep.length - 1, False) for ep in episodes]

    # 5. Oracle Ceiling (Upper bound with wait & reward trade-off)
    oracle_dec = [run_oracle_episode(ep) for ep in episodes]

    return [
        evaluate_policy_outcomes(episodes, imm_dec, "Immediate (Frame 0)"),
        evaluate_policy_outcomes(episodes, rand_dec, "Random Frame"),
        evaluate_policy_outcomes(episodes, cpp_dec, "C++ Production Baseline"),
        evaluate_policy_outcomes(episodes, proxy_full_dec, "Full-Wait ProxyMax"),
        evaluate_policy_outcomes(episodes, oracle_dec, "Theoretical Oracle Ceiling"),
    ]


def verify_env_sanity(episodes: List[EpisodeRecord]) -> Dict[str, float]:
    """تست سلامت شبیه‌ساز گام‌به‌گام (ابعاد، نبود NaN، پایان‌پذیری اپیزود، ماسک اکشن و تساوی بازده تجمعی با compute_reward)."""
    env = GoldenShotEnv(episodes, seed=123, balance_classes=True)
    nan_count = 0
    steps_total = 0
    max_ret_err = 0.0
    for ep in episodes[:100]:
        s, mask = env.reset(ep)
        assert s.shape == (TOTAL_STATE_DIM,), f"Bad state shape: {s.shape}"
        assert mask.tolist() == [True, True, False], f"Bad t=0 mask: {mask}"
        nan_count += int(np.isnan(s).sum())
        done = False
        ep_ret = 0.0
        while not done:
            valid_actions = np.flatnonzero(mask)
            act = int(valid_actions[0]) if env.t < 3 else int(valid_actions[-1])
            s, r, done, mask, info = env.step(act)
            ep_ret += float(r)
            nan_count += int(np.isnan(s).sum()) + int(np.isnan(r))
            steps_total += 1
        ref = compute_reward(ep, info["chosen_idx"], info["steps_waited"], vanished=info["vanished"])
        max_ret_err = max(max_ret_err, abs(ep_ret - ref))
    assert max_ret_err < 1e-5, f"Reward telescoping mismatch: {max_ret_err}"
    return {"checked_episodes": min(100, len(episodes)), "steps_total": steps_total, "nans": nan_count, "max_ret_err": max_ret_err}


def main():
    parser = argparse.ArgumentParser(description="Phase 2: GoldenShotEnv Sanity Check & C++ Baseline Benchmark")
    parser.add_argument("--data", type=str, default="rl_golden_shot/data/episodes_8cam_final.npz", help="Path to NPZ dataset")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data_path = Path(args.data) if Path(args.data).is_absolute() else (root / args.data)
    episodes = load_episodes(data_path)
    sanity = verify_env_sanity(episodes)
    print(f"✅ Env Sanity Check: {sanity['checked_episodes']} episodes, {sanity['steps_total']} steps, NaNs={sanity['nans']}")

    results = benchmark_baselines(episodes)
    print("\n" + "=" * 108)
    print(f"{'Policy':<28} | {'Reward':>7} | {'KnownAcc':>8} | {'KnownSim':>8} | {'UnkFAR':>7} | {'Wait(frm)':>9} | {'Wait(ms)':>8} | {'Vanish%':>7}")
    print("-" * 108)
    for row in results:
        print(
            f"{row['name']:<28} | {row['mean_reward']:>7.3f} | {row['known_acc_pct']:>7.2f}% | "
            f"{row['known_mean_sim']:>8.3f} | {row['unk_far_pct']:>6.2f}% | {row['mean_wait_frames']:>9.2f} | "
            f"{row['mean_wait_ms']:>7.0f}ms | {row['vanish_pct']:>6.2f}%"
        )
    print("=" * 108)


if __name__ == "__main__":
    main()

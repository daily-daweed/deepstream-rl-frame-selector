"""
features.py - استخراج ویژگی‌های کاملاً مستقل از دوربین و رزولوشن برای عامل RL Golden-Shot
تمام ویژگی‌ها نرمال‌سازی‌شده هستند تا مدل آموزش‌دیده روی هر دوربین و رزولوشن جدید تعمیم‌پذیر بماند.
"""

from typing import Tuple, Dict, Any
try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np

STATIC_FEATURE_DIM = 20
# 8 ویژگی هسته‌ای کاملاً مستقل از دوربین و نور (حذف ویژگی‌های پرنویز یا وابسته به دوربین مثل حاشیه کادر و هیستوگرام مطلق)
CORE_STATIC_INDICES = [1, 2, 4, 5, 6, 7, 8, 10]
CORE_STATIC_DIM = len(CORE_STATIC_INDICES)  # 8
TEMPORAL_FEATURE_DIM = 10
TOTAL_STATE_DIM = CORE_STATIC_DIM + TEMPORAL_FEATURE_DIM  # 18

STATIC_FEATURE_NAMES = [
    "dim_norm",
    "aspect_ratio",
    "area_ratio_sqrt",
    "edge_margin_norm",
    "det_conf",
    "roll_ratio",
    "yaw_symmetry",
    "pitch_proxy",
    "eye_dist_ratio",
    "blur_laplacian",
    "edge_sobel",
    "luma_mean",
    "luma_std",
    "dark_clip_ratio",
    "bright_clip_ratio",
    "lr_light_asym",
    "hist_bin_0",
    "hist_bin_1",
    "hist_bin_2",
    "hist_bin_3",
]

CORE_STATIC_NAMES = [STATIC_FEATURE_NAMES[i] for i in CORE_STATIC_INDICES]

TEMPORAL_FEATURE_NAMES = [
    "delta_area",
    "delta_sobel",
    "delta_yaw",
    "ema_delta_area",
    "ema_delta_proxy",
    "pred_sim_cur",
    "pred_sim_best",
    "ratio_to_max_dim",
    "steps_since_best_norm",
    "frames_waited_norm",
]


def compute_cpp_heuristic_quality(
    lmk: np.ndarray,
    width: float,
    height: float,
    conf: float,
    min_face_px: float = 22.0,
) -> float:
    """بازتولید دقیق فرمول فعلی compute_face_quality_score در main_v4_optimized.cpp برای مقایسه Baseline."""
    if width < min_face_px or height < min_face_px:
        return 0.0

    lx, ly = float(lmk[0, 0]), float(lmk[0, 1])
    rx, ry = float(lmk[1, 0]), float(lmk[1, 1])
    nx, ny = float(lmk[2, 0]), float(lmk[2, 1])

    edx = rx - lx
    edy = ry - ly
    eye_dist = float(np.hypot(edx, edy))
    if eye_dist < 4.0:
        return 10.0

    roll_ratio = abs(edy) / (eye_dist + 1e-4)
    s_roll = 25.0 * max(0.0, 1.0 - (roll_ratio / 0.45))

    eye_ux = edx / (eye_dist + 1e-4)
    eye_uy = edy / (eye_dist + 1e-4)
    proj_l = (nx - lx) * eye_ux + (ny - ly) * eye_uy
    proj_r = (rx - nx) * eye_ux + (ry - ny) * eye_uy

    if proj_l > 0.0 and proj_r > 0.0:
        yaw_ratio = min(proj_l, proj_r) / (max(proj_l, proj_r) + 1e-4)
        s_yaw = 35.0 * min(1.0, max(0.0, (yaw_ratio - 0.20) / 0.60))
    else:
        s_yaw = 8.0

    min_dim = min(width, height)
    if min_dim >= 56.0:
        s_scale = 25.0
    else:
        s_scale = 25.0 * max(0.0, (min_dim - min_face_px) / (56.0 - min_face_px))

    s_conf = 15.0 * min(1.0, max(0.0, (conf - 0.35) / 0.50))
    return max(10.0, s_roll + s_yaw + s_scale + s_conf)


def extract_static_face_features(
    frame_bgr: np.ndarray,
    box_xywh: Tuple[float, float, float, float],
    lmk: np.ndarray,
    det_conf: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    استخراج بردار ۲۰ بعدی مستقل از دوربین (مقیاس، زاویه، هیستوگرام نوری، سایه یک‌طرفه و تاری).
    """
    fh, fw = frame_bgr.shape[:2]
    x, y, bw, bh = [float(v) for v in box_xywh]
    bw = max(4.0, bw)
    bh = max(4.0, bh)
    min_dim = min(bw, bh)

    x1 = max(0, min(fw - 2, int(round(x))))
    y1 = max(0, min(fh - 2, int(round(y))))
    x2 = max(x1 + 2, min(fw, int(round(x + bw))))
    y2 = max(y1 + 2, min(fh, int(round(y + bh))))

    roi_bgr = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    # نرمال‌سازی تاری روی مقیاس استاندارد 64x64 تا دوربین‌های مختلف قابل مقایسه بمانند
    gray_std = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_LINEAR)
    lap_var = float(cv2.Laplacian(gray_std, cv2.CV_32F).var())
    gx = cv2.Sobel(gray_std, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_std, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mean = float(np.mean(np.hypot(gx, gy)))

    # هیستوگرام نوری و توزیع روشنایی
    g_float = gray_std.astype(np.float32)
    luma_mean = float(np.mean(g_float) / 255.0)
    luma_std = float(min(1.0, (np.std(g_float) / 128.0)))
    dark_clip = float(np.mean(g_float < 25.0))
    bright_clip = float(np.mean(g_float > 235.0))

    left_half = g_float[:, :32]
    right_half = g_float[:, 32:]
    lr_asym = float(min(1.0, abs(np.mean(left_half) - np.mean(right_half)) / 128.0))

    hist, _ = np.histogram(gray_std, bins=4, range=(0, 256))
    hist_norm = hist.astype(np.float32) / max(1.0, float(hist.sum()))

    # هندسه ۵ لندمارک
    lx, ly = float(lmk[0, 0]), float(lmk[0, 1])
    rx, ry = float(lmk[1, 0]), float(lmk[1, 1])
    nx, ny = float(lmk[2, 0]), float(lmk[2, 1])
    mx1, my1 = float(lmk[3, 0]), float(lmk[3, 1])
    mx2, my2 = float(lmk[4, 0]), float(lmk[4, 1])

    edx = rx - lx
    edy = ry - ly
    eye_dist = float(np.hypot(edx, edy))
    roll_ratio = float(min(1.0, abs(edy) / (eye_dist + 1e-4)))

    eye_ux = edx / (eye_dist + 1e-4)
    eye_uy = edy / (eye_dist + 1e-4)
    proj_l = (nx - lx) * eye_ux + (ny - ly) * eye_uy
    proj_r = (rx - nx) * eye_ux + (ry - ny) * eye_uy
    if proj_l > 0.0 and proj_r > 0.0:
        yaw_sym = float(min(proj_l, proj_r) / (max(proj_l, proj_r) + 1e-4))
    else:
        yaw_sym = 0.0

    eye_mid_y = 0.5 * (ly + ry)
    mouth_mid_y = 0.5 * (my1 + my2)
    d_eye_nose = max(0.5, abs(ny - eye_mid_y))
    d_nose_mouth = max(0.5, abs(mouth_mid_y - ny))
    pitch_proxy = float(min(1.0, (d_eye_nose / d_nose_mouth) / 2.5))

    dim_norm = float(min(1.5, np.log1p(min_dim) / np.log1p(160.0)))
    aspect = float(np.clip(bw / bh, 0.3, 2.0))
    area_sqrt = float(min(2.0, np.sqrt((bw * bh) / max(1.0, float(fw * fh))) * 10.0))
    margin_px = min(float(x1), float(y1), float(fw - x2), float(fh - y2))
    edge_margin = float(min(1.0, max(0.0, margin_px / max(1.0, min_dim)) / 3.0))
    eye_dist_ratio = float(min(1.0, eye_dist / max(1.0, min_dim)))
    blur_norm = float(min(1.5, np.log1p(lap_var) / np.log1p(1500.0)))
    sobel_norm = float(min(1.5, sobel_mean / 80.0))

    vec = np.array([
        dim_norm,
        aspect,
        area_sqrt,
        edge_margin,
        float(np.clip(det_conf, 0.0, 1.0)),
        roll_ratio,
        yaw_sym,
        pitch_proxy,
        eye_dist_ratio,
        blur_norm,
        sobel_norm,
        luma_mean,
        luma_std,
        dark_clip,
        bright_clip,
        lr_asym,
        float(hist_norm[0]),
        float(hist_norm[1]),
        float(hist_norm[2]),
        float(hist_norm[3]),
    ], dtype=np.float32)

    heur_q = compute_cpp_heuristic_quality(lmk, bw, bh, det_conf)
    aux = {
        "min_dim": min_dim,
        "heuristic_q": heur_q,
        "blur_lap": lap_var,
        "yaw_sym": yaw_sym,
    }
    return vec, aux

#!/usr/bin/env python3
"""
video_benchmark.py - تست واقعی روی ویدیو (cctv_test_01.mkv) برای مقایسه سرعت پردازش، سربار لحظه‌ای و دقت شناسایی
بین پایپ‌لاین فعلی C++ Golden-Shot و مدل جدید RL Golden-Shot (فاز ۴).
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
RL_DIR = Path(__file__).resolve().parent
FACE_DIR = ROOT_DIR / "face_tracking"

import torch
for extra_site in (
    str(ROOT_DIR / "lcc_server" / "venv" / "lib" / "python3.12" / "site-packages"),
    "/usr/lib/python3.12/dist-packages",
):
    if Path(extra_site).is_dir() and extra_site not in sys.path:
        sys.path.append(extra_site)
for p in (str(ROOT_DIR), str(RL_DIR), str(FACE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2
import faiss
import numpy as np

from extract_episodes import SimpleFaceTracker, TRTArcFace, TRTRetinaFace, align_face_5pt, compute_robust_centroid
from env_golden_shot import SHOOT_BEST_SEEN_ACTION, SHOOT_CURRENT_ACTION, WAIT_ACTION
from env_twoshot import CONFIRM_STOP_ACTION
from features import CORE_STATIC_DIM, CORE_STATIC_INDICES, compute_cpp_heuristic_quality, extract_static_face_features
from quality_regressor import SimilarityRegressor, predict_episode_proxy
from train_ppo import GoldenShotActorCritic, normalize_state


def load_rl_gallery() -> Tuple[np.ndarray, List[str], Dict[str, List[int]]]:
    idx = faiss.read_index(str(RL_DIR / "data" / "rl_face_index.bin"))
    with open(RL_DIR / "data" / "rl_face_meta.json", "r", encoding="utf-8") as f:
        meta = [str(m).strip() for m in json.load(f)]
    vecs = np.asarray([idx.reconstruct(i) for i in range(idx.ntotal)], dtype=np.float32)
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
    tok_to_idxs: Dict[str, List[int]] = {}
    for i, t in enumerate(meta):
        tok_to_idxs.setdefault(t, []).append(i)
    return vecs, meta, tok_to_idxs


def run_video_pipeline(
    video_path: Path,
    mode: str,
    detector: TRTRetinaFace,
    recognizer: TRTArcFace,
    gallery_vecs: np.ndarray,
    gallery_meta: List[str],
    model: GoldenShotActorCritic = None,
    regressor: SimilarityRegressor = None,
    mean: np.ndarray = None,
    std: np.ndarray = None,
    stride: int = 3,
    known_thresh: float = 0.46,
) -> Dict[str, object]:
    """
    اجرای واقعی پایپ‌لاین (دیکد + RetinaFace TensorRT + ردیاب + تصمیم‌گیری گلدن‌شات + ArcFace روی شات منتخب).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    tracker = SimpleFaceTracker(max_miss=2, min_iou=0.22)
    track_states: Dict[int, Dict[str, object]] = {}
    unique_toks = set(gallery_meta)
    other_mask_by_tok = {
        tok: np.array([m != tok for m in gallery_meta], dtype=bool)
        for tok in unique_toks
    }

    t_decode = 0.0
    t_det = 0.0
    t_feat_policy = 0.0
    t_arcface = 0.0
    frames_decoded = 0
    faces_evaluated = 0
    arcface_calls = 0

    t_all_start = time.perf_counter()
    frame_idx = 0

    while True:
        if frame_idx % stride != 0:
            if not cap.grab():
                break
            frame_idx += 1
            continue

        td0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        if frame.shape[1] != 1280 or frame.shape[0] != 720:
            frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
        td1 = time.perf_counter()
        t_decode += (td1 - td0)
        frames_decoded += 1

        tdet0 = time.perf_counter()
        dets = detector.detect_all(frame, conf_thresh=0.40, nms_thresh=0.35, min_face_px=20.0)
        tdet1 = time.perf_counter()
        t_det += (tdet1 - tdet0)

        matched = tracker.update(dets)
        for tid, det in matched:
            st = track_states.setdefault(tid, {
                "step": 0,
                "triggered": False,
                "vanished": False,
                "decision": None,
                # Old C++ heuristic state
                "cpp_best_q": -1.0,
                "cpp_best_dim": -1.0,
                "cpp_best_aligned": None,
                "cpp_best_step": -1,
                "cpp_win_obs": 0,
                # RL temporal state (1-shot & 2-shot)
                "prev_core": None,
                "prev_proxy": 0.0,
                "max_seen_dim": 1.0,
                "ema_area": 0.0,
                "ema_proxy": 0.0,
                "rl_best_proxy": -1.0,
                "rl_best_aligned": None,
                "rl_best_step": 0,
                # 2-Shot feedback state
                "shots_taken": 0,
                "shot1_fired_step": -1,
                "shot1_top1": 0.0,
                "shot1_margin": 0.0,
                "shot1_pred_p": 0.0,
                "shot1_decision": None,
                "shots_used": 0,
                "rescued": False,
            })

            if st["triggered"]:
                st["step"] += 1
                continue

            tf0 = time.perf_counter()
            faces_evaluated += 1
            box = det["box"]
            lmk = det["lmk"]
            conf = float(det["conf"])
            cur_dim = min(float(box[2]), float(box[3]))

            if mode == "cpp":
                q = compute_cpp_heuristic_quality(lmk, float(box[2]), float(box[3]), conf, min_face_px=22.0)
                geom_ok = (q >= 18.0)
                early = geom_ok and ((q >= 50.0 and cur_dim >= 38.0) or (45.0 <= cur_dim <= 125.0 and q >= 40.0))
                if early:
                    tf1 = time.perf_counter()
                    t_feat_policy += (tf1 - tf0)
                    ta0 = time.perf_counter()
                    al = align_face_5pt(frame, lmk)
                    if al is not None:
                        emb = recognizer.get_embedding(al)
                        arcface_calls += 1
                        sims = np.dot(gallery_vecs, emb)
                        bi = int(np.argmax(sims))
                        st["triggered"] = True
                        st["decision"] = (gallery_meta[bi], float(sims[bi]), st["step"], q, False)
                    t_arcface += (time.perf_counter() - ta0)
                else:
                    if geom_ok and cur_dim >= 24.0:
                        if st["cpp_best_step"] < 0 or q > st["cpp_best_q"] or (q >= st["cpp_best_q"] - 4.0 and cur_dim > st["cpp_best_dim"] * 1.15):
                            al = align_face_5pt(frame, lmk)
                            if al is not None:
                                st["cpp_best_q"] = q
                                st["cpp_best_dim"] = cur_dim
                                st["cpp_best_aligned"] = al
                                st["cpp_best_step"] = st["step"]
                    st["cpp_win_obs"] += 1
                    if st["cpp_win_obs"] >= 6:
                        if st["cpp_best_aligned"] is not None and st["cpp_best_q"] >= 18.0 and st["cpp_best_dim"] >= 24.0:
                            tf1 = time.perf_counter()
                            t_feat_policy += (tf1 - tf0)
                            ta0 = time.perf_counter()
                            emb = recognizer.get_embedding(st["cpp_best_aligned"])
                            arcface_calls += 1
                            sims = np.dot(gallery_vecs, emb)
                            bi = int(np.argmax(sims))
                            st["triggered"] = True
                            st["decision"] = (gallery_meta[bi], float(sims[bi]), st["step"], st["cpp_best_q"], False)
                            st["cpp_best_aligned"] = None
                            t_arcface += (time.perf_counter() - ta0)
                        else:
                            st["cpp_win_obs"] = 0
                            t_feat_policy += (time.perf_counter() - tf0)
                    else:
                        t_feat_policy += (time.perf_counter() - tf0)
            else:
                # New Streamlined RL Golden-Shot mode (8 Core + SimilarityRegressor + 18-Dim PPO)
                feat20, aux = extract_static_face_features(frame, box, lmk, conf)
                cur_core = feat20[CORE_STATIC_INDICES].astype(np.float32)
                cur_p = float(predict_episode_proxy(regressor, feat20[None, :])[0])
                step_i = st["step"]
                if step_i == 0:
                    d_area = d_sobel = d_yaw = 0.0
                    st["max_seen_dim"] = max(1.0, cur_dim)
                    st["rl_best_proxy"] = cur_p
                    st["rl_best_step"] = 0
                    st["rl_best_aligned"] = align_face_5pt(frame, lmk)
                else:
                    prev_core = st["prev_core"]
                    d_area = float(cur_core[1] - prev_core[1])
                    d_sobel = float(cur_core[7] - prev_core[7])
                    d_yaw = float(cur_core[4] - prev_core[4])
                    d_proxy = float(cur_p - st["prev_proxy"])
                    st["ema_area"] = 0.55 * d_area + 0.45 * st["ema_area"]
                    st["ema_proxy"] = 0.55 * d_proxy + 0.45 * st["ema_proxy"]
                    st["max_seen_dim"] = max(float(st["max_seen_dim"]), cur_dim)
                    if cur_p >= st["rl_best_proxy"]:
                        al_cand = align_face_5pt(frame, lmk)
                        if al_cand is not None:
                            st["rl_best_proxy"] = cur_p
                            st["rl_best_step"] = step_i
                            st["rl_best_aligned"] = al_cand

                ratio_to_max_dim = float(np.clip(cur_dim / max(1.0, float(st["max_seen_dim"])), 0.0, 1.0))
                temporal = np.array([
                    d_area,
                    d_sobel,
                    d_yaw,
                    st["ema_area"],
                    st["ema_proxy"],
                    cur_p,
                    st["rl_best_proxy"],
                    ratio_to_max_dim,
                    float(min(1.0, (step_i - st["rl_best_step"]) / 15.0)),
                    float(min(1.0, step_i / 30.0)),
                ], dtype=np.float32)
                state18 = np.concatenate([cur_core, temporal], axis=0)
                if mode == "rl":
                    sn = normalize_state(state18, mean, std)
                    with torch.no_grad():
                        logits, _ = model(torch.from_numpy(sn).unsqueeze(0))
                        if step_i == 0:
                            logits[0, SHOOT_BEST_SEEN_ACTION] = -1e9
                        act = int(torch.argmax(logits, dim=-1).item())
                else:
                    delta_vs_s1 = (cur_p - float(st["shot1_pred_p"])) if st["shots_taken"] == 1 else 0.0
                    extra4 = np.array([
                        float(st["shots_taken"]),
                        float(st["shot1_top1"]),
                        float(st["shot1_margin"]),
                        float(delta_vs_s1),
                    ], dtype=np.float32)
                    state22 = np.concatenate([state18, extra4], axis=0)
                    sn = normalize_state(state22, mean, std)
                    with torch.no_grad():
                        logits, _ = model(torch.from_numpy(sn).unsqueeze(0))
                        if st["shots_taken"] == 0:
                            if step_i == 0:
                                logits[0, SHOOT_BEST_SEEN_ACTION] = -1e9
                            logits[0, CONFIRM_STOP_ACTION] = -1e9
                        else:
                            if step_i <= int(st["shot1_fired_step"]) + 1:
                                logits[0, SHOOT_BEST_SEEN_ACTION] = -1e9
                        act = int(torch.argmax(logits, dim=-1).item())

                st["prev_core"] = cur_core
                st["prev_proxy"] = cur_p
                t_feat_policy += (time.perf_counter() - tf0)

                if mode == "twoshot" and act == CONFIRM_STOP_ACTION and st["shots_taken"] == 1:
                    st["triggered"] = True
                    st["decision"] = st["shot1_decision"]
                    st["rl_best_aligned"] = None
                elif act == SHOOT_CURRENT_ACTION or act == SHOOT_BEST_SEEN_ACTION:
                    ta0 = time.perf_counter()
                    if mode == "twoshot":
                        use_best = (act == SHOOT_BEST_SEEN_ACTION) and (
                            (st["shots_taken"] == 0 and step_i > 0)
                            or (st["shots_taken"] == 1 and step_i > int(st["shot1_fired_step"]) + 1)
                        )
                    else:
                        use_best = (act == SHOOT_BEST_SEEN_ACTION) and (step_i > 0)

                    al_use = st["rl_best_aligned"] if use_best else align_face_5pt(frame, lmk)
                    chosen_step_num = int(st["rl_best_step"]) if use_best else step_i
                    if al_use is not None:
                        emb = recognizer.get_embedding(al_use)
                        arcface_calls += 1
                        sims = np.dot(gallery_vecs, emb)
                        bi = int(np.argmax(sims))
                        top1_tok = gallery_meta[bi]
                        top1_sim = float(sims[bi])
                        om = other_mask_by_tok[top1_tok]
                        top2_sim = float(np.max(sims[om])) if np.any(om) else 0.0

                        if mode == "rl":
                            st["triggered"] = True
                            st["shots_used"] = 1
                            st["decision"] = (top1_tok, top1_sim, chosen_step_num, aux["heuristic_q"], False)
                            st["rl_best_aligned"] = None
                        else:
                            if st["shots_taken"] == 0:
                                st["shots_taken"] = 1
                                st["shot1_fired_step"] = step_i
                                st["shot1_top1"] = top1_sim
                                st["shot1_margin"] = top1_sim - top2_sim
                                st["shot1_pred_p"] = cur_p
                                st["shots_used"] = 1
                                st["shot1_decision"] = (top1_tok, top1_sim, chosen_step_num, aux["heuristic_q"], False)
                                # Reset best buffer after Shot 1 so Shot 2 picks best frame post-Shot-1
                                st["rl_best_proxy"] = -1.0
                                st["rl_best_aligned"] = None
                                st["rl_best_step"] = step_i + 1
                            else:
                                d1 = st["shot1_decision"]
                                d2 = (top1_tok, top1_sim, chosen_step_num, aux["heuristic_q"], False)
                                st["decision"] = d2 if top1_sim >= float(d1[1]) else d1
                                st["rescued"] = (float(d1[1]) < known_thresh) and (top1_sim >= known_thresh)
                                st["shots_used"] = 2
                                st["triggered"] = True
                                st["rl_best_aligned"] = None
                    t_arcface += (time.perf_counter() - ta0)

            st["step"] += 1

        frame_idx += 1

    # Handle any vanished tracks with cached best alignment
    raw_tracks = tracker.flush_all()
    for tid, st in track_states.items():
        if st["step"] < 4:
            continue
        if not st["triggered"]:
            st["vanished"] = True
            if mode == "twoshot" and st["shots_taken"] == 1:
                # Vanished in Phase 2 waiting for optional Shot 2 -> keep Shot 1 result (no extra ArcFace call)
                d1 = st["shot1_decision"]
                st["decision"] = (d1[0], d1[1], d1[2], d1[3], True)
            else:
                al_fb = st["cpp_best_aligned"] if mode == "cpp" else st["rl_best_aligned"]
                if al_fb is not None:
                    ta0 = time.perf_counter()
                    emb = recognizer.get_embedding(al_fb)
                    arcface_calls += 1
                    sims = np.dot(gallery_vecs, emb)
                    bi = int(np.argmax(sims))
                    st["shots_used"] = 1
                    st["decision"] = (gallery_meta[bi], float(sims[bi]), max(0, st["step"] - 1), st.get("cpp_best_q", 0.0), True)
                    t_arcface += (time.perf_counter() - ta0)

    total_sec = time.perf_counter() - t_all_start
    cap.release()

    # Collect summary over real tracks with length >= 4
    valid_tracks = [st for st in track_states.values() if st["step"] >= 4 and st["decision"] is not None]
    recognized = [st for st in valid_tracks if st["decision"][1] >= known_thresh]
    vanished_n = sum(1 for st in valid_tracks if st["decision"][4])
    waits = [st["decision"][2] for st in valid_tracks]
    sims_rec = [st["decision"][1] for st in recognized]
    two_shot_n = sum(1 for st in valid_tracks if st.get("shots_used", 1) == 2)
    rescued_n = sum(1 for st in recognized if st.get("rescued", False))

    return {
        "mode": mode,
        "video": video_path.name,
        "frames_decoded": frames_decoded,
        "total_sec": total_sec,
        "effective_fps": (frames_decoded * stride) / max(1e-6, total_sec),
        "processed_fps": frames_decoded / max(1e-6, total_sec),
        "t_decode_s": t_decode,
        "t_det_s": t_det,
        "t_feat_policy_ms_per_face": 1000.0 * t_feat_policy / max(1, faces_evaluated),
        "t_arcface_s": t_arcface,
        "faces_evaluated": faces_evaluated,
        "arcface_calls": arcface_calls,
        "valid_tracks": len(valid_tracks),
        "mean_shots_per_track": float(arcface_calls) / max(1, len(valid_tracks)),
        "second_shot_tracks": two_shot_n,
        "rescued_tracks": rescued_n,
        "recognized_tracks": len(recognized),
        "unique_ids_matched": sorted({st["decision"][0] for st in recognized}),
        "mean_matched_sim": float(np.mean(sims_rec)) if sims_rec else 0.0,
        "vanished_pct": 100.0 * vanished_n / max(1, len(valid_tracks)),
        "mean_wait_frames": float(np.mean(waits)) if waits else 0.0,
        "mean_wait_ms": 120.0 * float(np.mean(waits)) if waits else 0.0,
    }


def load_policy_bundle(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = GoldenShotActorCritic(int(ckpt["state_dim"]), int(ckpt["hidden_dim"]), int(ckpt["num_actions"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    reg = SimilarityRegressor(in_dim=CORE_STATIC_DIM)
    reg.load_state_dict(ckpt["reg_state_dict"])
    reg.eval()
    mean = ckpt["mean"].astype(np.float32)
    std = ckpt["std"].astype(np.float32)
    return model, reg, mean, std


def main():
    parser = argparse.ArgumentParser(description="Real-Video End-to-End Speed & Quality Benchmark")
    parser.add_argument("--video", type=str, default="virtual_cameras/videos/cctv_test_01.mkv")
    parser.add_argument("--ckpt", type=str, default="checkpoints/ppo_golden_shot_best.pt")
    parser.add_argument("--twoshot-ckpt", type=str, default="checkpoints/ppo_twoshot_best.pt")
    parser.add_argument("--det-engine", type=str, default="models/detection/retinaface_720p.engine")
    parser.add_argument("--rec-engine", type=str, default="face_tracking/r18_glint360k.engine")
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()

    def _resolve(p_str: str) -> Path:
        p = Path(p_str)
        if p.is_absolute() or p.exists():
            return p
        if (RL_DIR / p).exists():
            return RL_DIR / p
        return ROOT_DIR / p

    vp = _resolve(args.video)
    ckpt_p = _resolve(args.ckpt)
    ckpt2_p = _resolve(args.twoshot_ckpt)
    det_p = _resolve(args.det_engine)
    rec_p = _resolve(args.rec_engine)

    det = TRTRetinaFace(str(det_p))
    rec = TRTArcFace(str(rec_p))
    g_vecs, g_meta, _ = load_rl_gallery()

    m1, reg1, mean1, std1 = load_policy_bundle(ckpt_p)
    m2, reg2, mean2, std2 = load_policy_bundle(ckpt2_p)

    print(f"🎬 Benchmarking Old C++ vs 1-Shot RL vs 2-Shot Adaptive RL on {vp.name} (stride={args.stride})...")
    res_cpp = run_video_pipeline(vp, "cpp", det, rec, g_vecs, g_meta, stride=args.stride)
    res_rl = run_video_pipeline(vp, "rl", det, rec, g_vecs, g_meta, model=m1, regressor=reg1, mean=mean1, std=std1, stride=args.stride)
    res_2s = run_video_pipeline(vp, "twoshot", det, rec, g_vecs, g_meta, model=m2, regressor=reg2, mean=mean2, std=std2, stride=args.stride)

    print("\n" + "=" * 116)
    print(f"{'Metric':<32} | {'Old C++':>24} | {'1-Shot RL':>24} | {'2-Shot Adaptive RL':>24}")
    print("-" * 116)
    rows = [
        ("Video Time (s)", f"{res_cpp['total_sec']:.2f} s", f"{res_rl['total_sec']:.2f} s", f"{res_2s['total_sec']:.2f} s"),
        ("Effective Stream FPS", f"{res_cpp['effective_fps']:.1f} fps", f"{res_rl['effective_fps']:.1f} fps", f"{res_2s['effective_fps']:.1f} fps"),
        ("Feat+Policy Overhead (Py)", f"{res_cpp['t_feat_policy_ms_per_face']:.3f} ms/f", f"{res_rl['t_feat_policy_ms_per_face']:.3f} ms/f", f"{res_2s['t_feat_policy_ms_per_face']:.3f} ms/f"),
        ("ArcFace GPU Calls", f"{res_cpp['arcface_calls']}", f"{res_rl['arcface_calls']}", f"{res_2s['arcface_calls']} ({res_2s['mean_shots_per_track']:.2f}/trk)"),
        ("Valid Tracks (>=4 steps)", f"{res_cpp['valid_tracks']}", f"{res_rl['valid_tracks']}", f"{res_2s['valid_tracks']}"),
        ("Tracks Matched (>=0.46)", f"{res_cpp['recognized_tracks']}", f"{res_rl['recognized_tracks']}", f"{res_2s['recognized_tracks']} (rescued={res_2s['rescued_tracks']})"),
        ("Unique Gallery IDs Found", f"{len(res_cpp['unique_ids_matched'])}", f"{len(res_rl['unique_ids_matched'])}", f"{len(res_2s['unique_ids_matched'])}"),
        ("Mean Matched Similarity", f"{res_cpp['mean_matched_sim']:.3f}", f"{res_rl['mean_matched_sim']:.3f}", f"{res_2s['mean_matched_sim']:.3f}"),
        ("Vanished Before Done (%)", f"{res_cpp['vanished_pct']:.1f}%", f"{res_rl['vanished_pct']:.1f}%", f"{res_2s['vanished_pct']:.1f}%"),
        ("Mean Trigger Latency", f"{res_cpp['mean_wait_ms']:.0f} ms ({res_cpp['mean_wait_frames']:.2f}f)", f"{res_rl['mean_wait_ms']:.0f} ms ({res_rl['mean_wait_frames']:.2f}f)", f"{res_2s['mean_wait_ms']:.0f} ms ({res_2s['mean_wait_frames']:.2f}f)"),
    ]
    for label, v1, v2, v3 in rows:
        print(f"{label:<32} | {v1:>24} | {v2:>24} | {v3:>24}")
    print("=" * 116)

    out_json = RL_DIR / "results" / "video_benchmark_twoshot_report.json"
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump({"cpp": res_cpp, "rl_1shot": res_rl, "rl_2shot": res_2s}, jf, indent=2)
    print(f"💾 Saved live 3-way video benchmark -> {out_json}")


if __name__ == "__main__":
    main()

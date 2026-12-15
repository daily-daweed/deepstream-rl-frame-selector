#!/usr/bin/env python3
"""
extract_episodes.py - استخراج یک‌باره اپیزودهای واقعی عبور افراد (Tracks) از ویدیوهای دوربین‌ها
با استفاده از دقیقاً همان مدل‌های RetinaFace + 5-Point Umeyama + ArcFace (r18_glint360k) + FAISS پروژه.

پشتیبانی خودکار از دو بک‌اند:
  1. TensorRT + PyTorch CUDA (فوق‌سریع روی GPU با engineهای واقعی پروژه: retinaface_720p.engine + r18_glint360k.engine)
  2. ONNXRuntime (پشتیبان بدون نیاز به TensorRT)

اجرا با venv پروژه RL (بدون هیچ نصب جدید):
  ./rl_golden_shot/.venv/bin/python rl_golden_shot/extract_episodes.py
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
FACE_TRACKING_DIR = ROOT_DIR / "face_tracking"

# Import PyTorch first (when present in rl_golden_shot/.venv) before appending system dist-packages
# so system typing_extensions never shadows venv packages.
try:
    import torch
    HAS_TORCH_CUDA = torch.cuda.is_available()
except Exception:
    torch = None
    HAS_TORCH_CUDA = False

for extra_site in (
    str(ROOT_DIR / "lcc_server" / "venv" / "lib" / "python3.12" / "site-packages"),
    "/usr/lib/python3.12/dist-packages",
):
    if Path(extra_site).is_dir() and extra_site not in sys.path:
        sys.path.append(extra_site)

for p in (str(ROOT_DIR), str(FACE_TRACKING_DIR), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2
import faiss
import numpy as np
from tqdm import tqdm

try:
    import tensorrt as trt
    HAS_TRT = True
except Exception:
    trt = None
    HAS_TRT = False

from features import STATIC_FEATURE_DIM, extract_static_face_features


DEFAULT_VIDEOS = [
    "virtual_cameras/videos/cctv_test_01.mkv",
    "virtual_cameras/videos/cctv_test_02.mkv",
    "virtual_cameras/videos/cctv_test_03.mkv",
    "virtual_cameras/videos/cctv_test_04.mkv",
    "virtual_cameras/videos/cctv_test_05.mkv",
    "virtual_cameras/videos/cctv_test_06.mkv",
    "virtual_cameras/videos/new2.mkv",
    "virtual_cameras/videos/new3.mkv",
]

DEFAULT_VIDEO_DIRS = [
    "virtual_cameras/downloaded_samples",
]

# نواحی ایستا/پوستر دیوار که نباید وارد دیتاست شوند: (x1_norm, y1_norm, x2_norm, y2_norm)
VIDEO_EXCLUDED_NORM_BOXES = {
    # ۴ (تا ۵) پوستر تصویر کودکان روی دیوار بالایی cctv_test_05.mkv
    "cctv_test_05.mkv": [(0.25, 0.0, 0.98, 0.24)],
}

ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def align_face_5pt(frame_bgr: np.ndarray, landmarks: np.ndarray, face_size: int = 112) -> Optional[np.ndarray]:
    if landmarks is None or len(landmarks) != 5:
        return None
    src = np.asarray(landmarks, dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(
        frame_bgr,
        M,
        (face_size, face_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def create_retinaface_anchors(width: int, height: int) -> np.ndarray:
    anchors = []
    steps = [8, 16, 32]
    min_sizes = [[16, 32], [64, 128], [256, 512]]
    for step, sizes in zip(steps, min_sizes):
        f_h = int(np.ceil(height / step))
        f_w = int(np.ceil(width / step))
        for i in range(f_h):
            for j in range(f_w):
                for s in sizes:
                    anchors.append([
                        (j + 0.5) * step / width,
                        (i + 0.5) * step / height,
                        s / width,
                        s / height,
                    ])
    return np.asarray(anchors, dtype=np.float32)


class TRTEngineRunner:
    """اجرای فوق‌سریع TensorRT Engine با بافرهای CUDA متعلق به PyTorch (بدون نیاز به pycuda)."""

    def __init__(self, engine_path: str):
        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.current_stream()
        self.io_names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.input_names = [n for n in self.io_names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.output_names = [n for n in self.io_names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.buffers: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _trt_to_torch_dtype(dt):
        if dt == trt.DataType.HALF:
            return torch.float16
        if dt == trt.DataType.INT32:
            return torch.int32
        return torch.float32

    def run(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        for name, tensor in inputs.items():
            t_contig = tensor.contiguous()
            self.context.set_input_shape(name, tuple(t_contig.shape))
            self.context.set_tensor_address(name, int(t_contig.data_ptr()))
            self.buffers[name] = t_contig

        outputs: Dict[str, torch.Tensor] = {}
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = self._trt_to_torch_dtype(self.engine.get_tensor_dtype(name))
            buf = self.buffers.get(name)
            if buf is None or tuple(buf.shape) != shape or buf.dtype != dtype:
                buf = torch.empty(shape, dtype=dtype, device="cuda")
                self.buffers[name] = buf
            self.context.set_tensor_address(name, int(buf.data_ptr()))
            outputs[name] = buf

        self.context.execute_async_v3(int(self.stream.cuda_stream))
        self.stream.synchronize()
        return outputs


class TRTRetinaFace:
    """دیتکتور RetinaFace مبتنی بر TensorRT مطابق config_pgie.txt پروژه (پشتیبانی از 720p و 1080p)."""

    def __init__(self, engine_path: str, det_w: int = 1280, det_h: int = 720):
        self.det_w = int(det_w)
        self.det_h = int(det_h)
        self.runner = TRTEngineRunner(engine_path)
        self.input_name = self.runner.input_names[0]
        self.anchors = create_retinaface_anchors(self.det_w, self.det_h)
        self.mean_bgr = torch.tensor([104.0, 117.0, 123.0], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    def detect_all(
        self,
        image_bgr: np.ndarray,
        conf_thresh: float = 0.40,
        nms_thresh: float = 0.35,
        min_face_px: float = 20.0,
    ) -> List[Dict[str, object]]:
        if image_bgr is None or image_bgr.size == 0:
            return []

        orig_h, orig_w = image_bgr.shape[:2]
        if orig_w != self.det_w or orig_h != self.det_h:
            inp_img = cv2.resize(image_bgr, (self.det_w, self.det_h), interpolation=cv2.INTER_LINEAR)
        else:
            inp_img = image_bgr

        # model-color-format=1 (BGR), net-scale-factor=1.0, offsets=104;117;123
        t = torch.from_numpy(inp_img).to(device="cuda", dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        t = t - self.mean_bgr

        outs = self.runner.run({self.input_name: t})
        loc = outs["loc"][0].float().cpu().numpy()
        conf = outs["conf"][0].float().cpu().numpy()
        landmarks = outs["landmarks"][0].float().cpu().numpy()

        scores = conf[:, 1]
        valid = np.flatnonzero(scores > conf_thresh)
        if len(valid) == 0:
            return []

        prior = self.anchors[valid]
        loc_v = loc[valid]
        lm_v = landmarks[valid]
        score_v = scores[valid]

        cx = prior[:, 0] + loc_v[:, 0] * 0.1 * prior[:, 2]
        cy = prior[:, 1] + loc_v[:, 1] * 0.1 * prior[:, 3]
        sw = prior[:, 2] * np.exp(np.clip(loc_v[:, 2] * 0.2, -50, 50))
        sh = prior[:, 3] * np.exp(np.clip(loc_v[:, 3] * 0.2, -50, 50))

        boxes_xyxy = np.column_stack((
            (cx - sw / 2) * self.det_w,
            (cy - sh / 2) * self.det_h,
            (cx + sw / 2) * self.det_w,
            (cy + sh / 2) * self.det_h,
        )).astype(np.float32)

        boxes_xywh_nms = np.column_stack((
            boxes_xyxy[:, 0],
            boxes_xyxy[:, 1],
            boxes_xyxy[:, 2] - boxes_xyxy[:, 0],
            boxes_xyxy[:, 3] - boxes_xyxy[:, 1],
        )).tolist()
        keep = cv2.dnn.NMSBoxes(boxes_xywh_nms, score_v.tolist(), conf_thresh, nms_thresh)
        if len(keep) == 0:
            return []
        keep_indices = np.asarray(keep).reshape(-1).tolist()

        sx = orig_w / self.det_w
        sy = orig_h / self.det_h
        dets = []
        for idx in keep_indices:
            bx1 = float(boxes_xyxy[idx, 0] * sx)
            by1 = float(boxes_xyxy[idx, 1] * sy)
            bx2 = float(boxes_xyxy[idx, 2] * sx)
            by2 = float(boxes_xyxy[idx, 3] * sy)
            bw = bx2 - bx1
            bh = by2 - by1
            if min(bw, bh) < min_face_px:
                continue

            lm = np.empty((5, 2), dtype=np.float32)
            for p_idx in range(5):
                lx = (prior[idx, 0] + lm_v[idx, p_idx * 2] * 0.1 * prior[idx, 2]) * self.det_w
                ly = (prior[idx, 1] + lm_v[idx, p_idx * 2 + 1] * 0.1 * prior[idx, 3]) * self.det_h
                lm[p_idx, 0] = lx * sx
                lm[p_idx, 1] = ly * sy

            dets.append({
                "box": (bx1, by1, bw, bh),
                "conf": float(score_v[idx]),
                "lmk": lm,
            })
        return dets


class TRTArcFace:
    """استخراج‌گر امبدینگ ۵۱۲ بعدی r18_glint360k با TensorRT مطابق cuda_align.cu."""

    def __init__(self, engine_path: str):
        self.runner = TRTEngineRunner(engine_path)
        self.input_name = self.runner.input_names[0]
        self.output_name = self.runner.output_names[0]

    def get_embedding(self, aligned_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).to(device="cuda", dtype=torch.float32)
        t = ((t - 127.5) * 0.0078125).permute(2, 0, 1).unsqueeze(0)
        outs = self.runner.run({self.input_name: t})
        emb = outs[self.output_name][0].float().cpu().numpy()
        norm = float(np.linalg.norm(emb))
        return emb / norm if norm > 1e-6 else emb

    def get_embeddings_batch(self, aligned_bgr_list: List[np.ndarray]) -> np.ndarray:
        if not aligned_bgr_list:
            return np.zeros((0, 512), dtype=np.float32)
        rgbs = np.stack([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in aligned_bgr_list], axis=0)
        t = torch.from_numpy(rgbs).to(device="cuda", dtype=torch.float32)
        t = ((t - 127.5) * 0.0078125).permute(0, 3, 1, 2)
        outs = self.runner.run({self.input_name: t})
        embs = outs[self.output_name].float().cpu().numpy()
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        return embs / np.maximum(norms, 1e-6)


class ONNXMultiFaceRetinaFace:
    """نسخه پشتیبان ONNX در صورت نبود TensorRT/GPU."""

    def __init__(self, onnx_path: str):
        from build_gallery_v4_optimized import FastRetinaFace, DETECT_HEIGHT, DETECT_WIDTH

        self._base = FastRetinaFace(onnx_path)
        self.det_w = DETECT_WIDTH
        self.det_h = DETECT_HEIGHT

    def detect_all(
        self,
        image_bgr: np.ndarray,
        conf_thresh: float = 0.40,
        nms_thresh: float = 0.35,
        min_face_px: float = 20.0,
    ) -> List[Dict[str, object]]:
        if image_bgr is None or image_bgr.size == 0:
            return []

        orig_h, orig_w = image_bgr.shape[:2]
        scale = min(self.det_w / orig_w, self.det_h / orig_h)
        rw, rh = int(round(orig_w * scale)), int(round(orig_h * scale))
        resized = cv2.resize(image_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)

        canvas = np.empty((self.det_h, self.det_w, 3), dtype=np.uint8)
        canvas[:] = (104, 117, 123)
        pl = (self.det_w - rw) // 2
        pt = (self.det_h - rh) // 2
        canvas[pt:pt + rh, pl:pl + rw] = resized

        tensor = canvas.astype(np.float32) - np.array([104.0, 117.0, 123.0], dtype=np.float32)
        tensor = np.expand_dims(np.transpose(tensor, (2, 0, 1)), axis=0)

        outputs = self._base.session.run(None, {self._base.input_name: tensor})
        loc = conf = landmarks = None
        for output in outputs:
            if output.ndim == 3 and output.shape[-1] == 4:
                loc = output[0]
            elif output.ndim == 3 and output.shape[-1] == 2:
                conf = output[0]
            elif output.ndim == 3 and output.shape[-1] == 10:
                landmarks = output[0]

        scores = conf[:, 1]
        valid = np.flatnonzero(scores > conf_thresh)
        if len(valid) == 0:
            return []

        prior = self._base.anchors[valid]
        loc_v = loc[valid]
        lm_v = landmarks[valid]
        score_v = scores[valid]

        cx = prior[:, 0] + loc_v[:, 0] * 0.1 * prior[:, 2]
        cy = prior[:, 1] + loc_v[:, 1] * 0.1 * prior[:, 3]
        sw = prior[:, 2] * np.exp(np.clip(loc_v[:, 2] * 0.2, -50, 50))
        sh = prior[:, 3] * np.exp(np.clip(loc_v[:, 3] * 0.2, -50, 50))

        boxes_xyxy = np.column_stack((
            (cx - sw / 2) * self.det_w,
            (cy - sh / 2) * self.det_h,
            (cx + sw / 2) * self.det_w,
            (cy + sh / 2) * self.det_h,
        )).astype(np.float32)

        boxes_xywh_nms = np.column_stack((
            boxes_xyxy[:, 0],
            boxes_xyxy[:, 1],
            boxes_xyxy[:, 2] - boxes_xyxy[:, 0],
            boxes_xyxy[:, 3] - boxes_xyxy[:, 1],
        )).tolist()
        keep = cv2.dnn.NMSBoxes(boxes_xywh_nms, score_v.tolist(), conf_thresh, nms_thresh)
        if len(keep) == 0:
            return []
        keep_indices = np.asarray(keep).reshape(-1).tolist()

        sx = rw / orig_w
        sy = rh / orig_h
        dets = []
        for idx in keep_indices:
            bx1 = float((boxes_xyxy[idx, 0] - pl) / sx)
            by1 = float((boxes_xyxy[idx, 1] - pt) / sy)
            bx2 = float((boxes_xyxy[idx, 2] - pl) / sx)
            by2 = float((boxes_xyxy[idx, 3] - pt) / sy)
            bw = bx2 - bx1
            bh = by2 - by1
            if min(bw, bh) < min_face_px:
                continue

            lm = np.empty((5, 2), dtype=np.float32)
            for p_idx in range(5):
                lx = (prior[idx, 0] + lm_v[idx, p_idx * 2] * 0.1 * prior[idx, 2]) * self.det_w
                ly = (prior[idx, 1] + lm_v[idx, p_idx * 2 + 1] * 0.1 * prior[idx, 3]) * self.det_h
                lm[p_idx, 0] = (lx - pl) / sx
                lm[p_idx, 1] = (ly - pt) / sy

            dets.append({
                "box": (bx1, by1, bw, bh),
                "conf": float(score_v[idx]),
                "lmk": lm,
            })
        return dets


def iou_xywh(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax1 + aw, bx1 + bw)
    iy2 = min(ay1 + ah, by1 + bh)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1e-6, union)


class SimpleFaceTracker:
    """ترکر سبک IoU + فاصله مرکز برای اتصال دنباله فریم‌های هر فرد در ویدیو."""

    def __init__(self, max_miss: int = 2, min_iou: float = 0.22):
        self.next_id = 1
        self.max_miss = max_miss
        self.min_iou = min_iou
        self.active: Dict[int, Dict[str, object]] = {}
        self.finished: List[Dict[str, object]] = []

    def update(self, detections: List[Dict[str, object]]) -> List[Tuple[int, Dict[str, object]]]:
        matched_pairs: List[Tuple[int, Dict[str, object]]] = []
        used_tids = set()
        used_dids = set()

        candidates = []
        for tid, trk in self.active.items():
            last_box = trk["last_box"]
            cx_t = last_box[0] + 0.5 * last_box[2]
            cy_t = last_box[1] + 0.5 * last_box[3]
            max_d = max(last_box[2], last_box[3]) * 2.3
            for did, det in enumerate(detections):
                box = det["box"]
                iou = iou_xywh(last_box, box)
                cx_d = box[0] + 0.5 * box[2]
                cy_d = box[1] + 0.5 * box[3]
                dist = float(np.hypot(cx_d - cx_t, cy_d - cy_t))
                if iou >= self.min_iou or dist <= max_d:
                    score = iou - 0.15 * (dist / max(10.0, max_d))
                    candidates.append((score, tid, did))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for _score, tid, did in candidates:
            if tid in used_tids or did in used_dids:
                continue
            used_tids.add(tid)
            used_dids.add(did)
            det = detections[did]
            self.active[tid]["last_box"] = det["box"]
            self.active[tid]["miss"] = 0
            self.active[tid]["frames"].append(det)
            matched_pairs.append((tid, det))

        # Increase miss count on unmatched tracks and retire stale ones
        stale = []
        for tid, trk in self.active.items():
            if tid not in used_tids:
                trk["miss"] += 1
                if trk["miss"] > self.max_miss:
                    stale.append(tid)
        for tid in stale:
            self.finished.append(self.active.pop(tid))

        # Spawn tracks for unmatched detections
        for did, det in enumerate(detections):
            if did not in used_dids:
                tid = self.next_id
                self.next_id += 1
                self.active[tid] = {
                    "tid": tid,
                    "last_box": det["box"],
                    "miss": 0,
                    "frames": [det],
                }
                matched_pairs.append((tid, det))

        return matched_pairs

    def flush_all(self) -> List[Dict[str, object]]:
        all_tracks = list(self.finished) + list(self.active.values())
        self.finished.clear()
        self.active.clear()
        return all_tracks


def compute_robust_centroid(vecs: List[np.ndarray]) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-6)
    if len(arr) <= 2:
        c = np.mean(arr, axis=0)
        return c / max(1e-6, float(np.linalg.norm(c)))
    med = np.median(arr, axis=0)
    med = med / max(1e-6, float(np.linalg.norm(med)))
    sims = np.dot(arr, med)
    keep = arr[sims >= np.percentile(sims, 25)]
    c = np.mean(keep if len(keep) > 0 else arr, axis=0)
    return c / max(1e-6, float(np.linalg.norm(c)))


def load_gallery_index(
    gallery_index: str = "",
    gallery_meta: str = "",
) -> Tuple[faiss.Index, List[str], List[str], Dict[str, List[int]]]:
    rl_dir = Path(__file__).resolve().parent
    idx_candidates = [
        Path(gallery_index) if gallery_index else None,
        rl_dir / "data" / "face_index.bin",
        FACE_TRACKING_DIR / "face_index.bin",
    ]
    meta_candidates = [
        Path(gallery_meta) if gallery_meta else None,
        rl_dir / "data" / "face_meta.json",
        FACE_TRACKING_DIR / "face_meta.json",
    ]
    idx_path = next((p for p in idx_candidates if p is not None and p.is_file()), None)
    meta_path = next((p for p in meta_candidates if p is not None and p.is_file()), None)
    if idx_path is None or meta_path is None:
        raise FileNotFoundError(
            "Gallery FAISS index/meta not found. Pass --gallery-index and --gallery-meta "
            "or place face_index.bin & face_meta.json under data/ or face_tracking/."
        )
    index = faiss.read_index(str(idx_path))
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = [str(m).strip() for m in json.load(f)]

    unique_tokens = sorted(set(meta))
    token_to_indices: Dict[str, List[int]] = {t: [] for t in unique_tokens}
    for i, tok in enumerate(meta[:index.ntotal]):
        token_to_indices[tok].append(i)
    return index, meta, unique_tokens, token_to_indices


def extract_padded_face_jpg(frame_bgr: np.ndarray, box_xywh: Tuple[float, float, float, float], out_size: int = 144) -> Optional[bytes]:
    """برش کادر استاندارد چهره با حاشیه ۲۵٪ برای بازبینی چشمی گالری مجازی."""
    fh, fw = frame_bgr.shape[:2]
    x, y, bw, bh = [float(v) for v in box_xywh]
    pad_x = 0.25 * bw
    pad_y = 0.28 * bh
    x1 = max(0, int(round(x - pad_x)))
    y1 = max(0, int(round(y - pad_y)))
    x2 = min(fw, int(round(x + bw + pad_x)))
    y2 = min(fh, int(round(y + bh + pad_y)))
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    crop = cv2.resize(frame_bgr[y1:y2, x1:x2], (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes() if ok else None


def is_gallery_grade_frame(aux: Dict[str, float], feat_vec: np.ndarray, det_conf: float, det_h: int = 720) -> bool:
    """فیلتر بسیار سخت‌گیرانه کیفیت گالری پرسنلی: فقط صورت‌های کاملاً واضح، بزرگ، شارپ، تمام‌رخ و بدون تاری برای VIRTUAL_ID."""
    min_dim_req = 44.0 * (float(det_h) / 720.0)
    roll_ratio = float(feat_vec[5])
    pitch_proxy = float(feat_vec[7])
    luma_mean = float(feat_vec[11])
    return (
        aux["min_dim"] >= min_dim_req
        and aux["yaw_sym"] >= 0.78
        and roll_ratio <= 0.18
        and 0.32 <= pitch_proxy <= 0.75
        and det_conf >= 0.93
        and aux["blur_lap"] >= 180.0
        and aux["heuristic_q"] >= 74.0
        and 0.16 <= luma_mean <= 0.85
    )


def render_virtual_gallery_grids(
    gallery_records: List[Dict[str, object]],
    out_dir: Path,
    rows_per_page: int = 18,
    max_cols: int = 4,
    cell_size: int = 136,
) -> List[Path]:
    """رسم صفحات شبکه‌ای خوانا از چهره‌های ثبت‌نام‌شده در گالری مجازی برای تایید چشمی کاربر."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_p in out_dir.glob("virtual_gallery_grid*.jpg"):
        old_p.unlink()

    if not gallery_records:
        return []

    label_w = 290
    pad = 10
    row_h = cell_size + 28
    canvas_w = label_w + max_cols * (cell_size + pad) + pad
    saved_paths: List[Path] = []

    num_pages = (len(gallery_records) + rows_per_page - 1) // rows_per_page
    for p_idx in range(num_pages):
        chunk = gallery_records[p_idx * rows_per_page:(p_idx + 1) * rows_per_page]
        header_h = 44
        canvas_h = header_h + len(chunk) * row_h + pad
        canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

        title = f"Virtual Gallery Audit (Page {p_idx + 1}/{num_pages}) - Total IDs: {len(gallery_records)}"
        cv2.putText(canvas, title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (230, 240, 255), 2, cv2.LINE_AA)

        for r_i, rec in enumerate(chunk):
            y0 = header_h + r_i * row_h
            bg_col = (34, 38, 46) if (r_i % 2 == 0) else (28, 31, 38)
            cv2.rectangle(canvas, (6, y0), (canvas_w - 6, y0 + row_h - 4), bg_col, -1)

            v_tok = rec["token"]
            cams_str = ",".join(str(c) for c in rec["cams"])
            cv2.putText(canvas, f"{v_tok}", (14, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (110, 240, 170), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"tracks: {rec['num_tracks']} (eval: {rec['num_eval_eps']})", (14, y0 + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 215, 225), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"cams: [{cams_str}] | sims>={rec['min_cluster_sim']:.2f}", (14, y0 + 86), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (170, 190, 220), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"imgs: {len(rec['photos'])}", (14, y0 + 110), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 220, 180), 1, cv2.LINE_AA)

            for c_i, ph in enumerate(rec["photos"][:max_cols]):
                x0 = label_w + c_i * (cell_size + pad)
                img = cv2.imread(str(ph["path"]))
                if img is not None:
                    thumb = cv2.resize(img, (cell_size, cell_size), interpolation=cv2.INTER_LINEAR)
                    canvas[y0 + 4:y0 + 4 + cell_size, x0:x0 + cell_size] = thumb
                cap_txt = f"q{ph['q']:.0f} px{ph['dim']:.0f} y{ph['yaw']:.2f} b{ph['blur']:.0f}"
                cv2.putText(canvas, cap_txt, (x0, y0 + cell_size + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (220, 220, 220), 1, cv2.LINE_AA)

        out_p = out_dir / f"virtual_gallery_grid_p{p_idx + 1}.jpg"
        cv2.imwrite(str(out_p), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        saved_paths.append(out_p)

    return saved_paths


def is_dynamic_window(
    boxes: np.ndarray,
    min_dims: np.ndarray,
    yaw_syms: np.ndarray,
    heur_qs: np.ndarray,
) -> Tuple[bool, float]:
    """تشخیص عبور پویا با الزام حداقل جابه‌جایی مکانی (حذف کامل پوسترهای ثابت و لرزش‌های درجا)."""
    cx = boxes[:, 0] + 0.5 * boxes[:, 2]
    cy = boxes[:, 1] + 0.5 * boxes[:, 3]
    mean_dim = max(20.0, float(np.mean(min_dims)))
    span_disp = float(np.hypot(float(np.ptp(cx)), float(np.ptp(cy))) / mean_dim)
    dim_range = float(np.ptp(min_dims))
    yaw_range = float(np.ptp(yaw_syms))
    q_std = float(np.std(heur_qs))

    dynamic_score = span_disp + 0.08 * dim_range + 2.0 * yaw_range + 0.08 * q_std
    # پوستر ثابت روی دیوار حتی با لرزش لندمارک، جابه‌جایی مرکز ناچیزی دارد
    is_dyn = (span_disp >= 0.38) or (dim_range >= 9.0 and span_disp >= 0.18)
    return is_dyn, dynamic_score


def resize_frame_for_detector(frame: np.ndarray, det_w: int, det_h: int) -> np.ndarray:
    """تغییر اندازه هوشمند فریم به پروفیل دیتکتور با حفظ نسبت تصویر در ویدیوهای عمودی/غیراستاندارد."""
    fh, fw = frame.shape[:2]
    if fw == det_w and fh == det_h:
        return frame
    src_ar = float(fw) / max(1.0, float(fh))
    dst_ar = float(det_w) / max(1.0, float(det_h))
    if abs(src_ar - dst_ar) <= 0.15 * dst_ar:
        return cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
    scale = min(float(det_w) / float(fw), float(det_h) / float(fh))
    nw = max(2, int(round(fw * scale)))
    nh = max(2, int(round(fh * scale)))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((det_h, det_w, 3), dtype=frame.dtype)
    ox = (det_w - nw) // 2
    oy = (det_h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def is_excluded_region_box(video_name: str, box_xywh: Tuple[float, float, float, float], frame_w: int, frame_h: int) -> bool:
    """حذف کادرهای واقع در نواحی ممنوعه (مانند ۴ پوستر کودکان روی دیوار بالایی cctv_test_05.mkv)."""
    regions = VIDEO_EXCLUDED_NORM_BOXES.get(video_name)
    if not regions:
        return False
    bx, by, bw, bh = box_xywh
    cx_n = (bx + 0.5 * bw) / max(1.0, float(frame_w))
    cy_n = (by + 0.5 * bh) / max(1.0, float(frame_h))
    for rx1, ry1, rx2, ry2 in regions:
        if rx1 <= cx_n <= rx2 and ry1 <= cy_n <= ry2:
            return True
    return False


def process_video(
    video_path: Path,
    cam_index: int,
    detector,
    recognizer,
    gallery_index: faiss.Index,
    gallery_meta: List[str],
    token_to_indices: Dict[str, List[int]],
    det_w: int = 1280,
    det_h: int = 720,
    stride: int = 2,
    max_frames: int = 0,
    min_track_len: int = 4,
    max_ep_len: int = 70,
    max_windows_per_track: int = 3,
    filter_static: bool = True,
    known_thresh: float = 0.46,
) -> Tuple[List[Dict[str, object]], int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    target_frames = min(total_video_frames, max_frames) if max_frames > 0 else total_video_frames

    tracker = SimpleFaceTracker(max_miss=2, min_iou=0.22)
    frame_idx = 0
    excluded_poster_dets = 0

    # Precompute normalized gallery vectors and per-token negative masks once per video
    ntotal = gallery_index.ntotal
    gallery_vecs = np.asarray([gallery_index.reconstruct(i) for i in range(ntotal)], dtype=np.float32)
    g_norms = np.linalg.norm(gallery_vecs, axis=1, keepdims=True)
    gallery_vecs = gallery_vecs / np.maximum(g_norms, 1e-6)
    real_other_mask_by_tok = {
        tok: np.array([m != tok for m in gallery_meta], dtype=bool)
        for tok in set(gallery_meta)
    }

    min_face_scaled = 20.0 * (det_h / 720.0)
    pbar = tqdm(total=target_frames, desc=f"[Cam {cam_index}] {video_path.name}", unit="frm")
    while True:
        if max_frames > 0 and frame_idx >= max_frames:
            break

        if frame_idx % stride != 0:
            if not cap.grab():
                break
            frame_idx += 1
            pbar.update(1)
            continue

        ret, frame = cap.read()
        if not ret:
            break

        frame = resize_frame_for_detector(frame, det_w, det_h)

        dets = detector.detect_all(frame, conf_thresh=0.40, nms_thresh=0.35, min_face_px=min_face_scaled)
        kept_dets = []
        aligned_list = []
        for d in dets:
            if is_excluded_region_box(video_path.name, d["box"], det_w, det_h):
                excluded_poster_dets += 1
                continue
            aligned = align_face_5pt(frame, d["lmk"])
            if aligned is not None:
                kept_dets.append(d)
                aligned_list.append(aligned)

        valid_dets = []
        if aligned_list:
            if hasattr(recognizer, "get_embeddings_batch"):
                embs = recognizer.get_embeddings_batch(aligned_list)
            else:
                embs = np.stack([recognizer.get_embedding(a) for a in aligned_list], axis=0)

            for d, emb in zip(kept_dets, embs):
                feat_vec, aux = extract_static_face_features(frame, d["box"], d["lmk"], d["conf"])

                all_sims = np.dot(gallery_vecs, emb)
                best_idx = int(np.argmax(all_sims))
                top1_tok = gallery_meta[best_idx]
                top1_sim = float(all_sims[best_idx])
                om_real = real_other_mask_by_tok[top1_tok]
                top2_sim_real = float(np.max(all_sims[om_real])) if np.any(om_real) else 0.0

                bx, by, bw, bh = d["box"]
                box_norm = np.array([
                    (bx + 0.5 * bw) / float(det_w),
                    (by + 0.5 * bh) / float(det_h),
                    bw / float(det_w),
                    bh / float(det_h),
                ], dtype=np.float32)

                is_ggrade = is_gallery_grade_frame(aux, feat_vec, d["conf"], det_h=det_h)
                crop_jpg = extract_padded_face_jpg(frame, d["box"]) if is_ggrade else None

                valid_dets.append({
                    "frame_idx": frame_idx,
                    "box": d["box"],
                    "box_norm": box_norm,
                    "feat": feat_vec,
                    "heuristic_q": aux["heuristic_q"],
                    "min_dim": aux["min_dim"],
                    "yaw_sym": aux["yaw_sym"],
                    "blur_lap": aux["blur_lap"],
                    "det_conf": d["conf"],
                    "emb": emb,
                    "top1_tok": top1_tok,
                    "top1_sim": top1_sim,
                    "top2_sim_real": top2_sim_real,
                    "is_gallery_grade": bool(is_ggrade and crop_jpg is not None),
                    "crop_jpg": crop_jpg,
                })

        tracker.update(valid_dets)
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    if excluded_poster_dets > 0:
        print(f"      🧹 Filtered {excluded_poster_dets} wall-poster detections in {video_path.name}")

    raw_tracks = tracker.flush_all()
    episodes: List[Dict[str, object]] = []
    dropped_static_windows = 0

    for trk_idx, trk in enumerate(raw_tracks):
        frames = trk["frames"]
        if len(frames) < min_track_len:
            continue

        # حذف کامل ترک‌های ایستا و طولانی پس‌زمینه (حتی اگر جابه‌جایی نداشته و لرزش لندمارک داشته باشند)
        if filter_static and len(frames) >= 16:
            trk_boxes = np.array([f["box"] for f in frames], dtype=np.float32)
            trk_dims = np.array([f["min_dim"] for f in frames], dtype=np.float32)
            trk_cx = trk_boxes[:, 0] + 0.5 * trk_boxes[:, 2]
            trk_cy = trk_boxes[:, 1] + 0.5 * trk_boxes[:, 3]
            trk_span = float(np.hypot(float(np.ptp(trk_cx)), float(np.ptp(trk_cy))) / max(20.0, float(np.mean(trk_dims))))
            if trk_span < 0.25:
                dropped_static_windows += 1
                continue

        # Real-gallery consensus Oracle over the raw track (using strong quality rank + confident high-margin hits)
        quality_rank = sorted(
            range(len(frames)),
            key=lambda i: (
                max(0.1, frames[i]["det_conf"])
                * (0.4 + 0.6 * frames[i]["yaw_sym"])
                * min(1.5, np.log1p(frames[i]["blur_lap"]) / np.log1p(150.0))
                * min(1.3, frames[i]["min_dim"] / (36.0 * det_h / 720.0))
            ),
            reverse=True,
        )
        top_k_global = quality_rank[:min(8, len(frames))]

        votes: Dict[str, List[float]] = {}
        voted_idxs = set()
        for idx in top_k_global:
            sim = frames[idx]["top1_sim"]
            tok = frames[idx]["top1_tok"]
            if sim >= known_thresh:
                votes.setdefault(tok, []).append(sim)
                voted_idxs.add(idx)

        # همچنین هر فریم با اطمینان و حاشیه بالا در طول ترک را در رأی‌گیری لحاظ کن
        for idx, fr in enumerate(frames):
            if idx in voted_idxs:
                continue
            sim = fr["top1_sim"]
            margin = sim - fr["top2_sim_real"]
            if sim >= known_thresh and margin >= 0.08 and fr["det_conf"] >= 0.65:
                votes.setdefault(fr["top1_tok"], []).append(sim)

        trk_centroid = compute_robust_centroid([frames[i]["emb"] for i in top_k_global])
        c_sims = np.dot(gallery_vecs, trk_centroid)
        c_best = int(np.argmax(c_sims))
        c_tok = gallery_meta[c_best]
        c_sim = float(c_sims[c_best])

        gt_token: Optional[str] = None
        if votes:
            best_tok, best_sims = max(votes.items(), key=lambda kv: (len(kv[1]), float(np.mean(kv[1]))))
            if (len(best_sims) >= 2 and float(np.mean(best_sims)) >= known_thresh) or (
                len(best_sims) >= 1 and c_tok == best_tok and c_sim >= 0.47
            ):
                gt_token = best_tok

        raw_track_uid = f"cam{cam_index}_trk{trk_idx}"
        win_len = max(min_track_len, max_ep_len) if max_ep_len > 0 else len(frames)

        candidate_windows = []
        for w_start in range(0, len(frames), win_len):
            sub = frames[w_start:w_start + win_len]
            if len(sub) < min_track_len:
                continue

            boxes = np.array([f["box"] for f in sub], dtype=np.float32)
            box_norms = np.stack([f["box_norm"] for f in sub], axis=0).astype(np.float32)
            heur_qs = np.array([f["heuristic_q"] for f in sub], dtype=np.float32)
            min_dims = np.array([f["min_dim"] for f in sub], dtype=np.float32)
            yaw_syms = np.array([f["yaw_sym"] for f in sub], dtype=np.float32)

            is_dyn, dyn_score = is_dynamic_window(boxes, min_dims, yaw_syms, heur_qs)
            if filter_static and not is_dyn:
                dropped_static_windows += 1
                continue

            w_rank = sorted(
                range(len(sub)),
                key=lambda i: (
                    max(0.1, sub[i]["det_conf"])
                    * (0.4 + 0.6 * sub[i]["yaw_sym"])
                    * min(1.5, np.log1p(sub[i]["blur_lap"]) / np.log1p(150.0))
                    * min(1.3, sub[i]["min_dim"] / (36.0 * det_h / 720.0))
                ),
                reverse=True,
            )
            w_top = w_rank[:min(5, len(sub))]
            centroid = compute_robust_centroid([sub[i]["emb"] for i in w_top])
            embs = np.stack([f["emb"] for f in sub], axis=0).astype(np.float16)

            # Collect strictly sharp frontal gallery-grade candidates in this window
            ggrade_items = []
            for li, f in enumerate(sub):
                if f.get("is_gallery_grade") and f.get("crop_jpg") is not None:
                    ggrade_score = f["heuristic_q"] * (0.5 + 0.5 * f["yaw_sym"]) * min(1.8, np.log1p(f["blur_lap"]) / np.log1p(220.0))
                    ggrade_items.append({
                        "score": float(ggrade_score),
                        "local_idx": li,
                        "q": float(f["heuristic_q"]),
                        "dim": float(f["min_dim"]),
                        "yaw": float(f["yaw_sym"]),
                        "blur": float(f["blur_lap"]),
                        "jpg": f["crop_jpg"],
                    })
            ggrade_items.sort(key=lambda x: x["score"], reverse=True)

            candidate_windows.append({
                "cam_index": cam_index,
                "video_name": video_path.name,
                "raw_track_uid": raw_track_uid,
                "dyn_score": dyn_score,
                "is_real_known": 1 if gt_token is not None else 0,
                "is_known": 1 if gt_token is not None else 0,
                "gt_token": gt_token or "UNKNOWN",
                "feats": np.stack([f["feat"] for f in sub], axis=0).astype(np.float32),
                "box_norm": box_norms,
                "heuristic_q": heur_qs,
                "min_dim": min_dims,
                "yaw_sym": yaw_syms,
                "max_real_sim": float(max(f["top1_sim"] for f in sub)),
                "centroid": centroid,
                "embs_fp16": embs,
                "top_local_indices": w_top,
                "ggrade_items": ggrade_items[:6],
            })

        if max_windows_per_track > 0 and len(candidate_windows) > max_windows_per_track:
            candidate_windows.sort(key=lambda w: w["dyn_score"], reverse=True)
            candidate_windows = candidate_windows[:max_windows_per_track]

        episodes.extend(candidate_windows)

    return episodes, dropped_static_windows


def load_gallery_dir_embeddings(
    gallery_dir: Path,
    detector,
    recognizer,
    include_prefix: Optional[str] = None,
    exclude_prefix: Optional[str] = "VIRTUAL_",
) -> Tuple[np.ndarray, List[str]]:
    """استخراج بردارهای گالری مرجع (مانند پوشه تک‌عکسی galery) بدون تغییر در فایل‌های تولید."""
    vecs = []
    meta = []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    for pdir in sorted(gallery_dir.iterdir()):
        if not pdir.is_dir():
            continue
        tok = pdir.name
        if include_prefix and not tok.startswith(include_prefix):
            continue
        if exclude_prefix and tok.startswith(exclude_prefix):
            continue
        for img_p in sorted(pdir.iterdir()):
            if img_p.suffix.lower() not in exts:
                continue
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            dets = detector.detect_all(img, conf_thresh=0.35, min_face_px=20.0)
            if not dets:
                continue
            best_d = max(dets, key=lambda d: d["box"][2] * d["box"][3] * d["conf"])
            al = align_face_5pt(img, best_d["lmk"])
            if al is None:
                continue
            vecs.append(recognizer.get_embedding(al))
            meta.append(tok)
    if not vecs:
        raise RuntimeError(f"No valid gallery embeddings extracted from {gallery_dir}")
    arr = np.stack(vecs, axis=0).astype(np.float32)
    arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-6)
    return arr, meta


def build_pseudo_gallery_and_rescore(
    episodes: List[Dict[str, object]],
    real_gallery_index: faiss.Index,
    real_gallery_meta: List[str],
    eval_real_vecs: Optional[np.ndarray] = None,
    eval_real_meta: Optional[List[str]] = None,
    merge_virtual_map: Optional[Dict[str, str]] = None,
    cluster_thresh: float = 0.62,
    min_track_q: float = 58.0,
    min_enroll_photos: int = 3,
    max_virtual_ids: int = 80,
    known_thresh: float = 0.46,
    virtual_gallery_dir: Optional[Path] = None,
    unified_gallery_dir: Optional[Path] = None,
    grid_out_dir: Optional[Path] = None,
    save_index_prefix: Optional[Path] = None,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """
    افزودن افراد ناشناسِ پرتکرار و باکیفیت به گالری مجازی بدون هیچ‌گونه نشت داده (Zero-Leakage):
    امکان استفاده از گالری تک‌عکسی (galery) برای ارزیابی و ادغام کلاسترهای تاییدشده کاربر را دارد.
    """
    if eval_real_vecs is not None and eval_real_meta is not None:
        base_vecs_list = [eval_real_vecs.astype(np.float32)]
        base_meta = list(eval_real_meta)
        present_toks = set(base_meta)
        # اطمینان از حضور توکن‌های ثبت‌شده مستقیم در FAISS (مانند BLK-1024/1025) با ۱ بردار نماینده
        missing_toks = sorted(set(real_gallery_meta) - present_toks)
        if missing_toks:
            ntotal = real_gallery_index.ntotal
            full_vecs = np.asarray([real_gallery_index.reconstruct(i) for i in range(ntotal)], dtype=np.float32)
            full_vecs = full_vecs / np.maximum(np.linalg.norm(full_vecs, axis=1, keepdims=True), 1e-6)
            for mtok in missing_toks:
                midxs = [i for i, rm in enumerate(real_gallery_meta[:ntotal]) if rm == mtok]
                if midxs:
                    c_m = compute_robust_centroid([full_vecs[i] for i in midxs])
                    best_mi = max(midxs, key=lambda i: float(np.dot(full_vecs[i], c_m)))
                    base_vecs_list.append(full_vecs[best_mi:best_mi + 1])
                    base_meta.append(mtok)
        base_vecs = np.concatenate(base_vecs_list, axis=0)
    else:
        ntotal = real_gallery_index.ntotal
        base_vecs = np.asarray([real_gallery_index.reconstruct(i) for i in range(ntotal)], dtype=np.float32)
        base_meta = list(real_gallery_meta)
    base_vecs = base_vecs / np.maximum(np.linalg.norm(base_vecs, axis=1, keepdims=True), 1e-6)
    aug_vecs_list = [base_vecs]
    aug_meta = list(base_meta)

    merge_virtual_map = dict(merge_virtual_map or {})

    by_uid_all: Dict[str, List[int]] = {}
    for i, e in enumerate(episodes):
        if e["is_real_known"] == 0:
            by_uid_all.setdefault(e["raw_track_uid"], []).append(i)

    uid_records = []
    for uid, ep_list in by_uid_all.items():
        best_q = max(float(np.max(episodes[m]["heuristic_q"])) for m in ep_list)
        max_len = max(len(episodes[m]["heuristic_q"]) for m in ep_list)
        max_real_s = max(float(episodes[m]["max_real_sim"]) for m in ep_list)
        ggrade_all = []
        for m in ep_list:
            for item in episodes[m].get("ggrade_items", []):
                ggrade_all.append((m, item))
        ggrade_all.sort(key=lambda pair: pair[1]["score"], reverse=True)

        if best_q >= min_track_q and max_len >= 6 and max_real_s < 0.43:
            best_m = max(ep_list, key=lambda m: float(np.max(episodes[m]["heuristic_q"])))
            uid_records.append({
                "uid": uid,
                "cam_index": episodes[best_m]["cam_index"],
                "ep_list": ep_list,
                "best_q": best_q,
                "ggrade_count": len(ggrade_all),
                "ggrade_all": ggrade_all,
                "centroid": episodes[best_m]["centroid"].astype(np.float32),
            })

    # Greedy centroid clustering over distinct raw tracks
    clusters: List[Dict[str, object]] = []
    uid_records.sort(key=lambda r: (r["ggrade_count"] >= min_enroll_photos, r["best_q"]), reverse=True)
    for rec in uid_records:
        c_vec = rec["centroid"]
        best_cid = -1
        best_sim = cluster_thresh
        for cid, cl in enumerate(clusters):
            sim = float(np.dot(c_vec, cl["center"]))
            if sim >= best_sim:
                best_sim = sim
                best_cid = cid
        if best_cid >= 0:
            clusters[best_cid]["uids"].append(rec)
            clusters[best_cid]["sims"].append(best_sim)
            vecs = [r["centroid"] for r in clusters[best_cid]["uids"]]
            new_c = np.mean(vecs, axis=0)
            clusters[best_cid]["center"] = new_c / max(1e-6, float(np.linalg.norm(new_c)))
        else:
            clusters.append({"center": c_vec.copy(), "uids": [rec], "sims": [1.0]})

    # Keep only multi-track clusters that ALSO have a crisp gallery-grade enrollment track
    eligible_clusters = []
    for cl in clusters:
        if len(cl["uids"]) < 2:
            continue
        has_clean_enroll = any(r["ggrade_count"] >= min_enroll_photos for r in cl["uids"])
        if has_clean_enroll:
            eligible_clusters.append(cl)

    eligible_clusters.sort(key=lambda cl: (len(cl["uids"]), max(r["best_q"] for r in cl["uids"])), reverse=True)

    # ادغام خودکار کلاسترهای بسیار شبیه (>= 0.68) که متعلق به یک نفر هستند
    merged_clusters: List[Dict[str, object]] = []
    for cl in eligible_clusters:
        placed = False
        for mcl in merged_clusters:
            if float(np.dot(cl["center"], mcl["center"])) >= 0.68:
                mcl["uids"].extend(cl["uids"])
                mcl["sims"].extend(cl["sims"])
                vecs = [r["centroid"] for r in mcl["uids"]]
                new_c = np.mean(vecs, axis=0)
                mcl["center"] = new_c / max(1e-6, float(np.linalg.norm(new_c)))
                placed = True
                break
        if not placed:
            merged_clusters.append({"center": cl["center"].copy(), "uids": list(cl["uids"]), "sims": list(cl["sims"])})
    eligible_clusters = merged_clusters
    eligible_clusters.sort(key=lambda cl: (len(cl["uids"]), max(r["best_q"] for r in cl["uids"])), reverse=True)

    # First group clusters using user-confirmed merges (e.g. VIRTUAL_013 -> VIRTUAL_012)
    selected_clusters = eligible_clusters[:max_virtual_ids]
    grouped_by_target: Dict[str, List[Dict[str, object]]] = {}
    ordered_targets: List[str] = []
    for idx_c, cl in enumerate(selected_clusters, start=1):
        raw_tok = f"VIRTUAL_{idx_c:03d}"
        target_tok = merge_virtual_map.get(raw_tok, raw_tok)
        if target_tok not in grouped_by_target:
            grouped_by_target[target_tok] = []
            ordered_targets.append(target_tok)
        grouped_by_target[target_tok].append(cl)

    if virtual_gallery_dir is not None and max_virtual_ids > 0:
        if virtual_gallery_dir.exists():
            shutil.rmtree(virtual_gallery_dir)
        virtual_gallery_dir.mkdir(parents=True, exist_ok=True)
    if unified_gallery_dir is not None and max_virtual_ids > 0:
        unified_gallery_dir.mkdir(parents=True, exist_ok=True)
        for old_v in unified_gallery_dir.glob("VIRTUAL_*"):
            shutil.rmtree(old_v)

    excluded_raw_uids = set()
    virtual_id_count = 0
    virtual_ep_assigned = 0
    saved_gallery_records: List[Dict[str, object]] = []

    for target_tok in ordered_targets:
        primary_cl = grouped_by_target[target_tok][0]
        merged_extra_cls = grouped_by_target[target_tok][1:]

        enroll_candidates = [r for r in primary_cl["uids"] if r["ggrade_count"] >= min_enroll_photos]
        enroll_candidates.sort(key=lambda r: (min(4, r["ggrade_count"]), r["ggrade_all"][0][1]["score"]), reverse=True)
        enroll_rec = enroll_candidates[0]
        enroll_uid = enroll_rec["uid"]

        chosen_pairs = enroll_rec["ggrade_all"][:3]
        enroll_vecs = []
        photo_meta = []
        virtual_id_count += 1
        v_tok = f"VIRTUAL_{virtual_id_count:03d}"

        if virtual_gallery_dir is not None:
            person_dir = virtual_gallery_dir / v_tok
            person_dir.mkdir(parents=True, exist_ok=True)
        if unified_gallery_dir is not None:
            uni_dir = unified_gallery_dir / v_tok
            uni_dir.mkdir(parents=True, exist_ok=True)

        for k_i, (m, item) in enumerate(chosen_pairs, start=1):
            e = episodes[m]
            v = e["embs_fp16"][item["local_idx"]].astype(np.float32)
            v = v / max(1e-6, float(np.linalg.norm(v)))
            enroll_vecs.append(v)

            fname = f"img_{k_i:02d}_q{item['q']:.0f}_px{item['dim']:.0f}_y{item['yaw']:.2f}_b{item['blur']:.0f}.jpg"
            if virtual_gallery_dir is not None:
                fpath = person_dir / fname
                with open(fpath, "wb") as f_out:
                    f_out.write(item["jpg"])
                photo_meta.append({
                    "path": fpath,
                    "q": item["q"],
                    "dim": item["dim"],
                    "yaw": item["yaw"],
                    "blur": item["blur"],
                })
            if unified_gallery_dir is not None:
                with open(uni_dir / fname, "wb") as f_out:
                    f_out.write(item["jpg"])

        aug_vecs_list.append(np.stack(enroll_vecs, axis=0))
        aug_meta.extend([v_tok] * len(enroll_vecs))
        excluded_raw_uids.add(enroll_uid)

        all_uids_for_id = list(primary_cl["uids"])
        for extra_cl in merged_extra_cls:
            all_uids_for_id.extend(extra_cl["uids"])

        eval_eps_cnt = 0
        cams_set = set()
        for r in all_uids_for_id:
            cams_set.add(r["cam_index"])
            if r["uid"] == enroll_uid:
                continue
            for m in r["ep_list"]:
                episodes[m]["is_known"] = 1
                episodes[m]["gt_token"] = v_tok
                virtual_ep_assigned += 1
                eval_eps_cnt += 1

        c_sims = [float(np.dot(r["centroid"], primary_cl["center"])) for r in primary_cl["uids"]]
        saved_gallery_records.append({
            "token": v_tok,
            "num_tracks": len(all_uids_for_id),
            "num_eval_eps": eval_eps_cnt,
            "cams": sorted(cams_set),
            "min_cluster_sim": min(c_sims),
            "photos": photo_meta,
        })

    grid_paths: List[Path] = []
    if grid_out_dir is not None and saved_gallery_records:
        grid_paths = render_virtual_gallery_grids(saved_gallery_records, grid_out_dir)

    kept_episodes = [e for e in episodes if e["raw_track_uid"] not in excluded_raw_uids]

    aug_vecs = np.concatenate(aug_vecs_list, axis=0).astype(np.float32)
    aug_vecs = aug_vecs / np.maximum(np.linalg.norm(aug_vecs, axis=1, keepdims=True), 1e-6)

    if save_index_prefix is not None:
        save_index_prefix.parent.mkdir(parents=True, exist_ok=True)
        idx_out = faiss.IndexFlatIP(aug_vecs.shape[1])
        idx_out.add(aug_vecs)
        faiss.write_index(idx_out, str(save_index_prefix) + "_index.bin")
        with open(str(save_index_prefix) + "_meta.json", "w", encoding="utf-8") as mf:
            json.dump(aug_meta, mf, ensure_ascii=False, indent=2)

    unique_toks = sorted(set(aug_meta))
    tok_to_idxs = {t: [] for t in unique_toks}
    for i, t in enumerate(aug_meta):
        tok_to_idxs[t].append(i)
    other_mask_by_tok = {
        t: np.array([m != t for m in aug_meta], dtype=bool)
        for t in unique_toks
    }

    clean_episodes: List[Dict[str, object]] = []
    recovered_known_cnt = 0
    quarantined_ambiguous_cnt = 0

    for e in kept_episodes:
        embs = e["embs_fp16"].astype(np.float32)
        embs = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-6)
        T = len(embs)
        all_sims = embs @ aug_vecs.T

        best_idxs = np.argmax(all_sims, axis=1)
        top1_toks = [aug_meta[int(bi)] for bi in best_idxs]
        top1_sims = all_sims[np.arange(T), best_idxs].astype(np.float32)

        top2_sims = np.zeros(T, dtype=np.float32)
        for t in range(T):
            om = other_mask_by_tok[top1_toks[t]]
            top2_sims[t] = float(np.max(all_sims[t, om])) if np.any(om) else 0.0

        # پاک‌سازی برچسب‌های UNKNOWN مشکوک (بازیابی ترک‌های قطعی ازدست‌رفته و قرنطینه موارد مبهم)
        if e["is_known"] == 0:
            margins = top1_sims - top2_sims
            strong_idxs = [
                t for t in range(T)
                if top1_sims[t] >= known_thresh and margins[t] >= 0.12
            ]
            if len(strong_idxs) >= 3 and float(np.max(top1_sims)) >= 0.50:
                tok_counts: Dict[str, int] = {}
                for t in strong_idxs:
                    tok_counts[top1_toks[t]] = tok_counts.get(top1_toks[t], 0) + 1
                top_tok, top_cnt = max(tok_counts.items(), key=lambda kv: kv[1])
                if top_cnt >= max(3, int(np.ceil(0.75 * len(strong_idxs)))):
                    e["is_known"] = 1
                    e["gt_token"] = top_tok
                    e["is_real_known"] = 0 if top_tok.startswith("VIRTUAL_") else 1
                    recovered_known_cnt += 1
            if e["is_known"] == 0:
                amb_idxs = [
                    t for t in range(T)
                    if top1_sims[t] >= 0.43 and margins[t] >= 0.08
                ]
                if len(amb_idxs) >= 2:
                    quarantined_ambiguous_cnt += 1
                    continue

        self_sims = np.dot(embs, e["centroid"]).astype(np.float32)
        gt_sims = np.zeros(T, dtype=np.float32)
        best_other_sims = np.zeros(T, dtype=np.float32)
        correct_id = np.zeros(T, dtype=np.bool_)

        if e["is_known"]:
            gt_tok = e["gt_token"]
            gt_idxs = tok_to_idxs.get(gt_tok, [])
            om_gt = other_mask_by_tok.get(gt_tok)
            for t in range(T):
                gt_sims[t] = float(np.max(all_sims[t, gt_idxs])) if gt_idxs else top1_sims[t]
                best_other_sims[t] = float(np.max(all_sims[t, om_gt])) if (om_gt is not None and np.any(om_gt)) else 0.0
                correct_id[t] = (top1_toks[t] == gt_tok and top1_sims[t] >= known_thresh)
        else:
            gt_sims = self_sims.copy()
            best_other_sims = top1_sims.copy()
            correct_id = top1_sims < known_thresh

        e["top1_sim"] = top1_sims
        e["top2_sim"] = top2_sims
        e["gt_sim"] = gt_sims
        e["best_other_sim"] = best_other_sims
        e["self_sim"] = self_sims
        e["correct_id"] = correct_id
        e.pop("centroid", None)
        e.pop("top_local_indices", None)
        e.pop("ggrade_items", None)
        clean_episodes.append(e)

    stats = {
        "real_known_eps": sum(1 for e in clean_episodes if e["is_real_known"] == 1),
        "virtual_ids": virtual_id_count,
        "virtual_known_eps": sum(1 for e in clean_episodes if e["is_known"] == 1 and e["is_real_known"] == 0),
        "recovered_known_eps": recovered_known_cnt,
        "quarantined_ambiguous_eps": quarantined_ambiguous_cnt,
        "excluded_enroll_tracks": len(excluded_raw_uids),
        "true_unknown_eps": sum(1 for e in clean_episodes if e["is_known"] == 0),
        "aug_gallery_size": int(len(aug_meta)),
        "aug_gallery_unique_ids": int(len(unique_toks)),
        "multi_track_clusters_found": len(eligible_clusters),
        "grid_paths": [str(p) for p in grid_paths],
    }
    return clean_episodes, stats


def build_models(
    backend: str,
    det_res: int = 720,
    det_engine: Optional[str] = None,
    rec_engine: Optional[str] = None,
):
    rl_dir = Path(__file__).resolve().parent
    det_w, det_h = (1920, 1080) if det_res == 1080 else (1280, 720)
    if det_engine:
        trt_det_path = Path(det_engine) if Path(det_engine).is_absolute() else (ROOT_DIR / det_engine)
    elif det_res == 1080:
        trt_det_path = ROOT_DIR / "models" / "detection" / "retinaface_r34_1080p.engine"
    else:
        trt_det_path = ROOT_DIR / "models" / "detection" / "retinaface_720p.engine"

    if rec_engine:
        trt_rec_path = Path(rec_engine) if Path(rec_engine).is_absolute() else (ROOT_DIR / rec_engine)
    else:
        trt_rec_path = next(
            (p for p in (rl_dir / "models" / "r18_glint360k.engine", FACE_TRACKING_DIR / "r18_glint360k.engine") if p.is_file()),
            FACE_TRACKING_DIR / "r18_glint360k.engine",
        )

    use_trt = (
        backend == "trt"
        or (
            backend == "auto"
            and HAS_TRT
            and HAS_TORCH_CUDA
            and trt_det_path.is_file()
            and trt_rec_path.is_file()
        )
    )

    if use_trt:
        print(f"🚀 Loading TensorRT GPU engines ({det_w}x{det_h}):\n   Det: {trt_det_path}\n   Rec: {trt_rec_path}")
        detector = TRTRetinaFace(str(trt_det_path), det_w=det_w, det_h=det_h)
        recognizer = TRTArcFace(str(trt_rec_path))
        return detector, recognizer, f"TensorRT-GPU-{det_res}p", det_w, det_h

    from build_gallery_v4_optimized import FastArcFace

    det_path = str(ROOT_DIR / "models" / "detection" / "retinaface_r34.onnx")
    rec_path = str(ROOT_DIR / "models" / "recognition" / "r18_glint360k.onnx")
    print(f"🧠 Loading ONNXRuntime models ({det_w}x{det_h}):\n   Det: {det_path}\n   Rec: {rec_path}")
    detector = ONNXMultiFaceRetinaFace(det_path)
    recognizer = FastArcFace(rec_path)
    return detector, recognizer, f"ONNXRuntime-{det_res}p", det_w, det_h


def balance_unknown_episodes(
    episodes: List[Dict[str, object]],
    max_unknown_ratio: float = 1.5,
) -> Tuple[List[Dict[str, object]], int]:
    """متعادل‌سازی نسبت Unknown به Known با نمونه‌برداری لایه‌ای (Round-Robin) از تمام ویدیوها."""
    if max_unknown_ratio <= 0.0:
        return episodes, 0
    known_eps = [e for e in episodes if int(e["is_known"]) == 1]
    unk_eps = [e for e in episodes if int(e["is_known"]) == 0]
    if not known_eps:
        return episodes, 0
    max_unk = max(1, int(round(float(max_unknown_ratio) * len(known_eps))))
    if len(unk_eps) <= max_unk:
        return episodes, 0

    by_vid: Dict[str, List[Tuple[int, float, Dict[str, object]]]] = {}
    for orig_idx, e in enumerate(episodes):
        if int(e["is_known"]) != 0:
            continue
        T = len(e["heuristic_q"])
        q_max = float(np.max(e["heuristic_q"])) if T > 0 else 0.0
        dyn = float(e.get("dyn_score", 0.0))
        rank_score = (10.0 if T >= 8 else 0.0) + q_max + 0.6 * T + 6.0 * dyn
        by_vid.setdefault(str(e["video_name"]), []).append((orig_idx, rank_score, e))

    for vname in by_vid:
        by_vid[vname].sort(key=lambda x: x[1], reverse=True)

    selected_indices = {i for i, e in enumerate(episodes) if int(e["is_known"]) == 1}
    vid_names = sorted(by_vid.keys())
    cursors = {v: 0 for v in vid_names}
    unk_kept = 0
    while unk_kept < max_unk:
        progressed = False
        for v in vid_names:
            c = cursors[v]
            lst = by_vid[v]
            if c < len(lst):
                selected_indices.add(lst[c][0])
                cursors[v] = c + 1
                unk_kept += 1
                progressed = True
                if unk_kept >= max_unk:
                    break
        if not progressed:
            break

    balanced = [e for i, e in enumerate(episodes) if i in selected_indices]
    dropped = len(episodes) - len(balanced)
    return balanced, dropped


def main():
    parser = argparse.ArgumentParser(description="Extract Balanced Dynamic RL Golden-Shot episodes from CCTV videos")
    parser.add_argument("--videos", nargs="+", default=DEFAULT_VIDEOS, help="List of video paths")
    parser.add_argument("--video-dirs", nargs="*", default=DEFAULT_VIDEO_DIRS, help="Extra directories scanned recursively for videos")
    parser.add_argument("--backend", choices=["auto", "trt", "onnx"], default="auto", help="Inference backend")
    parser.add_argument("--det-res", type=int, choices=[720, 1080], default=720, help="Detection resolution profile (720=1280x720, 1080=1920x1080)")
    parser.add_argument("--det-engine", type=str, default="", help="Optional custom RetinaFace TRT engine path")
    parser.add_argument("--rec-engine", type=str, default="", help="Optional custom ArcFace TRT engine path")
    parser.add_argument("--gallery-index", type=str, default="", help="Optional path to face_index.bin")
    parser.add_argument("--gallery-meta", type=str, default="", help="Optional path to face_meta.json")
    parser.add_argument("--stride", type=int, default=2, help="Process every Nth frame (default=2 -> ~12.5 FPS)")
    parser.add_argument("--max-frames", type=int, default=0, help="Limit frames per video (0 = full video)")
    parser.add_argument("--min-track-len", type=int, default=4, help="Minimum frames to keep a track episode")
    parser.add_argument("--max-ep-len", type=int, default=70, help="Split long tracks into active windows of <=N frames")
    parser.add_argument("--max-windows-per-track", type=int, default=3, help="Cap dynamic windows per raw track")
    parser.add_argument("--no-static-filter", action="store_true", help="Disable static/sitting track filtering")
    parser.add_argument("--no-pseudo-gallery", action="store_true", help="Disable Pseudo-Gallery VIRTUAL_ID enrollment")
    parser.add_argument("--cluster-thresh", type=float, default=0.62, help="Cosine threshold for clustering unknown people")
    parser.add_argument("--max-virtual-ids", type=int, default=80, help="Max virtual identities added to gallery")
    parser.add_argument("--max-unknown-ratio", type=float, default=1.5, help="Cap UNKNOWN:KNOWN ratio via per-video stratified sampling (0=disable)")
    parser.add_argument("--merge-virtual", nargs="*", default=[], help="Explicit merges like VIRTUAL_013=VIRTUAL_012")
    parser.add_argument("--eval-real-gallery-dir", type=str, default="rl_golden_shot/gallery", help="Single-photo galery dir for scoring (skips VIRTUAL_*)")
    parser.add_argument("--unified-gallery-dir", type=str, default="", help="Optional folder synced with merged VIRTUAL_* IDs")
    parser.add_argument("--virtual-gallery-dir", type=str, default="rl_golden_shot/virtual_gallery", help="Folder to save enrolled virtual face JPGs")
    parser.add_argument("--grid-dir", type=str, default="rl_golden_shot/results", help="Folder to save virtual gallery contact sheets")
    parser.add_argument("--save-index-prefix", type=str, default="rl_golden_shot/data/rl_face", help="Output FAISS prefix (<prefix>_index.bin / _meta.json)")
    parser.add_argument("--no-save-embs", action="store_true", help="Skip saving <out>_embs.npy")
    parser.add_argument("--scan-only", action="store_true", help="Report per-video stats without saving NPZ")
    parser.add_argument("--out", type=str, default="rl_golden_shot/data/episodes_720p_s2.npz", help="Output dataset path")
    args = parser.parse_args()

    t0 = time.time()
    detector, recognizer, active_backend, det_w, det_h = build_models(
        args.backend,
        det_res=args.det_res,
        det_engine=args.det_engine or None,
        rec_engine=args.rec_engine or None,
    )
    g_idx, g_meta, unique_toks, tok_to_idxs = load_gallery_index(
        gallery_index=args.gallery_index,
        gallery_meta=args.gallery_meta,
    )
    print(f"✅ Backend={active_backend} | Stride={args.stride} | GT Oracle FAISS: {g_idx.ntotal} embeddings across {len(unique_toks)} IDs")

    eval_real_vecs = None
    eval_real_meta = None
    if args.eval_real_gallery_dir:
        erg_dir = Path(args.eval_real_gallery_dir) if Path(args.eval_real_gallery_dir).is_absolute() else (ROOT_DIR / args.eval_real_gallery_dir)
        if erg_dir.is_dir():
            eval_real_vecs, eval_real_meta = load_gallery_dir_embeddings(erg_dir, detector, recognizer)
            print(f"🖼️  Evaluation Real Gallery loaded from {erg_dir}: {len(eval_real_vecs)} vectors across {len(set(eval_real_meta))} IDs (single-photo galery mode)")

    merge_map: Dict[str, str] = {}
    for pair in args.merge_virtual:
        if "=" in pair:
            src, dst = pair.split("=", 1)
            merge_map[src.strip()] = dst.strip()

    video_list: List[Path] = []
    seen_resolved = set()
    for v_rel in args.videos:
        vp = Path(v_rel) if Path(v_rel).is_absolute() else (ROOT_DIR / v_rel)
        rvp = vp.resolve()
        if rvp not in seen_resolved:
            seen_resolved.add(rvp)
            video_list.append(vp)
    video_exts = {".mp4", ".mkv", ".avi", ".mov", ".webm"}
    for d_rel in (args.video_dirs or []):
        dp = Path(d_rel) if Path(d_rel).is_absolute() else (ROOT_DIR / d_rel)
        if not dp.is_dir():
            continue
        for vp in sorted(dp.rglob("*")):
            if vp.is_file() and vp.suffix.lower() in video_exts:
                rvp = vp.resolve()
                if rvp not in seen_resolved:
                    seen_resolved.add(rvp)
                    video_list.append(vp)

    print(f"🎬 Total input videos queued: {len(video_list)}")

    all_episodes: List[Dict[str, object]] = []
    total_dropped_static = 0
    for cam_i, vp in enumerate(video_list):
        if not vp.is_file():
            print(f"⚠️ Skipping missing video: {vp}")
            continue
        eps, dropped = process_video(
            video_path=vp,
            cam_index=cam_i,
            detector=detector,
            recognizer=recognizer,
            gallery_index=g_idx,
            gallery_meta=g_meta,
            token_to_indices=tok_to_idxs,
            det_w=det_w,
            det_h=det_h,
            stride=args.stride,
            max_frames=args.max_frames,
            min_track_len=args.min_track_len,
            max_ep_len=args.max_ep_len,
            max_windows_per_track=args.max_windows_per_track,
            filter_static=not args.no_static_filter,
        )
        total_dropped_static += dropped
        known_toks = sorted({e["gt_token"] for e in eps if e["is_real_known"]})
        print(
            f"   📹 {vp.name}: {len(eps)} dynamic windows "
            f"({sum(e['is_real_known'] for e in eps)} real-known [{len(known_toks)} IDs], "
            f"{sum(1 - e['is_real_known'] for e in eps)} unlabeled, "
            f"{sum(len(e['heuristic_q']) for e in eps)} frames, dropped_static={dropped})"
        )
        all_episodes.extend(eps)

    if args.scan_only:
        print(f"🔎 Scan completed in {time.time() - t0:.1f}s (not saved due to --scan-only).")
        return

    if not all_episodes:
        print("❌ No valid episodes extracted!")
        sys.exit(1)

    idx_prefix = (Path(args.save_index_prefix) if Path(args.save_index_prefix).is_absolute() else (ROOT_DIR / args.save_index_prefix)) if args.save_index_prefix else None
    uni_dir = (Path(args.unified_gallery_dir) if Path(args.unified_gallery_dir).is_absolute() else (ROOT_DIR / args.unified_gallery_dir)) if args.unified_gallery_dir else None

    if not args.no_pseudo_gallery:
        vg_dir = Path(args.virtual_gallery_dir) if Path(args.virtual_gallery_dir).is_absolute() else (ROOT_DIR / args.virtual_gallery_dir)
        gr_dir = Path(args.grid_dir) if Path(args.grid_dir).is_absolute() else (ROOT_DIR / args.grid_dir)
        all_episodes, pg_stats = build_pseudo_gallery_and_rescore(
            all_episodes,
            real_gallery_index=g_idx,
            real_gallery_meta=g_meta,
            eval_real_vecs=eval_real_vecs,
            eval_real_meta=eval_real_meta,
            merge_virtual_map=merge_map,
            cluster_thresh=args.cluster_thresh,
            max_virtual_ids=args.max_virtual_ids,
            virtual_gallery_dir=vg_dir,
            unified_gallery_dir=uni_dir,
            grid_out_dir=gr_dir,
            save_index_prefix=idx_prefix,
        )
        print(
            f"\n🧩 Pseudo-Gallery Summary:\n"
            f"   Gallery-grade multi-track clusters: {pg_stats['multi_track_clusters_found']}\n"
            f"   Enrolled VIRTUAL IDs:               {pg_stats['virtual_ids']} "
            f"(excluded {pg_stats['excluded_enroll_tracks']} enrollment tracks -> ZERO leakage)\n"
            f"   Recovered / Quarantined tracks:     recovered={pg_stats['recovered_known_eps']}, "
            f"quarantined_ambiguous={pg_stats['quarantined_ambiguous_eps']}\n"
            f"   Unified RL Gallery size:            {pg_stats['aug_gallery_size']} vectors across {pg_stats['aug_gallery_unique_ids']} IDs\n"
            f"   Final episodes:                     real_known={pg_stats['real_known_eps']}, "
            f"virtual_known={pg_stats['virtual_known_eps']}, true_unknown={pg_stats['true_unknown_eps']}\n"
            f"   Visual audit grids saved:           {pg_stats['grid_paths']}"
        )
    else:
        all_episodes, pg_stats = build_pseudo_gallery_and_rescore(
            all_episodes,
            real_gallery_index=g_idx,
            real_gallery_meta=g_meta,
            eval_real_vecs=eval_real_vecs,
            eval_real_meta=eval_real_meta,
            max_virtual_ids=0,
            save_index_prefix=idx_prefix,
        )

    all_episodes, dropped_excess_unk = balance_unknown_episodes(all_episodes, max_unknown_ratio=args.max_unknown_ratio)
    if dropped_excess_unk > 0:
        print(f"⚖️  Balanced UNKNOWN:KNOWN ratio (<= {args.max_unknown_ratio:.2f}:1) via per-video stratified sampling -> dropped {dropped_excess_unk} excess UNKNOWN windows")

    offsets = [0]
    for e in all_episodes:
        offsets.append(offsets[-1] + len(e["heuristic_q"]))

    out_path = Path(args.out) if Path(args.out).is_absolute() else (ROOT_DIR / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.no_save_embs:
        embs_all = np.concatenate([e.pop("embs_fp16") for e in all_episodes], axis=0).astype(np.float16)
        embs_path = out_path.with_name(out_path.stem + "_embs.npy")
        np.save(embs_path, embs_all)
        print(f"💾 Saved frame embeddings ({embs_all.shape}, float16) -> {embs_path} ({embs_path.stat().st_size / (1024*1024):.1f} MB)")
    else:
        for e in all_episodes:
            e.pop("embs_fp16", None)

    np.savez_compressed(
        out_path,
        offsets=np.array(offsets, dtype=np.int32),
        cam_index=np.array([e["cam_index"] for e in all_episodes], dtype=np.int32),
        is_known=np.array([e["is_known"] for e in all_episodes], dtype=np.int8),
        is_real_known=np.array([e["is_real_known"] for e in all_episodes], dtype=np.int8),
        gt_token=np.array([e["gt_token"] for e in all_episodes]),
        video_name=np.array([e["video_name"] for e in all_episodes]),
        det_hw=np.array([det_h, det_w], dtype=np.int32),
        stride=np.array([args.stride], dtype=np.int32),
        feats=np.concatenate([e["feats"] for e in all_episodes], axis=0),
        box_norm=np.concatenate([e["box_norm"] for e in all_episodes], axis=0),
        heuristic_q=np.concatenate([e["heuristic_q"] for e in all_episodes]),
        min_dim=np.concatenate([e["min_dim"] for e in all_episodes]),
        yaw_sym=np.concatenate([e["yaw_sym"] for e in all_episodes]),
        top1_sim=np.concatenate([e["top1_sim"] for e in all_episodes]),
        top2_sim=np.concatenate([e["top2_sim"] for e in all_episodes]),
        gt_sim=np.concatenate([e["gt_sim"] for e in all_episodes]),
        best_other_sim=np.concatenate([e["best_other_sim"] for e in all_episodes]),
        self_sim=np.concatenate([e["self_sim"] for e in all_episodes]),
        correct_id=np.concatenate([e["correct_id"] for e in all_episodes]),
    )

    known_n = sum(e["is_known"] for e in all_episodes)
    real_known_n = sum(e["is_real_known"] for e in all_episodes)
    unk_n = len(all_episodes) - known_n
    total_frames_kept = offsets[-1]
    elapsed = time.time() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"\n🎉 Saved {len(all_episodes)} dynamic episodes "
        f"({known_n} KNOWN [{real_known_n} real + {known_n - real_known_n} virtual], "
        f"{unk_n} UNKNOWN, {total_frames_kept} frames, dropped_static={total_dropped_static}) "
        f"-> {out_path} ({size_mb:.2f} MB) in {elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()

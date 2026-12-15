#!/usr/bin/env python3
"""
verify_repo.py - Standalone sanity, ONNX check, and C++17 numerical parity verifier.
Runs without requiring raw CCTV videos, TensorRT engines, or private face galleries.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

RL_DIR = Path(__file__).resolve().parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from export_policy import ActorOnlyWithNorm, RegressorWithClip
from features import CORE_STATIC_DIM
from quality_regressor import SimilarityRegressor
from train_ppo import GoldenShotActorCritic


def main() -> int:
    ckpt_path = RL_DIR / "checkpoints" / "ppo_twoshot_720p_s2_best.pt"
    export_dir = RL_DIR / "exported_720p"
    hpp_path = export_dir / "rl_golden_shot_policy.hpp"
    bench_cpp = export_dir / "bench_policy.cpp"
    pol_onnx = export_dir / "golden_shot_policy.onnx"
    reg_onnx = export_dir / "similarity_regressor.onnx"

    for p in (ckpt_path, hpp_path, bench_cpp, pol_onnx, reg_onnx):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required artifact: {p}")

    # 1. Load checkpoint & verify PyTorch modules
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dim = int(ckpt["state_dim"])
    hidden_dim = int(ckpt["hidden_dim"])
    num_actions = int(ckpt["num_actions"])
    mean = ckpt["mean"].astype(np.float32)
    std = ckpt["std"].astype(np.float32)

    ac = GoldenShotActorCritic(state_dim=state_dim, hidden_dim=hidden_dim, num_actions=num_actions)
    ac.load_state_dict(ckpt["state_dict"])
    ac.eval()

    reg = SimilarityRegressor(in_dim=CORE_STATIC_DIM)
    reg.load_state_dict(ckpt["reg_state_dict"])
    reg.eval()
    print(f"[1/3] Checkpoint OK: state_dim={state_dim}, hidden_dim={hidden_dim}, num_actions={num_actions}")

    # 2. Verify ONNX graphs
    try:
        import onnx
        onnx.checker.check_model(onnx.load(str(pol_onnx)))
        onnx.checker.check_model(onnx.load(str(reg_onnx)))
        print("[2/3] ONNX models verified OK (policy + similarity regressor).")
    except ImportError:
        print("[2/3] Skipped ONNX check (onnx package not installed).")

    # 3. Compile & run zero-dependency C++17 numerical parity + speed benchmark
    gxx = shutil.which("g++")
    if not gxx:
        print("[3/3] Skipped C++17 parity check (g++ not found).")
        return 0

    wrapper = ActorOnlyWithNorm(ac.actor, mean, std).eval()
    reg_wrapper = RegressorWithClip(reg).eval()

    rng = np.random.default_rng(123)
    test_inputs = (rng.normal(size=(200, state_dim)).astype(np.float32) * std[None, :] + mean[None, :]).astype(np.float32)
    reg_mean = ckpt["reg_state_dict"]["mean"].cpu().numpy().astype(np.float32)
    reg_inv_std = ckpt["reg_state_dict"]["inv_std"].cpu().numpy().astype(np.float32)
    reg_std = np.where(reg_inv_std > 1e-6, 1.0 / reg_inv_std, 1.0).astype(np.float32)
    test_core = (rng.normal(size=(200, CORE_STATIC_DIM)).astype(np.float32) * reg_std[None, :] + reg_mean[None, :]).astype(np.float32)

    with torch.no_grad():
        ref_logits = wrapper(torch.from_numpy(test_inputs)).numpy().astype(np.float32)
        ref_reg = reg_wrapper(torch.from_numpy(test_core)).squeeze(-1).numpy().astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        test_inputs.tofile(tmp_dir / "_parity_in.bin")
        ref_logits.tofile(tmp_dir / "_parity_ref.bin")
        test_core.tofile(tmp_dir / "_parity_core_in.bin")
        ref_reg.tofile(tmp_dir / "_parity_reg_ref.bin")

        exe = tmp_dir / "bench_policy"
        subprocess.run(
            [gxx, "-O3", "-std=c++17", "-I", str(export_dir), str(bench_cpp), "-o", str(exe)],
            check=True,
        )
        res = subprocess.run([str(exe), str(tmp_dir)], check=True, capture_output=True, text=True)
        print(f"[3/3] {res.stdout.strip()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

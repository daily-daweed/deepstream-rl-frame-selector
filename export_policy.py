#!/usr/bin/env python3
"""
export_policy.py - فاز ۴: خروجی مدل سبک ONNX و فایل هدر مستقل C++17 همراه با بنچمارک سرعت میکروثانیه‌ای
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
RL_DIR = Path(__file__).resolve().parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from features import CORE_STATIC_DIM, CORE_STATIC_INDICES
from quality_regressor import SimilarityRegressor
from train_ppo import GoldenShotActorCritic, normalize_state


class ActorOnlyWithNorm(nn.Module):
    """مدل فقط-اکشن با نرمال‌ساز و کلیپ [-6, 6] داخلی جهت اجرا روی بردار خام ۱۸بعدی."""

    def __init__(self, actor: nn.Module, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        self.actor = actor
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        inv_std = np.where(std < 1e-4, 1.0, 1.0 / std)
        self.register_buffer("inv_std", torch.tensor(inv_std, dtype=torch.float32))

    def forward(self, raw_state: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((raw_state - self.mean) * self.inv_std, -6.0, 6.0)
        return self.actor(x)


class RegressorWithClip(nn.Module):
    """رگرسور تخمین شباهت کسینوسی با خروجی کلیپ‌شده در بازه [0, 1]."""

    def __init__(self, reg: SimilarityRegressor):
        super().__init__()
        self.reg = reg

    def forward(self, core_feats: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.reg(core_feats), 0.0, 1.0).unsqueeze(-1)


def format_c_array_1d(arr: np.ndarray) -> str:
    return ", ".join(f"{float(v):.8f}f" for v in arr.reshape(-1))


def export_cpp_header(
    state_dict: dict,
    reg_state_dict: dict,
    mean: np.ndarray,
    std: np.ndarray,
    state_dim: int,
    hidden_dim: int,
    num_actions: int,
    out_hpp: Path,
) -> None:
    w0 = state_dict["actor.0.weight"].cpu().numpy()
    b0 = state_dict["actor.0.bias"].cpu().numpy()
    w1 = state_dict["actor.2.weight"].cpu().numpy()
    b1 = state_dict["actor.2.bias"].cpu().numpy()
    w2 = state_dict["actor.4.weight"].cpu().numpy()
    b2 = state_dict["actor.4.bias"].cpu().numpy()

    reg_mean = reg_state_dict["mean"].cpu().numpy()
    reg_inv_std = reg_state_dict["inv_std"].cpu().numpy()
    rw0 = reg_state_dict["net.0.weight"].cpu().numpy()
    rb0 = reg_state_dict["net.0.bias"].cpu().numpy()
    rw1 = reg_state_dict["net.2.weight"].cpu().numpy()
    rb1 = reg_state_dict["net.2.bias"].cpu().numpy()
    rw2 = reg_state_dict["net.4.weight"].cpu().numpy().reshape(-1)
    rb2 = float(reg_state_dict["net.4.bias"].cpu().numpy().reshape(-1)[0])

    reg_h0 = int(rw0.shape[0])
    reg_h1 = int(rw1.shape[0])
    core_idx_str = ", ".join(str(i) for i in CORE_STATIC_INDICES)

    is_twoshot = (num_actions == 4)
    action_enum_cpp = """enum Action : int {
    WAIT = 0,
    SHOOT_CURRENT = 1,
    SHOOT_BEST_SEEN = 2,
    CONFIRM_STOP = 3
};""" if is_twoshot else """enum Action : int {
    WAIT = 0,
    SHOOT_CURRENT = 1,
    SHOOT_BEST_SEEN = 2
};"""

    select_action_cpp = """inline Action select_action_greedy(
    const std::array<float, STATE_DIM>& raw_state,
    int shots_taken,
    int step_idx,
    int shot1_fired_step
) {
    auto logits = forward_logits(raw_state);
    std::array<bool, NUM_ACTIONS> valid{true, true, true, shots_taken == 1};
    if (shots_taken == 0) {
        valid[SHOOT_BEST_SEEN] = (step_idx > 0);
        valid[CONFIRM_STOP] = false;
    } else {
        const bool can_s2 = (step_idx >= (shot1_fired_step + 4));
        valid[SHOOT_CURRENT] = can_s2;
        valid[SHOOT_BEST_SEEN] = can_s2 && (step_idx > (shot1_fired_step + 1));
    }
    int best_a = 0;
    float best_v = -1e9f;
    for (int a = 0; a < NUM_ACTIONS; ++a) {
        if (valid[a] && logits[a] > best_v) {
            best_v = logits[a];
            best_a = a;
        }
    }
    return static_cast<Action>(best_a);
}""" if is_twoshot else """inline Action select_action_greedy(const std::array<float, STATE_DIM>& raw_state, int step_idx) {
    auto logits = forward_logits(raw_state);
    if (step_idx == 0) {
        // Mask out redundant SHOOT_BEST_SEEN on frame 0
        return (logits[SHOOT_CURRENT] >= logits[WAIT]) ? SHOOT_CURRENT : WAIT;
    }
    int best_a = 0;
    for (int a = 1; a < NUM_ACTIONS; ++a) {
        if (logits[a] > logits[best_a]) best_a = a;
    }
    return static_cast<Action>(best_a);
}"""

    tracker_state_extra = """
    int shots_taken = 0;
    int shot1_fired_step = -1;
    float shot1_top1 = 0.0f;
    float shot1_margin = 0.0f;
    float shot1_pred_p = 0.0f;""" if is_twoshot else ""

    twoshot_state_fill = """
        state[CORE_DIM + 10] = static_cast<float>(st.shots_taken);
        state[CORE_DIM + 11] = st.shot1_top1;
        state[CORE_DIM + 12] = st.shot1_margin;
        state[CORE_DIM + 13] = (st.shots_taken == 1) ? (cur_p - st.shot1_pred_p) : 0.0f;
        Action act = select_action_greedy(state, st.shots_taken, st.step_idx, st.shot1_fired_step);""" if is_twoshot else """
        Action act = select_action_greedy(state, st.step_idx);"""

    record_shot1_method = """
    void record_shot1_result(uint64_t track_id, int shot1_step_idx, float top1_sim, float margin, float pred_sim) {
        auto& st = tracks_[track_id];
        st.shots_taken = 1;
        st.shot1_fired_step = shot1_step_idx;
        st.shot1_top1 = top1_sim;
        st.shot1_margin = margin;
        st.shot1_pred_p = pred_sim;
        st.best_seen_proxy = -1.0f;
        st.best_seen_step = shot1_step_idx + 1;
    }
""" if is_twoshot else ""

    def mat_init(w: np.ndarray) -> str:
        rows = []
        for r in range(w.shape[0]):
            rows.append("        {" + format_c_array_1d(w[r]) + "}")
        return ",\n".join(rows)

    hpp = f"""#pragma once
// Auto-generated by rl_golden_shot/export_policy.py (Phase 4)
// Zero-dependency C++17 Similarity Regressor + PPO Policy + Temporal State Tracker for RL Golden-Shot

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace rl_golden_shot {{

constexpr int CORE_DIM = {CORE_STATIC_DIM};
constexpr int STATIC_DIM = 20;
constexpr int STATE_DIM = {state_dim};
constexpr int HIDDEN_DIM = {hidden_dim};
constexpr int NUM_ACTIONS = {num_actions};
constexpr int REG_H0 = {reg_h0};
constexpr int REG_H1 = {reg_h1};

constexpr std::array<int, CORE_DIM> CORE_INDICES = {{{core_idx_str}}};

{action_enum_cpp}

// ---------------- Lightweight Similarity Regressor (8 -> 32 -> 16 -> 1) ----------------
inline const std::array<float, CORE_DIM> REG_MEAN = {{
    {format_c_array_1d(reg_mean)}
}};

inline const std::array<float, CORE_DIM> REG_INV_STD = {{
    {format_c_array_1d(reg_inv_std)}
}};

inline const float REG_W0[REG_H0][CORE_DIM] = {{
{mat_init(rw0)}
}};

inline const float REG_B0[REG_H0] = {{
    {format_c_array_1d(rb0)}
}};

inline const float REG_W1[REG_H1][REG_H0] = {{
{mat_init(rw1)}
}};

inline const float REG_B1[REG_H1] = {{
    {format_c_array_1d(rb1)}
}};

inline const float REG_W2[REG_H1] = {{
    {format_c_array_1d(rw2)}
}};

constexpr float REG_B2 = {rb2:.8f}f;

// ---------------- PPO Actor Policy (18 -> 64 -> 64 -> 3) ----------------
inline const std::array<float, STATE_DIM> MEAN = {{
    {format_c_array_1d(mean)}
}};

inline const std::array<float, STATE_DIM> STD = {{
    {format_c_array_1d(std)}
}};

inline const float W0[{hidden_dim}][{state_dim}] = {{
{mat_init(w0)}
}};

inline const float B0[{hidden_dim}] = {{
    {format_c_array_1d(b0)}
}};

inline const float W1[{hidden_dim}][{hidden_dim}] = {{
{mat_init(w1)}
}};

inline const float B1[{hidden_dim}] = {{
    {format_c_array_1d(b1)}
}};

inline const float W2[{num_actions}][{hidden_dim}] = {{
{mat_init(w2)}
}};

inline const float B2[{num_actions}] = {{
    {format_c_array_1d(b2)}
}};

inline float clampf(float v, float lo, float hi) {{
    return std::max(lo, std::min(hi, v));
}}

inline std::array<float, CORE_DIM> extract_core_features(const std::array<float, STATIC_DIM>& f) {{
    std::array<float, CORE_DIM> c{{}};
    for (int i = 0; i < CORE_DIM; ++i) {{
        c[i] = f[CORE_INDICES[i]];
    }}
    return c;
}}

inline float predict_similarity_core(const std::array<float, CORE_DIM>& core_feat) {{
    std::array<float, CORE_DIM> x{{}};
    for (int i = 0; i < CORE_DIM; ++i) {{
        x[i] = clampf((core_feat[i] - REG_MEAN[i]) * REG_INV_STD[i], -5.0f, 5.0f);
    }}

    std::array<float, REG_H0> h0{{}};
    for (int i = 0; i < REG_H0; ++i) {{
        float acc = REG_B0[i];
        for (int j = 0; j < CORE_DIM; ++j) {{
            acc += REG_W0[i][j] * x[j];
        }}
        h0[i] = std::tanh(acc);
    }}

    std::array<float, REG_H1> h1{{}};
    for (int i = 0; i < REG_H1; ++i) {{
        float acc = REG_B1[i];
        for (int j = 0; j < REG_H0; ++j) {{
            acc += REG_W1[i][j] * h0[j];
        }}
        h1[i] = std::tanh(acc);
    }}

    float out = REG_B2;
    for (int j = 0; j < REG_H1; ++j) {{
        out += REG_W2[j] * h1[j];
    }}
    return clampf(out, 0.0f, 1.0f);
}}

inline float predict_similarity(const std::array<float, STATIC_DIM>& static_feat) {{
    return predict_similarity_core(extract_core_features(static_feat));
}}

inline std::array<float, NUM_ACTIONS> forward_logits(const std::array<float, STATE_DIM>& raw_state) {{
    std::array<float, STATE_DIM> x{{}};
    for (int i = 0; i < STATE_DIM; ++i) {{
        float s = STD[i] < 1e-4f ? 1.0f : STD[i];
        x[i] = clampf((raw_state[i] - MEAN[i]) / s, -6.0f, 6.0f);
    }}

    std::array<float, HIDDEN_DIM> h0{{}};
    for (int i = 0; i < HIDDEN_DIM; ++i) {{
        float acc = B0[i];
        for (int j = 0; j < STATE_DIM; ++j) {{
            acc += W0[i][j] * x[j];
        }}
        h0[i] = std::tanh(acc);
    }}

    std::array<float, HIDDEN_DIM> h1{{}};
    for (int i = 0; i < HIDDEN_DIM; ++i) {{
        float acc = B1[i];
        for (int j = 0; j < HIDDEN_DIM; ++j) {{
            acc += W1[i][j] * h0[j];
        }}
        h1[i] = std::tanh(acc);
    }}

    std::array<float, NUM_ACTIONS> logits{{}};
    for (int i = 0; i < NUM_ACTIONS; ++i) {{
        float acc = B2[i];
        for (int j = 0; j < HIDDEN_DIM; ++j) {{
            acc += W2[i][j] * h1[j];
        }}
        logits[i] = acc;
    }}
    return logits;
}}

{select_action_cpp}

struct TrackPolicyState {{
    int step_idx = 0;
    int best_seen_step = 0;
    float best_seen_proxy = -1.0f;
    float max_seen_dim = 1.0f;
    float ema_delta_area = 0.0f;
    float ema_delta_proxy = 0.0f;
    float prev_proxy = 0.0f;
    std::array<float, CORE_DIM> prev_core{{}};{tracker_state_extra}
}};

class OnlineGoldenShotTracker {{
public:
    Action step_track(
        uint64_t track_id,
        const std::array<float, STATIC_DIM>& static_feat,
        float min_dim_px,
        int& out_best_step
    ) {{
        auto& st = tracks_[track_id];
        auto core = extract_core_features(static_feat);
        float cur_p = predict_similarity_core(core);

        float d_area = 0.0f;
        float d_sobel = 0.0f;
        float d_yaw = 0.0f;

        if (st.step_idx == 0) {{
            st.prev_core = core;
            st.prev_proxy = cur_p;
            st.best_seen_proxy = cur_p;
            st.best_seen_step = 0;
            st.max_seen_dim = std::max(1.0f, min_dim_px);
            st.ema_delta_area = 0.0f;
            st.ema_delta_proxy = 0.0f;
        }} else {{
            // CORE_INDICES = [1:aspect_ratio, 2:area_ratio_sqrt, 4:det_conf, 5:roll_ratio, 6:yaw_sym, 7:pitch, 8:eye_dist, 10:edge_sobel]
            d_area = core[1] - st.prev_core[1];
            d_yaw = core[4] - st.prev_core[4];
            d_sobel = core[7] - st.prev_core[7];
            float d_proxy = cur_p - st.prev_proxy;
            st.ema_delta_area = 0.55f * d_area + 0.45f * st.ema_delta_area;
            st.ema_delta_proxy = 0.55f * d_proxy + 0.45f * st.ema_delta_proxy;
            st.max_seen_dim = std::max(st.max_seen_dim, min_dim_px);
            if (cur_p >= st.best_seen_proxy) {{
                st.best_seen_proxy = cur_p;
                st.best_seen_step = st.step_idx;
            }}
        }}

        float ratio_to_max_dim = clampf(min_dim_px / std::max(1.0f, st.max_seen_dim), 0.0f, 1.0f);
        float steps_since_best = std::min(1.0f, static_cast<float>(st.step_idx - st.best_seen_step) / 15.0f);
        float waited_norm = std::min(1.0f, static_cast<float>(st.step_idx) / 30.0f);

        std::array<float, STATE_DIM> state{{}};
        for (int i = 0; i < CORE_DIM; ++i) state[i] = core[i];
        state[CORE_DIM + 0] = d_area;
        state[CORE_DIM + 1] = d_sobel;
        state[CORE_DIM + 2] = d_yaw;
        state[CORE_DIM + 3] = st.ema_delta_area;
        state[CORE_DIM + 4] = st.ema_delta_proxy;
        state[CORE_DIM + 5] = cur_p;
        state[CORE_DIM + 6] = st.best_seen_proxy;
        state[CORE_DIM + 7] = ratio_to_max_dim;
        state[CORE_DIM + 8] = steps_since_best;
        state[CORE_DIM + 9] = waited_norm;{twoshot_state_fill}
        out_best_step = st.best_seen_step;

        st.prev_core = core;
        st.prev_proxy = cur_p;
        st.step_idx++;
        return act;
    }}
{record_shot1_method}
    void remove_track(uint64_t track_id) {{
        tracks_.erase(track_id);
    }}

private:
    std::unordered_map<uint64_t, TrackPolicyState> tracks_;
}};

}} // namespace rl_golden_shot
"""
    out_hpp.parent.mkdir(parents=True, exist_ok=True)
    out_hpp.write_text(hpp, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Phase 4: Export RL Golden-Shot to ONNX + Zero-Dep C++17 Header")
    parser.add_argument("--ckpt", type=str, default="checkpoints/ppo_twoshot_720p_s2_best.pt")
    parser.add_argument("--out-dir", type=str, default="exported_720p")
    args = parser.parse_args()

    def _resolve_in(p_str: str) -> Path:
        p = Path(p_str)
        if p.is_absolute():
            return p
        for base in (Path.cwd(), RL_DIR, ROOT_DIR):
            cand = base / p
            if cand.exists():
                return cand
        return RL_DIR / p

    ckpt_path = _resolve_in(args.ckpt)
    out_p = Path(args.out_dir)
    if out_p.is_absolute():
        out_dir = out_p
    elif out_p.parts and out_p.parts[0] == RL_DIR.name:
        out_dir = ROOT_DIR / out_p
    else:
        out_dir = RL_DIR / out_p
    out_dir.mkdir(parents=True, exist_ok=True)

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

    wrapper = ActorOnlyWithNorm(ac.actor, mean, std).eval()
    onnx_path = out_dir / "golden_shot_policy.onnx"
    dummy = torch.randn(1, state_dim, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["state"],
        output_names=["logits"],
        dynamic_axes={"state": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    reg_wrapper = RegressorWithClip(reg).eval()
    reg_onnx_path = out_dir / "similarity_regressor.onnx"
    dummy_core = torch.randn(1, CORE_STATIC_DIM, dtype=torch.float32)
    torch.onnx.export(
        reg_wrapper,
        dummy_core,
        str(reg_onnx_path),
        input_names=["core_features"],
        output_names=["pred_similarity"],
        dynamic_axes={"core_features": {0: "batch"}, "pred_similarity": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    import onnx
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    reg_onnx_model = onnx.load(str(reg_onnx_path))
    onnx.checker.check_model(reg_onnx_model)
    onnx_kb = onnx_path.stat().st_size / 1024.0
    reg_onnx_kb = reg_onnx_path.stat().st_size / 1024.0
    print(f"✅ Exported & verified ONNX Policy -> {onnx_path} ({onnx_kb:.1f} KB)")
    print(f"✅ Exported & verified ONNX Regressor -> {reg_onnx_path} ({reg_onnx_kb:.1f} KB)")

    hpp_path = out_dir / "rl_golden_shot_policy.hpp"
    export_cpp_header(ckpt["state_dict"], ckpt["reg_state_dict"], mean, std, state_dim, hidden_dim, num_actions, hpp_path)
    hpp_kb = hpp_path.stat().st_size / 1024.0
    print(f"✅ Exported C++17 Header -> {hpp_path} ({hpp_kb:.1f} KB)")

    # Write C++ parity + speed benchmark for BOTH Regressor and Policy
    rng = np.random.default_rng(123)
    test_inputs = (rng.normal(size=(200, state_dim)).astype(np.float32) * std[None, :] + mean[None, :]).astype(np.float32)
    reg_mean_np = ckpt["reg_state_dict"]["mean"].cpu().numpy().astype(np.float32)
    reg_inv_std_np = ckpt["reg_state_dict"]["inv_std"].cpu().numpy().astype(np.float32)
    reg_std_np = np.where(reg_inv_std_np > 1e-6, 1.0 / reg_inv_std_np, 1.0).astype(np.float32)
    test_core = (rng.normal(size=(200, CORE_STATIC_DIM)).astype(np.float32) * reg_std_np[None, :] + reg_mean_np[None, :]).astype(np.float32)

    with torch.no_grad():
        ref_logits = wrapper(torch.from_numpy(test_inputs)).numpy().astype(np.float32)
        ref_reg = reg_wrapper(torch.from_numpy(test_core)).squeeze(-1).numpy().astype(np.float32)

    bin_in = out_dir / "_parity_in.bin"
    bin_ref = out_dir / "_parity_ref.bin"
    bin_core = out_dir / "_parity_core_in.bin"
    bin_reg_ref = out_dir / "_parity_reg_ref.bin"
    test_inputs.tofile(bin_in)
    ref_logits.tofile(bin_ref)
    test_core.tofile(bin_core)
    ref_reg.tofile(bin_reg_ref)

    cpp_bench = out_dir / "bench_policy.cpp"
    cpp_bench.write_text(f"""
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "rl_golden_shot_policy.hpp"

int main(int argc, char** argv) {{
    const std::string base_dir = (argc > 1) ? std::string(argv[1]) : ".";
    const int N = 200;
    std::vector<float> inp(N * rl_golden_shot::STATE_DIM);
    std::vector<float> ref(N * rl_golden_shot::NUM_ACTIONS);
    std::vector<float> cinp(N * rl_golden_shot::CORE_DIM);
    std::vector<float> rref(N);
    {{
        std::ifstream f1(base_dir + "/_parity_in.bin", std::ios::binary);
        f1.read(reinterpret_cast<char*>(inp.data()), inp.size() * sizeof(float));
        std::ifstream f2(base_dir + "/_parity_ref.bin", std::ios::binary);
        f2.read(reinterpret_cast<char*>(ref.data()), ref.size() * sizeof(float));
        std::ifstream f3(base_dir + "/_parity_core_in.bin", std::ios::binary);
        f3.read(reinterpret_cast<char*>(cinp.data()), cinp.size() * sizeof(float));
        std::ifstream f4(base_dir + "/_parity_reg_ref.bin", std::ios::binary);
        f4.read(reinterpret_cast<char*>(rref.data()), rref.size() * sizeof(float));
    }}

    float max_pol_diff = 0.0f;
    float max_reg_diff = 0.0f;
    for (int i = 0; i < N; ++i) {{
        std::array<float, rl_golden_shot::CORE_DIM> c{{}};
        for (int j = 0; j < rl_golden_shot::CORE_DIM; ++j) c[j] = cinp[i * rl_golden_shot::CORE_DIM + j];
        float pred_s = rl_golden_shot::predict_similarity_core(c);
        float dr = std::fabs(pred_s - rref[i]);
        if (dr > max_reg_diff) max_reg_diff = dr;

        std::array<float, rl_golden_shot::STATE_DIM> s{{}};
        for (int j = 0; j < rl_golden_shot::STATE_DIM; ++j) s[j] = inp[i * rl_golden_shot::STATE_DIM + j];
        auto out = rl_golden_shot::forward_logits(s);
        for (int a = 0; a < rl_golden_shot::NUM_ACTIONS; ++a) {{
            float d = std::fabs(out[a] - ref[i * rl_golden_shot::NUM_ACTIONS + a]);
            if (d > max_pol_diff) max_pol_diff = d;
        }}
    }}

    // Latency benchmark: 500,000 full single-face Regressor + Policy inferences
    volatile float sink = 0.0f;
    std::array<float, rl_golden_shot::CORE_DIM> c0{{}};
    std::array<float, rl_golden_shot::STATE_DIM> s0{{}};
    for (int j = 0; j < rl_golden_shot::CORE_DIM; ++j) c0[j] = cinp[j];
    for (int j = 0; j < rl_golden_shot::STATE_DIM; ++j) s0[j] = inp[j];

    const int ITERS = 500000;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < ITERS; ++it) {{
        int k = it % N;
        c0[0] = cinp[k * rl_golden_shot::CORE_DIM];
        float sim_p = rl_golden_shot::predict_similarity_core(c0);
        s0[0] = c0[0];
        s0[rl_golden_shot::CORE_DIM + 5] = sim_p;
        auto out = rl_golden_shot::forward_logits(s0);
        sink += out[0];
    }}
    auto t1 = std::chrono::high_resolution_clock::now();
    double ns_per_call = std::chrono::duration<double, std::nano>(t1 - t0).count() / ITERS;
    std::printf("C++ Parity RegMaxDiff = %.8f | PolicyMaxDiff = %.8f | Combined Latency = %.2f us (%.1f ns/face) | sink=%.2f\\n",
                max_reg_diff, max_pol_diff, ns_per_call / 1000.0, ns_per_call, (double)sink);
    return (max_pol_diff < 1e-4f && max_reg_diff < 1e-4f) ? 0 : 1;
}}
""", encoding="utf-8")

    bin_exe = out_dir / "bench_policy"
    subprocess.run(["g++", "-O3", "-std=c++17", str(cpp_bench), "-o", str(bin_exe)], check=True)
    res = subprocess.run([str(bin_exe), str(out_dir)], check=True, capture_output=True, text=True)
    print(f"⚡ {res.stdout.strip()}")
    bin_in.unlink(missing_ok=True)
    bin_ref.unlink(missing_ok=True)
    bin_core.unlink(missing_ok=True)
    bin_reg_ref.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

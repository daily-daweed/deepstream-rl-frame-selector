
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "rl_golden_shot_policy.hpp"

int main(int argc, char** argv) {
    const std::string base_dir = (argc > 1) ? std::string(argv[1]) : ".";
    const int N = 200;
    std::vector<float> inp(N * rl_golden_shot::STATE_DIM);
    std::vector<float> ref(N * rl_golden_shot::NUM_ACTIONS);
    std::vector<float> cinp(N * rl_golden_shot::CORE_DIM);
    std::vector<float> rref(N);
    {
        std::ifstream f1(base_dir + "/_parity_in.bin", std::ios::binary);
        f1.read(reinterpret_cast<char*>(inp.data()), inp.size() * sizeof(float));
        std::ifstream f2(base_dir + "/_parity_ref.bin", std::ios::binary);
        f2.read(reinterpret_cast<char*>(ref.data()), ref.size() * sizeof(float));
        std::ifstream f3(base_dir + "/_parity_core_in.bin", std::ios::binary);
        f3.read(reinterpret_cast<char*>(cinp.data()), cinp.size() * sizeof(float));
        std::ifstream f4(base_dir + "/_parity_reg_ref.bin", std::ios::binary);
        f4.read(reinterpret_cast<char*>(rref.data()), rref.size() * sizeof(float));
    }

    float max_pol_diff = 0.0f;
    float max_reg_diff = 0.0f;
    for (int i = 0; i < N; ++i) {
        std::array<float, rl_golden_shot::CORE_DIM> c{};
        for (int j = 0; j < rl_golden_shot::CORE_DIM; ++j) c[j] = cinp[i * rl_golden_shot::CORE_DIM + j];
        float pred_s = rl_golden_shot::predict_similarity_core(c);
        float dr = std::fabs(pred_s - rref[i]);
        if (dr > max_reg_diff) max_reg_diff = dr;

        std::array<float, rl_golden_shot::STATE_DIM> s{};
        for (int j = 0; j < rl_golden_shot::STATE_DIM; ++j) s[j] = inp[i * rl_golden_shot::STATE_DIM + j];
        auto out = rl_golden_shot::forward_logits(s);
        for (int a = 0; a < rl_golden_shot::NUM_ACTIONS; ++a) {
            float d = std::fabs(out[a] - ref[i * rl_golden_shot::NUM_ACTIONS + a]);
            if (d > max_pol_diff) max_pol_diff = d;
        }
    }

    // Latency benchmark: 500,000 full single-face Regressor + Policy inferences
    volatile float sink = 0.0f;
    std::array<float, rl_golden_shot::CORE_DIM> c0{};
    std::array<float, rl_golden_shot::STATE_DIM> s0{};
    for (int j = 0; j < rl_golden_shot::CORE_DIM; ++j) c0[j] = cinp[j];
    for (int j = 0; j < rl_golden_shot::STATE_DIM; ++j) s0[j] = inp[j];

    const int ITERS = 500000;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        int k = it % N;
        c0[0] = cinp[k * rl_golden_shot::CORE_DIM];
        float sim_p = rl_golden_shot::predict_similarity_core(c0);
        s0[0] = c0[0];
        s0[rl_golden_shot::CORE_DIM + 5] = sim_p;
        auto out = rl_golden_shot::forward_logits(s0);
        sink += out[0];
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ns_per_call = std::chrono::duration<double, std::nano>(t1 - t0).count() / ITERS;
    std::printf("C++ Parity RegMaxDiff = %.8f | PolicyMaxDiff = %.8f | Combined Latency = %.2f us (%.1f ns/face) | sink=%.2f\n",
                max_reg_diff, max_pol_diff, ns_per_call / 1000.0, ns_per_call, (double)sink);
    return (max_pol_diff < 1e-4f && max_reg_diff < 1e-4f) ? 0 : 1;
}

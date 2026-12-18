// src/poly/nemochonk_cpu_test.cpp - NemoChonk's single-up CPU expert path (cpu_experts(... single_up=true)):
// one up matrix per expert, relu(limit * tanh(x / limit))^2 with limit 16 (and plain relu^2 with clamp 0), down
// into an output width separate from the input width, and weighted accumulation over experts.  No GPU, no model.
#include "cpu_experts.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

float ref_activation(float v, float clamp) {
    if (clamp > 0.f) {
        v = clamp * std::tanh(v / clamp);
    }
    if (v < 0.f) v = 0.f;
    return v * v;
}

// F32 matrices in cpu_experts()'s row-major layout: up has n_ff rows of n_in values, down has n_out rows of n_ff values.
struct Expert {
    std::vector<float> up, down;
    float weight;
    int row;
};

}  // namespace

int main() {
    const int n_in = 4, n_ff = 3, n_out = 2, rows = 2;
    std::vector<float> x((size_t) rows * n_in, 0.f);
    const float x0[4] = {1.f, -2.f, 0.5f, 3.f};
    const float x1[4] = {-1.f, 0.25f, 4.f, -0.5f};
    std::copy(x0, x0 + 4, x.begin());
    std::copy(x1, x1 + 4, x.begin() + 4);

    std::vector<Expert> experts = {
        // row 0: expert A (moderate values), expert B (clamping + negative)
        {{0.5f, -0.25f, 1.f, 0.75f,
          -1.f, 0.5f, 0.25f, -0.5f,
          0.1f, 0.2f, 0.3f, 0.4f},
         {1.f, -0.5f, 2.f,
          -1.f, 0.25f, 0.75f},
         0.5f, 0},
        {{40.f, 0.f, 0.f, 0.f,
          -40.f, 0.f, 0.f, 0.f,
          60.f, 60.f, -60.f, 60.f},
         {2.f, 1.f, -1.f,
          0.5f, -2.f, 3.f},
         0.25f, 0},
        // row 1: expert C
        {{0.f, 1.f, -1.f, 2.f,
          2.f, -3.f, 1.f, 0.f,
          1.f, 1.f, 1.f, 1.f},
         {-1.f, 2.f, 0.5f,
          0.25f, 1.f, -0.75f},
         0.75f, 1},
    };

    strata::poly::Workers workers(2);
    for (const float clamp : {16.f, 0.f}) {
        std::vector<strata::poly::CpuExpert> ce;
        for (const Expert& e : experts) {
            strata::poly::CpuExpert c{};
            c.gate = reinterpret_cast<const uint8_t*>(e.up.data());
            c.up = c.gate;
            c.down = reinterpret_cast<const uint8_t*>(e.down.data());
            c.weight = e.weight;
            c.row = e.row;
            ce.push_back(c);
        }
        std::vector<float> got((size_t) rows * n_out, 0.f);
        strata::poly::cpu_experts(workers, ce.data(), (int) ce.size(), rows, 0, 0, 0, n_in, n_ff, x.data(),
                                  10.f, false, got.data(), nullptr, nullptr, nullptr, 0.f, 0.f, n_out, true, clamp);
        int bad = 0;
        for (int row = 0; row < rows; ++row) {
            float want[2] = {0.f, 0.f};
            // weighted sum per expert: each expert contributes weight * down(relu2(up x))
            for (int j = 0; j < n_out; ++j) {
                for (const Expert& e : experts) {
                    if (e.row != row) continue;
                    float v = 0.f;
                    for (int r = 0; r < n_ff; ++r) {
                        float dot = 0.f;
                        for (int k = 0; k < n_in; ++k) dot += e.up[(size_t) r * n_in + k] * x[(size_t) row * n_in + k];
                        v += e.down[(size_t) j * n_ff + r] * ref_activation(dot, clamp);
                    }
                    want[j] += e.weight * v;
                }
                const float g = got[(size_t) row * n_out + j];
                if (std::fabs(g - want[j]) > 1e-4f * std::max(1.f, std::fabs(want[j]))) {
                    std::printf("nemochonk_cpu_test: clamp=%g row=%d out=%d got %.6g want %.6g\n", clamp, row, j, g,
                                want[j]);
                    ++bad;
                }
            }
        }
        if (bad) {
            std::printf("nemochonk_cpu_test: FAIL (%d values)\n", bad);
            return 1;
        }
    }
    std::printf("nemochonk_cpu_test: single-up relu2/clamp and n_out math ok\n");
    return 0;
}

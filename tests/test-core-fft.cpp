// test-core-fft.cpp — core/fft.h against a double-precision DFT, for sizes with a
// plan (SIMD), above the plan limit, and not a power of two.

#include <catch2/catch_test_macros.hpp>

#include "core/fft.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace {

std::vector<float> noise(int n) {
    std::mt19937 rng((unsigned)n);
    std::vector<float> x((size_t)n);
    for (float& v : x)
        v = (float)((double)rng() / 4294967296.0 * 2.0 - 1.0);
    return x;
}

// Bin k of the DFT of x, scaled to the RMS of the spectrum.
double max_error(const std::vector<float>& x, const std::vector<float>& got, int bins) {
    const int n = (int)x.size();
    double worst = 0.0;
    for (int k = 0; k < bins; k += std::max(1, bins / 97)) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < n; i++) {
            const double a = -2.0 * 3.14159265358979323846 * (double)((long long)k * i % n) / n;
            re += x[(size_t)i] * std::cos(a);
            im += x[(size_t)i] * std::sin(a);
        }
        worst = std::max(worst, std::hypot(got[(size_t)k * 2] - re, got[(size_t)k * 2 + 1] - im));
    }
    return worst / std::sqrt((double)n);
}

} // namespace

TEST_CASE("the FFT matches a double-precision DFT", "[unit][fft]") {
    for (int n : {1, 2, 4, 8, 16, 64, 256, 400, 480, 512, 1024, 2048, 4096, 8192, 16384}) {
        INFO("N = " << n);
        const std::vector<float> x = noise(n);
        std::vector<float> full((size_t)n * 2);
        core_fft::fft_radix2_wrapper(x.data(), n, full.data());
        CHECK(max_error(x, full, n) < (n <= 8192 && core_fft::fft_is_pow2(n) ? 2e-6 : 2e-3));

        std::vector<float> half((size_t)(n / 2 + 1) * 2);
        core_fft::fft_r2c_half(x.data(), n, half.data());
        CHECK(std::equal(half.begin(), half.end(), full.begin()));
    }
}

TEST_CASE("the in-place FFT transforms complex input", "[unit][fft]") {
    const int n = 512;
    const std::vector<float> a = noise(n), b = noise(n + 1);
    std::vector<float> re = a, im(b.begin(), b.begin() + n);
    core_fft::fft_radix2_inplace(re.data(), im.data(), n);
    // By linearity: FFT(a + ib) = FFT(a) + i FFT(b).
    std::vector<float> fa((size_t)n * 2), fb((size_t)n * 2);
    core_fft::fft_radix2_wrapper(a.data(), n, fa.data());
    core_fft::fft_radix2_wrapper(b.data(), n, fb.data());
    for (int k = 0; k < n; k++) {
        CHECK(std::fabs(re[(size_t)k] - (fa[(size_t)k * 2] - fb[(size_t)k * 2 + 1])) < 1e-3f);
        CHECK(std::fabs(im[(size_t)k] - (fa[(size_t)k * 2 + 1] + fb[(size_t)k * 2])) < 1e-3f);
    }
}

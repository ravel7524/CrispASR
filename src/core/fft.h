// src/core/fft.h — FFT shared by the mel front ends (core_mel::FftR2C).
//
// Powers of two up to 4096 use a precomputed plan (bit reversal and twiddles),
// SIMD butterflies, and a complex FFT of half the size for real input. Larger
// powers of two compute their twiddles on the fly. Any other size goes through
// the mixed-radix transform. Header-only.

#pragma once

#include "thread_object.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif
#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace core_fft {

// The radix-2 transform is only valid for a power of two: for any other N its
// butterfly stages index past the N-element buffer (N=400 writes 400..511).
inline bool fft_is_pow2(int N) {
    return N > 0 && (N & (N - 1)) == 0;
}

namespace detail {

struct Power2Plan {
    int N = 0;
    std::vector<int> bitrev;
    // Stage twiddles concatenated for len = 2, 4, ..., N (offset for len is len/2 - 1)
    std::vector<float> tw_re;
    std::vector<float> tw_im;
    // Unpack twiddles for 2*N real-to-complex: cos/sin(-2*pi*k / (2*N)), k = 0..N
    std::vector<float> r2c_re;
    std::vector<float> r2c_im;

    explicit Power2Plan(int n) : N(n) {
        if (n <= 0 || !fft_is_pow2(n)) {
            return;
        }
        bitrev.resize((size_t)n);
        bitrev[0] = 0;
        for (int i = 1, j = 0; i < n; i++) {
            int bit = n >> 1;
            for (; j & bit; bit >>= 1)
                j ^= bit;
            j ^= bit;
            bitrev[(size_t)i] = j;
        }
        if (n >= 2) {
            tw_re.resize((size_t)(n - 1));
            tw_im.resize((size_t)(n - 1));
            for (int len = 2; len <= n; len <<= 1) {
                const int half = len >> 1;
                const int base = half - 1;
                const double step = -2.0 * M_PI / (double)len;
                for (int j = 0; j < half; j++) {
                    const double ang = step * (double)j;
                    tw_re[(size_t)(base + j)] = (float)std::cos(ang);
                    tw_im[(size_t)(base + j)] = (float)std::sin(ang);
                }
            }
        }
        const int N2 = 2 * n;
        r2c_re.resize((size_t)(n + 1));
        r2c_im.resize((size_t)(n + 1));
        const double ustep = -2.0 * M_PI / (double)N2;
        for (int k = 0; k <= n; k++) {
            const double ang = ustep * (double)k;
            r2c_re[(size_t)k] = (float)std::cos(ang);
            r2c_im[(size_t)k] = (float)std::sin(ang);
        }
    }
};

// Thread-safe (C++11 magic-static) immutable plan cache for power-of-two N <= 4096.
inline const Power2Plan* get_plan(int N) {
    switch (N) {
    case 2: {
        static const Power2Plan p(2);
        return &p;
    }
    case 4: {
        static const Power2Plan p(4);
        return &p;
    }
    case 8: {
        static const Power2Plan p(8);
        return &p;
    }
    case 16: {
        static const Power2Plan p(16);
        return &p;
    }
    case 32: {
        static const Power2Plan p(32);
        return &p;
    }
    case 64: {
        static const Power2Plan p(64);
        return &p;
    }
    case 128: {
        static const Power2Plan p(128);
        return &p;
    }
    case 256: {
        static const Power2Plan p(256);
        return &p;
    }
    case 512: {
        static const Power2Plan p(512);
        return &p;
    }
    case 1024: {
        static const Power2Plan p(1024);
        return &p;
    }
    case 2048: {
        static const Power2Plan p(2048);
        return &p;
    }
    case 4096: {
        static const Power2Plan p(4096);
        return &p;
    }
    default:
        return nullptr;
    }
}

inline void fft_butterflies_with_plan(float* re, float* im, const Power2Plan& plan) {
    const int N = plan.N;
    // Stage len = 2 (twiddle = 1 + 0i)
    for (int i = 0; i < N; i += 2) {
        const float ar = re[i], ai = im[i];
        const float br = re[i + 1], bi = im[i + 1];
        re[i] = ar + br;
        im[i] = ai + bi;
        re[i + 1] = ar - br;
        im[i + 1] = ai - bi;
    }
    // Stage len = 4 (j=0: 1, j=1: -i)
    if (N >= 4) {
        for (int i = 0; i < N; i += 4) {
            const float ar0 = re[i], ai0 = im[i];
            const float br0 = re[i + 2], bi0 = im[i + 2];
            re[i] = ar0 + br0;
            im[i] = ai0 + bi0;
            re[i + 2] = ar0 - br0;
            im[i + 2] = ai0 - bi0;

            const float ar1 = re[i + 1], ai1 = im[i + 1];
            const float br1 = re[i + 3], bi1 = im[i + 3];
            // (br1 + i*bi1) * (-i) = bi1 - i*br1
            re[i + 1] = ar1 + bi1;
            im[i + 1] = ai1 - br1;
            re[i + 3] = ar1 - bi1;
            im[i + 3] = ai1 + br1;
        }
    }
    // Stages len >= 8 (half >= 4): SIMD vectorized
    for (int len = 8; len <= N; len <<= 1) {
        const int half = len >> 1;
        const float* wr = plan.tw_re.data() + (half - 1);
        const float* wi = plan.tw_im.data() + (half - 1);
        for (int i = 0; i < N; i += len) {
            float* r0 = re + i;
            float* i0 = im + i;
            float* r1 = r0 + half;
            float* i1 = i0 + half;
            int j = 0;
#if defined(__AVX2__)
            for (; j + 7 < half; j += 8) {
                __m256 ar = _mm256_loadu_ps(r0 + j);
                __m256 ai = _mm256_loadu_ps(i0 + j);
                __m256 br = _mm256_loadu_ps(r1 + j);
                __m256 bi = _mm256_loadu_ps(i1 + j);
                __m256 cr = _mm256_loadu_ps(wr + j);
                __m256 ci = _mm256_loadu_ps(wi + j);
                __m256 tr = _mm256_sub_ps(_mm256_mul_ps(br, cr), _mm256_mul_ps(bi, ci));
                __m256 ti = _mm256_add_ps(_mm256_mul_ps(br, ci), _mm256_mul_ps(bi, cr));
                _mm256_storeu_ps(r0 + j, _mm256_add_ps(ar, tr));
                _mm256_storeu_ps(i0 + j, _mm256_add_ps(ai, ti));
                _mm256_storeu_ps(r1 + j, _mm256_sub_ps(ar, tr));
                _mm256_storeu_ps(i1 + j, _mm256_sub_ps(ai, ti));
            }
#endif
#if defined(__SSE2__)
            for (; j + 3 < half; j += 4) {
                __m128 ar = _mm_loadu_ps(r0 + j);
                __m128 ai = _mm_loadu_ps(i0 + j);
                __m128 br = _mm_loadu_ps(r1 + j);
                __m128 bi = _mm_loadu_ps(i1 + j);
                __m128 cr = _mm_loadu_ps(wr + j);
                __m128 ci = _mm_loadu_ps(wi + j);
                __m128 tr = _mm_sub_ps(_mm_mul_ps(br, cr), _mm_mul_ps(bi, ci));
                __m128 ti = _mm_add_ps(_mm_mul_ps(br, ci), _mm_mul_ps(bi, cr));
                _mm_storeu_ps(r0 + j, _mm_add_ps(ar, tr));
                _mm_storeu_ps(i0 + j, _mm_add_ps(ai, ti));
                _mm_storeu_ps(r1 + j, _mm_sub_ps(ar, tr));
                _mm_storeu_ps(i1 + j, _mm_sub_ps(ai, ti));
            }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
            for (; j + 3 < half; j += 4) {
                float32x4_t ar = vld1q_f32(r0 + j);
                float32x4_t ai = vld1q_f32(i0 + j);
                float32x4_t br = vld1q_f32(r1 + j);
                float32x4_t bi = vld1q_f32(i1 + j);
                float32x4_t cr = vld1q_f32(wr + j);
                float32x4_t ci = vld1q_f32(wi + j);
                float32x4_t tr = vmlsq_f32(vmulq_f32(br, cr), bi, ci);
                float32x4_t ti = vmlaq_f32(vmulq_f32(br, ci), bi, cr);
                vst1q_f32(r0 + j, vaddq_f32(ar, tr));
                vst1q_f32(i0 + j, vaddq_f32(ai, ti));
                vst1q_f32(r1 + j, vsubq_f32(ar, tr));
                vst1q_f32(i1 + j, vsubq_f32(ai, ti));
            }
#endif
            for (; j < half; j++) {
                const float cr = wr[j], ci = wi[j];
                const float br = r1[j], bi = i1[j];
                const float tr = br * cr - bi * ci;
                const float ti = br * ci + bi * cr;
                r1[j] = r0[j] - tr;
                i1[j] = i0[j] - ti;
                r0[j] += tr;
                i0[j] += ti;
            }
        }
    }
}

} // namespace detail

// Iterative in-place radix-2 Cooley-Tukey FFT.
//
//   re  : N floats — real parts (mutated in-place)
//   im  : N floats — imaginary parts (mutated in-place, should be zero-
//         initialized for a real-input FFT)
//   N   : must be a power of two
inline void fft_radix2_inplace(float* re, float* im, int N) {
    if (N <= 1) {
        return;
    }
    if (const detail::Power2Plan* plan = detail::get_plan(N)) {
        const int* br = plan->bitrev.data();
        for (int i = 1; i < N; i++) {
            const int j = br[i];
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        detail::fft_butterflies_with_plan(re, im, *plan);
        return;
    }

    // Fallback for N > 4096
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        const float ang = -2.0f * (float)M_PI / (float)len;
        const float wre = std::cos(ang);
        const float wim = std::sin(ang);
        for (int i = 0; i < N; i += len) {
            float cr = 1.0f, ci = 0.0f;
            for (int j = 0; j < len / 2; j++) {
                const float tr = re[i + j + len / 2] * cr - im[i + j + len / 2] * ci;
                const float ti = re[i + j + len / 2] * ci + im[i + j + len / 2] * cr;
                re[i + j + len / 2] = re[i + j] - tr;
                im[i + j + len / 2] = im[i + j] - ti;
                re[i + j] += tr;
                im[i + j] += ti;
                const float nr = cr * wre - ci * wim;
                ci = cr * wim + ci * wre;
                cr = nr;
            }
        }
    }
}

// Naive O(N^2) real-input DFT → 2*N interleaved (re, im). Correct for any
// N; used as the odd-N base case of the mixed-radix transform below.
inline void fft_dft_r2c(const float* in, int N, float* out) {
    for (int k = 0; k < N; k++) {
        float re = 0.0f, im = 0.0f;
        for (int n = 0; n < N; n++) {
            const float ang = -2.0f * (float)M_PI * (float)k * (float)n / (float)N;
            re += in[n] * std::cos(ang);
            im += in[n] * std::sin(ang);
        }
        out[2 * k] = re;
        out[2 * k + 1] = im;
    }
}

// Mixed-radix (radix-2 decimation-in-time) FFT of N real samples for
// ARBITRARY N: recurse splitting even/odd while N stays even, then fall
// back to fft_dft_r2c() once the remaining factor is odd. `in` doubles as
// recursion scratch — callers must give it room for >=2*N floats (we pass
// 4*N); `out` likewise needs scratch beyond the 2*N result (we pass 8*N).
// Mirrors the proven recursive FFT in voxtral.cpp.
inline void fft_mixed_radix_r2c(float* in, int N, float* out) {
    if (N == 1) {
        out[0] = in[0];
        out[1] = 0.0f;
        return;
    }
    const int half = N / 2;
    if (N - half * 2 == 1) {
        fft_dft_r2c(in, N, out);
        return;
    }
    float* even = in + N;
    for (int i = 0; i < half; i++)
        even[i] = in[2 * i];
    float* ef = out + 2 * N;
    fft_mixed_radix_r2c(even, half, ef);
    float* odd = even;
    for (int i = 0; i < half; i++)
        odd[i] = in[2 * i + 1];
    float* of = ef + N;
    fft_mixed_radix_r2c(odd, half, of);
    for (int k = 0; k < half; k++) {
        const float ang = -2.0f * (float)M_PI * (float)k / (float)N;
        const float re = std::cos(ang), im = std::sin(ang);
        const float reo = of[2 * k], imo = of[2 * k + 1];
        out[2 * k] = ef[2 * k] + re * reo - im * imo;
        out[2 * k + 1] = ef[2 * k + 1] + re * imo + im * reo;
        out[2 * (k + half)] = ef[2 * k] - re * reo + im * imo;
        out[2 * (k + half) + 1] = ef[2 * k + 1] - re * imo - im * reo;
    }
}

// Fallback for sizes that are not a power of two: a correct N-point real DFT
// (matches the reference transform the callers' mel filterbanks were built for).
inline void fft_nonpow2_r2c(const float* in, int N, float* out) {
    static thread_local core_tls::object<std::vector<float>> tls_mr_in;
    std::vector<float>& mr_in = *tls_mr_in;
    static thread_local core_tls::object<std::vector<float>> tls_mr_out;
    std::vector<float>& mr_out = *tls_mr_out;
    if ((int)mr_in.size() < 4 * N)
        mr_in.assign((size_t)4 * N, 0.0f);
    if ((int)mr_out.size() < 8 * N)
        mr_out.assign((size_t)8 * N, 0.0f);
    std::memcpy(mr_in.data(), in, (size_t)N * sizeof(float));
    fft_mixed_radix_r2c(mr_in.data(), N, mr_out.data());
    std::memcpy(out, mr_out.data(), (size_t)(2 * N) * sizeof(float));
}

// Half-spectrum real-to-complex FFT: takes N real samples in `in`, writes
// (N/2 + 1) interleaved (re, im) Hermitian bins (2*(N/2 + 1) floats) in `out`.
// Uses an N/2-point packed complex FFT with precomputed bitrev/twiddles.
inline void fft_r2c_half(const float* in, int N, float* out) {
    if (N <= 0) {
        return;
    }
    if (!fft_is_pow2(N)) {
        static thread_local core_tls::object<std::vector<float>> tls_full_out;
        std::vector<float>& full_out = *tls_full_out;
        if ((int)full_out.size() < 2 * N)
            full_out.resize((size_t)(2 * N));
        fft_nonpow2_r2c(in, N, full_out.data());
        std::memcpy(out, full_out.data(), (size_t)(2 * (N / 2 + 1)) * sizeof(float));
        return;
    }
    if (N == 1) {
        out[0] = in[0];
        out[1] = 0.0f;
        return;
    }
    if (N == 2) {
        out[0] = in[0] + in[1];
        out[1] = 0.0f;
        out[2] = in[0] - in[1];
        out[3] = 0.0f;
        return;
    }

    const int M = N >> 1;
    static thread_local core_tls::object<std::vector<float>> tls_scratch_re;
    std::vector<float>& scratch_re = *tls_scratch_re;
    static thread_local core_tls::object<std::vector<float>> tls_scratch_im;
    std::vector<float>& scratch_im = *tls_scratch_im;
    if ((int)scratch_re.size() < M) {
        scratch_re.resize((size_t)M);
        scratch_im.resize((size_t)M);
    }
    float* re = scratch_re.data();
    float* im = scratch_im.data();

    if (const detail::Power2Plan* plan = detail::get_plan(M)) {
        // Even samples to re, odd ones to im, in bit-reversed order.
        const int* br = plan->bitrev.data();
        for (int m = 0; m < M; m++) {
            const int dst = br[m];
            re[dst] = in[2 * m];
            im[dst] = in[2 * m + 1];
        }
        detail::fft_butterflies_with_plan(re, im, *plan);

        // Unpack the bins 0..M of the real transform.
        out[0] = re[0] + im[0];
        out[1] = 0.0f;
        out[2 * M] = re[0] - im[0];
        out[2 * M + 1] = 0.0f;

        const float* ur = plan->r2c_re.data();
        const float* ui = plan->r2c_im.data();
        const int M2 = M >> 1;
        for (int k = 1; k <= M2; k++) {
            const int m = M - k;
            const float rk = re[k], ik = im[k];
            const float rm = re[m], im_m = im[m];
            const float er = 0.5f * (rk + rm);
            const float ei = 0.5f * (ik - im_m);
            const float or_ = 0.5f * (ik + im_m);
            const float oi = 0.5f * (rm - rk);
            const float wr = ur[k], wi = ui[k];
            const float tr = or_ * wr - oi * wi;
            const float ti = or_ * wi + oi * wr;
            out[2 * k] = er + tr;
            out[2 * k + 1] = ei + ti;
            out[2 * m] = er - tr;
            out[2 * m + 1] = -ei + ti;
        }
        return;
    }

    // Fallback for N > 8192
    for (int m = 0; m < M; m++) {
        re[m] = in[2 * m];
        im[m] = in[2 * m + 1];
    }
    fft_radix2_inplace(re, im, M);
    out[0] = re[0] + im[0];
    out[1] = 0.0f;
    out[2 * M] = re[0] - im[0];
    out[2 * M + 1] = 0.0f;
    const double ustep = -2.0 * M_PI / (double)N;
    const int M2 = M >> 1;
    for (int k = 1; k <= M2; k++) {
        const int m = M - k;
        const float rk = re[k], ik = im[k];
        const float rm = re[m], im_m = im[m];
        const float er = 0.5f * (rk + rm);
        const float ei = 0.5f * (ik - im_m);
        const float or_ = 0.5f * (ik + im_m);
        const float oi = 0.5f * (rm - rk);
        const float wr = (float)std::cos(ustep * k);
        const float wi = (float)std::sin(ustep * k);
        const float tr = or_ * wr - oi * wi;
        const float ti = or_ * wi + oi * wr;
        out[2 * k] = er + tr;
        out[2 * k + 1] = ei + ti;
        out[2 * m] = er - tr;
        out[2 * m + 1] = -ei + ti;
    }
}

// N real samples -> 2*N interleaved (re, im) floats. Leaves `in` untouched and
// matches `core_mel::FftR2C`, which `core_mel::compute(...)` takes.
inline void fft_radix2_wrapper(const float* in, int N, float* out) {
    if (N <= 0) {
        return;
    }
    if (!fft_is_pow2(N)) {
        fft_nonpow2_r2c(in, N, out);
        return;
    }
    fft_r2c_half(in, N, out);
    const int half = N >> 1;
    for (int k = 1; k < half; k++) {
        out[2 * (N - k)] = out[2 * k];
        out[2 * (N - k) + 1] = -out[2 * k + 1];
    }
}

// The same with the older non-const signature.
inline void fft_radix2(float* in, int N, float* out) {
    fft_radix2_wrapper(in, N, out);
}

} // namespace core_fft

// src/core/mel.cpp — implementation of compute_log_mel().
// See src/core/mel.h for the interface contract.

#include "mel.h"

#include "fft.h"
#include "parallel_for.h"
#include "crispasr_env.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif
#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#if defined(__AVX__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(HAVE_BLAS)
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace core_mel {

std::vector<float> compute(const float* samples, int n_samples, const float* window_in, int win_length,
                           const float* mel_fb, int n_freqs, FftR2C fft, const Params& p, int& T_out) {
    const int n_fft = p.n_fft;
    const int hop = p.hop_length;
    const int nmels = p.n_mels;

    // -----------------------------------------------------------------
    // 1a. Optional pre-emphasis: y[0] = x[0]; y[i] = x[i] - α*x[i-1].
    //     NeMo applies this to the raw input before center-padding,
    //     so the high-pass filter sees the true first sample (not the
    //     zero pad) — see NeMo FilterbankFeatures.forward.
    // -----------------------------------------------------------------
    std::vector<float> preemph_in;
    std::vector<float> padded_in;
    const float* in_ptr;
    int in_len;

    // -----------------------------------------------------------------
    // 1b. Optional center-pad of the input by n_fft/2 on each side.
    // -----------------------------------------------------------------
    if (p.center_pad) {
        const int pad = n_fft / 2;
        padded_in.assign((size_t)(pad + n_samples + pad), 0.0f);
        float* dst = padded_in.data() + pad;
        if (p.preemph != 0.0f && n_samples > 0) {
            dst[0] = samples[0];
            const float a = p.preemph;
            for (int i = 1; i < n_samples; i++)
                dst[i] = samples[i] - a * samples[i - 1];
        } else if (n_samples > 0) {
            std::memcpy(dst, samples, (size_t)n_samples * sizeof(float));
        }
        const float* base_ptr = dst;
        if (p.center_pad_reflect) {
            // Reflect-pad matching PyTorch's torch.nn.functional.pad(x, (pad, pad), "reflect").
            // Left: padded[pad-1-i] = base_ptr[i+1] for i in [0, pad)
            for (int i = 0; i < pad; i++) {
                int src = (i + 1) < n_samples ? (i + 1) : n_samples - 1;
                padded_in[pad - 1 - i] = base_ptr[src];
            }
            // Right: padded[pad+n_samples+i] = base_ptr[n_samples-2-i] for i in [0, pad)
            for (int i = 0; i < pad; i++) {
                int src = (n_samples - 2 - i) >= 0 ? (n_samples - 2 - i) : 0;
                padded_in[pad + n_samples + i] = base_ptr[src];
            }
        }
        // else: zero-pad (padded_in already zero-initialized via resize)
        in_ptr = padded_in.data();
        in_len = (int)padded_in.size();
    } else {
        const float* base_ptr = samples;
        if (p.preemph != 0.0f && n_samples > 0) {
            preemph_in.resize((size_t)n_samples);
            preemph_in[0] = samples[0];
            const float a = p.preemph;
            for (int i = 1; i < n_samples; i++)
                preemph_in[i] = samples[i] - a * samples[i - 1];
            base_ptr = preemph_in.data();
        }
        in_ptr = base_ptr;
        in_len = n_samples;
    }

    // -----------------------------------------------------------------
    // 2. Build the STFT window, center-padded to n_fft if win_length is
    //    shorter. NeMo cluster stores a win_length-sized window; the
    //    HF cluster stores it already padded to n_fft. Both work: the
    //    center-pad is a no-op when win_length == n_fft.
    // -----------------------------------------------------------------
    std::vector<float> window(n_fft, 0.0f);
    {
        const int lpad = (n_fft - win_length) / 2;
        const int wn = std::min(win_length, n_fft);
        for (int i = 0; i < wn; i++)
            window[lpad + i] = window_in[i];
    }

    // -----------------------------------------------------------------
    // 3. STFT → power spectrum (stored [T, n_freqs] row-major).
    // -----------------------------------------------------------------
    int T = in_len >= n_fft ? (in_len - n_fft) / hop + 1 : 0;
    if (p.drop_last_frame && T > 0)
        T -= 1;
    // Optional even-T guarantee: when the remaining frame count is odd,
    // shift the window start by one hop to produce an even T. This is
    // what voxtral4b needs (it feeds the mel into a stride-2 conv).
    int t_start = 0;
    if (p.drop_first_frame_if_odd && T > 0 && (T % 2 != 0)) {
        T -= 1;
        t_start = 1;
    }
    if (T <= 0) {
        T_out = 0;
        return {};
    }

    const bool mel_timing = (std::getenv("CRISPASR_MEL_TIMING") != nullptr);
    // §176f: OpenMP-parallel STFT. Each frame's window-multiply + FFT + power
    // write touches only its own [t] row of `power` and thread-private scratch,
    // so the loop is data-race free and bit-identical to the serial path. It is
    // OPT-IN (CRISPASR_MEL_PARALLEL=1, default serial) because the `fft` callable
    // is supplied per backend (cohere_fft_r2c, glm_fft, voxtral_fft_wrapper, …)
    // and the parallel path is only safe when that callable is re-entrant. Flip
    // a backend to parallel-by-default once its fft is confirmed thread-safe
    // (audit: see Params::allow_parallel_stft) AND benched faster on the arch.
    // Measured (cohere, M1, 8 cores): warm STFT ~2.4× (43→18 ms / 800 frames).
    // Enabled by the global env var OR the per-backend Params flag.
    // #305: parallel STFT is now DEFAULT ON (opt out with CRISPASR_MEL_SERIAL=1).
    // The §176f OpenMP path was `#ifdef _OPENMP` only and AppleClang ships no
    // libomp → it was compiled out on macOS, so the win never reached this box;
    // the portable std::thread path below fixes that. CRISPASR_MEL_PARALLEL and
    // Params::allow_parallel_stft are kept for back-compat (now redundant).
    const bool mel_parallel = (std::getenv("CRISPASR_MEL_SERIAL") == nullptr);
    const auto t_stft0 = std::chrono::steady_clock::now();
    bool ran_parallel = false;

    const int T_final = (p.pad_to_T > 0 && p.pad_to_T > T) ? p.pad_to_T : T;

    auto apply_log = [&](float v) -> float {
        if (p.log_base == LogBase::None) {
            return v;
        }
        if (p.log_guard == LogGuard::MaxClip) {
            if (v < p.log_eps)
                v = p.log_eps;
            return (p.log_base == LogBase::Log10) ? std::log10(v) : std::log(v);
        } else {
            const float vv = v + p.log_eps;
            return (p.log_base == LogBase::Log10) ? std::log10(vv) : std::log(vv);
        }
    };

    // Scan mel_fb strictly within [0, n_freqs) to extract sparse [k_lo, k_hi) bands.
    std::vector<int> k_lo((size_t)nmels, n_freqs);
    std::vector<int> k_hi((size_t)nmels, 0);
    size_t total_nnz = 0;
    if (p.fb_layout == FbLayout::MelsFreqs) {
        for (int m = 0; m < nmels; m++) {
            const float* fb = mel_fb + (size_t)m * n_freqs;
            int lo = 0;
            while (lo < n_freqs && fb[lo] == 0.0f)
                lo++;
            int hi = n_freqs;
            while (hi > lo && fb[hi - 1] == 0.0f)
                hi--;
            k_lo[(size_t)m] = lo;
            k_hi[(size_t)m] = hi;
            total_nnz += (size_t)(hi - lo);
        }
    } else {
        for (int m = 0; m < nmels; m++) {
            int lo = 0;
            while (lo < n_freqs && mel_fb[(size_t)lo * nmels + m] == 0.0f)
                lo++;
            int hi = n_freqs;
            while (hi > lo && mel_fb[(size_t)(hi - 1) * nmels + m] == 0.0f)
                hi--;
            k_lo[(size_t)m] = lo;
            k_hi[(size_t)m] = hi;
            total_nnz += (size_t)(hi - lo);
        }
    }

    const bool use_half_r2c = (fft == core_fft::fft_radix2_wrapper);
    const size_t fft_out_len = use_half_r2c ? (size_t)(n_fft / 2 + 1) * 2 : (size_t)n_fft * 2;
    const bool use_magnitude = (p.spec_kind == SpecKind::Magnitude);

#if defined(HAVE_BLAS)
    const bool use_fused_sparse =
        (p.matmul == MatmulPrecision::Double) || (total_nnz * 4 < (size_t)nmels * (size_t)n_freqs);
#else
    const bool use_fused_sparse = true;
#endif

    std::vector<float> mel_tn((size_t)T_final * nmels, 0.0f);

    auto window_mul = [&](const float* frame, float* fft_in) {
        int n = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        for (; n + 3 < n_fft; n += 4) {
            float32x4_t vf = vld1q_f32(frame + n);
            float32x4_t vw = vld1q_f32(window.data() + n);
            vst1q_f32(fft_in + n, vmulq_f32(vf, vw));
        }
#elif defined(__AVX__)
        for (; n + 7 < n_fft; n += 8) {
            __m256 vf = _mm256_loadu_ps(frame + n);
            __m256 vw = _mm256_loadu_ps(window.data() + n);
            _mm256_storeu_ps(fft_in + n, _mm256_mul_ps(vf, vw));
        }
#elif defined(__SSE2__)
        for (; n + 3 < n_fft; n += 4) {
            __m128 vf = _mm_loadu_ps(frame + n);
            __m128 vw = _mm_loadu_ps(window.data() + n);
            _mm_storeu_ps(fft_in + n, _mm_mul_ps(vf, vw));
        }
#endif
        for (; n < n_fft; n++)
            fft_in[n] = frame[n] * window[n];
    };

    if (use_fused_sparse) {
        // Pack contiguous sparse weights when fb_layout == FreqsMels
        std::vector<float> fb_packed;
        std::vector<size_t> fb_off;
        if (p.fb_layout == FbLayout::FreqsMels) {
            fb_off.resize((size_t)nmels);
            fb_packed.resize(total_nnz);
            size_t cur_off = 0;
            for (int m = 0; m < nmels; m++) {
                fb_off[(size_t)m] = cur_off;
                const int lo = k_lo[(size_t)m];
                const int hi = k_hi[(size_t)m];
                for (int k = lo; k < hi; k++) {
                    fb_packed[cur_off++] = mel_fb[(size_t)k * nmels + m];
                }
            }
        }

        const bool use_mels_freqs = (p.fb_layout == FbLayout::MelsFreqs);
        const bool do_log = (p.log_base != LogBase::None);

        auto run_fused = [&](auto acc_zero) {
            using Acc = decltype(acc_zero);
            auto process_range = [&](int t0, int t1) {
                std::vector<float> fft_in((size_t)n_fft);
                std::vector<float> fft_out(fft_out_len);
                std::vector<float> power_row((size_t)n_freqs);
                for (int t = t0; t < t1; t++) {
                    const float* frame = in_ptr + (size_t)(t + t_start) * hop;
                    window_mul(frame, fft_in.data());
                    if (use_half_r2c) {
                        core_fft::fft_r2c_half(fft_in.data(), n_fft, fft_out.data());
                    } else {
                        fft(fft_in.data(), n_fft, fft_out.data());
                    }
                    const float* fo = fft_out.data();
                    float* pr = power_row.data();
                    if (use_magnitude) {
                        for (int k = 0; k < n_freqs; k++) {
                            const float re = fo[2 * k];
                            const float im = fo[2 * k + 1];
                            pr[k] = std::sqrt(re * re + im * im);
                        }
                    } else {
                        for (int k = 0; k < n_freqs; k++) {
                            const float re = fo[2 * k];
                            const float im = fo[2 * k + 1];
                            pr[k] = re * re + im * im;
                        }
                    }
                    float* mp = mel_tn.data() + (size_t)t * nmels;
                    for (int m = 0; m < nmels; m++) {
                        const int lo = k_lo[(size_t)m];
                        const int hi = k_hi[(size_t)m];
                        Acc s = 0;
                        if (lo < hi) {
                            if (use_mels_freqs) {
                                const float* fb = mel_fb + (size_t)m * n_freqs;
                                for (int k = lo; k < hi; k++)
                                    s += static_cast<Acc>(pr[k]) * static_cast<Acc>(fb[k]);
                            } else {
                                const float* fb = fb_packed.data() + fb_off[(size_t)m];
                                for (int k = lo; k < hi; k++)
                                    s += static_cast<Acc>(pr[k]) * static_cast<Acc>(fb[k - lo]);
                            }
                        }
                        const float v = (float)s;
                        mp[m] = do_log ? apply_log(v) : v;
                    }
                }
            };

            if (mel_parallel && T >= 128) {
                const unsigned hw = std::thread::hardware_concurrency();
                const int cap = p.n_threads > 0 ? p.n_threads : (int)((hw == 0) ? 1u : std::min(hw, 8u));
                ran_parallel = true;
                core_parallel::for_each_chunk_work(T, cap, (uint64_t)n_fft * 10ULL + total_nnz * 2ULL, 65536ULL,
                                                   process_range);
            } else {
                process_range(0, T);
            }
        };

        if (p.matmul == MatmulPrecision::Double) {
            run_fused(double{0});
        } else {
            run_fused(float{0.0f});
        }

        if (mel_timing) {
            const double stft_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stft0).count();
            int nthreads = 1;
            if (ran_parallel) {
                const unsigned hw = std::thread::hardware_concurrency();
                const int cap = p.n_threads > 0 ? p.n_threads : (int)((hw == 0) ? 1u : std::min(hw, 8u));
                nthreads = std::min(cap, T);
            }
            fprintf(stderr, "core_mel: STFT %d frames (n_fft=%d) %.2f ms [%d thread(s)%s]\n", T, n_fft, stft_ms,
                    nthreads, ran_parallel ? "" : ", serial");
            fprintf(stderr, "core_mel: projection %d frames %.3f ms [%d thread(s)]\n", T, 0.0, nthreads);
        }
    } else {
        // Dense BLAS path (only when HAVE_BLAS && MatmulPrecision::Float && filterbank >= 25% dense)
        std::vector<float> power((size_t)T * n_freqs, 0.0f);
        auto compute_range = [&](int t0, int t1) {
            std::vector<float> fft_in((size_t)n_fft);
            std::vector<float> fft_out(fft_out_len);
            for (int t = t0; t < t1; t++) {
                const float* frame = in_ptr + (size_t)(t + t_start) * hop;
                window_mul(frame, fft_in.data());
                if (use_half_r2c) {
                    core_fft::fft_r2c_half(fft_in.data(), n_fft, fft_out.data());
                } else {
                    fft(fft_in.data(), n_fft, fft_out.data());
                }
                float* prow = power.data() + (size_t)t * n_freqs;
                for (int k = 0; k < n_freqs; k++) {
                    const float re = fft_out[2 * k];
                    const float im = fft_out[2 * k + 1];
                    const float pw = re * re + im * im;
                    prow[k] = use_magnitude ? std::sqrt(pw) : pw;
                }
            }
        };

        if (mel_parallel && T >= 256) {
            const unsigned hw = std::thread::hardware_concurrency();
            const int cap = p.n_threads > 0 ? p.n_threads : (int)((hw == 0) ? 1u : std::min(hw, 8u));
            ran_parallel = true;
            core_parallel::for_each_chunk_work(T, cap, (uint64_t)n_fft * 10ULL, 65536ULL, compute_range);
        } else {
            compute_range(0, T);
        }

        if (mel_timing) {
            const double stft_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stft0).count();
            int nthreads = 1;
            if (ran_parallel) {
                const unsigned hw = std::thread::hardware_concurrency();
                const int cap = p.n_threads > 0 ? p.n_threads : (int)((hw == 0) ? 1u : std::min(hw, 8u));
                nthreads = std::min(cap, T);
            }
            fprintf(stderr, "core_mel: STFT %d frames (n_fft=%d) %.2f ms [%d thread(s)%s]\n", T, n_fft, stft_ms,
                    nthreads, ran_parallel ? "" : ", serial");
        }

        const auto t_projection0 = std::chrono::steady_clock::now();
#if defined(HAVE_BLAS)
        if (p.fb_layout == FbLayout::MelsFreqs) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, nmels, n_freqs, 1.0f, power.data(), n_freqs, mel_fb,
                        n_freqs, 0.0f, mel_tn.data(), nmels);
        } else {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, T, nmels, n_freqs, 1.0f, power.data(), n_freqs,
                        mel_fb, nmels, 0.0f, mel_tn.data(), nmels);
        }
#endif
        if (mel_timing) {
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_projection0).count();
            fprintf(stderr, "core_mel: projection %d frames %.3f ms [%d thread(s)]\n", T, ms, 1);
        }

        if (p.log_base != LogBase::None) {
            const size_t n_real = (size_t)T * nmels;
            if (mel_parallel && n_real >= 2048) {
                const unsigned hw = std::thread::hardware_concurrency();
                const int cap = p.n_threads > 0 ? p.n_threads : (int)((hw == 0) ? 1u : std::min(hw, 8u));
                core_parallel::for_each_chunk_work((int)n_real, cap, 1ULL, 16384ULL, [&](int i0, int i1) {
                    for (int i = i0; i < i1; i++) {
                        mel_tn[(size_t)i] = apply_log(mel_tn[(size_t)i]);
                    }
                });
            } else {
                for (size_t i = 0; i < n_real; i++) {
                    mel_tn[i] = apply_log(mel_tn[i]);
                }
            }
        }
    }

    // -----------------------------------------------------------------
    // 6. Optional right-pad in LOG space with log_guard(0).
    // -----------------------------------------------------------------
    if (T_final > T) {
        const float pad_val = apply_log(0.0f);
        std::fill(mel_tn.begin() + (size_t)T * nmels, mel_tn.end(), pad_val);
    }
    T_out = T_final;

    // -----------------------------------------------------------------
    // 7. Normalization
    // -----------------------------------------------------------------
    switch (p.norm) {
    case Normalization::PerFeatureZ: {
        const int denom = (T_final > 1) ? (T_final - 1) : 1;
        auto norm_range = [&](int m0, int m1) {
            int m = m0;
            // Contiguous 8-band strip tiling: streams mel_tn sequentially across t
            // while keeping strictly ascending t double accumulation (0-bit parity).
            for (; m + 7 < m1; m += 8) {
                double sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int t = 0; t < T_final; t++) {
                    const float* row = mel_tn.data() + (size_t)t * nmels + m;
                    for (int k = 0; k < 8; k++)
                        sum[k] += (double)row[k];
                }
                double mean[8];
                for (int k = 0; k < 8; k++)
                    mean[k] = sum[k] / T_final;

                double sq[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int t = 0; t < T_final; t++) {
                    const float* row = mel_tn.data() + (size_t)t * nmels + m;
                    for (int k = 0; k < 8; k++) {
                        const double d = (double)row[k] - mean[k];
                        sq[k] += d * d;
                    }
                }

                float inv_std[8];
                for (int k = 0; k < 8; k++) {
                    float std_val = std::sqrt((float)(sq[k] / denom));
                    if (!(std_val == std_val))
                        std_val = 0.0f;
                    std_val += 1e-5f;
                    inv_std[k] = 1.0f / std_val;
                }

#if defined(__SSE2__)
                const __m128d vm0 = _mm_loadu_pd(mean + 0);
                const __m128d vm1 = _mm_loadu_pd(mean + 2);
                const __m128d vm2 = _mm_loadu_pd(mean + 4);
                const __m128d vm3 = _mm_loadu_pd(mean + 6);
                const __m128 vi0 = _mm_loadu_ps(inv_std + 0);
                const __m128 vi1 = _mm_loadu_ps(inv_std + 4);
                for (int t = 0; t < T_final; t++) {
                    float* row = mel_tn.data() + (size_t)t * nmels + m;
                    __m128 x0 = _mm_loadu_ps(row + 0);
                    __m128 x1 = _mm_loadu_ps(row + 4);
                    __m128d d0 = _mm_sub_pd(_mm_cvtps_pd(x0), vm0);
                    __m128d d1 = _mm_sub_pd(_mm_cvtps_pd(_mm_movehl_ps(x0, x0)), vm1);
                    __m128d d2 = _mm_sub_pd(_mm_cvtps_pd(x1), vm2);
                    __m128d d3 = _mm_sub_pd(_mm_cvtps_pd(_mm_movehl_ps(x1, x1)), vm3);
                    __m128 f0 = _mm_movelh_ps(_mm_cvtpd_ps(d0), _mm_cvtpd_ps(d1));
                    __m128 f1 = _mm_movelh_ps(_mm_cvtpd_ps(d2), _mm_cvtpd_ps(d3));
                    _mm_storeu_ps(row + 0, _mm_mul_ps(f0, vi0));
                    _mm_storeu_ps(row + 4, _mm_mul_ps(f1, vi1));
                }
#else
                for (int t = 0; t < T_final; t++) {
                    float* row = mel_tn.data() + (size_t)t * nmels + m;
                    for (int k = 0; k < 8; k++)
                        row[k] = (float)((double)row[k] - mean[k]) * inv_std[k];
                }
#endif
            }
            for (; m < m1; m++) {
                double sum = 0.0, sq = 0.0;
                for (int t = 0; t < T_final; t++)
                    sum += mel_tn[(size_t)t * nmels + m];
                const double mean = sum / T_final;
                for (int t = 0; t < T_final; t++) {
                    const double d = mel_tn[(size_t)t * nmels + m] - mean;
                    sq += d * d;
                }
                float std_val = std::sqrt((float)(sq / denom));
                if (!(std_val == std_val))
                    std_val = 0.0f;
                std_val += 1e-5f;
                const float inv_std = 1.0f / std_val;
                for (int t = 0; t < T_final; t++) {
                    mel_tn[(size_t)t * nmels + m] = (float)(mel_tn[(size_t)t * nmels + m] - mean) * inv_std;
                }
            }
        };

        if (mel_parallel) {
            const unsigned hw = std::thread::hardware_concurrency();
            const int cap = p.n_threads > 0 ? p.n_threads : (int)((hw == 0) ? 1u : std::min(hw, 8u));
            core_parallel::for_each_chunk_work(nmels, cap, (uint64_t)T_final * 3ULL, 16384ULL, norm_range);
        } else {
            norm_range(0, nmels);
        }
        break;
    }
    case Normalization::GlobalClipMax: {
        float mx = -1e30f;
        if (p.clip_percentile > 0.0f && p.clip_percentile < 100.0f) {
            // Linear interpolation between the closest ranks, as numpy.percentile.
            std::vector<float> v(mel_tn.begin(), mel_tn.begin() + (size_t)T * nmels);
            const double pos = (double)p.clip_percentile / 100.0 * (double)(v.size() - 1);
            const size_t lo = (size_t)pos;
            std::nth_element(v.begin(), v.begin() + lo, v.end());
            mx = v[lo];
            if (lo + 1 < v.size())
                mx += (float)(pos - (double)lo) * (*std::min_element(v.begin() + lo + 1, v.end()) - v[lo]);
        } else {
            for (size_t i = 0; i < mel_tn.size(); i++)
                if (mel_tn[i] > mx)
                    mx = mel_tn[i];
        }
        const float floor_v = mx - 8.0f;
        for (size_t i = 0; i < mel_tn.size(); i++) {
            float v = mel_tn[i];
            if (v < floor_v)
                v = floor_v;
            mel_tn[i] = (v + 4.0f) / 4.0f;
        }
        break;
    }
    case Normalization::GlobalClipFixed: {
        const float floor_v = p.fixed_max - 8.0f;
        for (size_t i = 0; i < mel_tn.size(); i++) {
            float v = mel_tn[i];
            if (v < floor_v)
                v = floor_v;
            mel_tn[i] = (v + 4.0f) / 4.0f;
        }
        break;
    }
    case Normalization::None:
        // Raw log-mel — no post-log normalization. Gemma4 uses this.
        break;
    }

    // -----------------------------------------------------------------
    // 8. Optional frame stacking (TimeMels only).
    //    Collapses `stacked_frames` consecutive rows into one wider row.
    //    Because mel_tn is already row-major [T_final, n_mels] and the
    //    output layout keeps rows contiguous, stacking is a pure memory
    //    reinterpret: drop any trailing frames that don't fill a full
    //    group, then pretend the buffer is [T_final / s, n_mels * s].
    // -----------------------------------------------------------------
    if (p.stacked_frames > 1 && p.layout == Layout::TimeMels) {
        const int s = p.stacked_frames;
        const int T_stacked = T_final / s;
        if (T_stacked > 0) {
            mel_tn.resize((size_t)T_stacked * s * nmels);
        } else {
            mel_tn.clear();
        }
        T_out = T_stacked;
    }

    // -----------------------------------------------------------------
    // 9. Output layout
    // -----------------------------------------------------------------
    if (p.layout == Layout::TimeMels) {
        return mel_tn;
    }

    // Transpose to (n_mels, T_final) row-major.
    std::vector<float> out((size_t)nmels * T_final, 0.0f);
    if (mel_parallel && (size_t)nmels * T_final >= 2048) {
        const unsigned hw = std::thread::hardware_concurrency();
        const int cap = p.n_threads > 0 ? p.n_threads : (int)((hw == 0) ? 1u : std::min(hw, 8u));
        core_parallel::for_each_chunk(nmels, cap, [&](int m0, int m1) {
            for (int m = m0; m < m1; m++) {
                for (int t = 0; t < T_final; t++) {
                    out[(size_t)m * T_final + t] = mel_tn[(size_t)t * nmels + m];
                }
            }
        });
    } else {
        for (int t = 0; t < T_final; t++) {
            for (int m = 0; m < nmels; m++) {
                out[(size_t)m * T_final + t] = mel_tn[(size_t)t * nmels + m];
            }
        }
    }
    return out;
}

std::vector<float> build_htk_fb(int sr, int n_fft, int n_mels, float fmin, float fmax, FbLayout layout) {
    const int n_freqs = n_fft / 2 + 1;
    if (fmax <= 0.0f)
        fmax = (float)sr * 0.5f;
    auto hz2mel = [](float hz) { return 2595.0f * std::log10(1.0f + hz / 700.0f); };
    auto mel2hz = [](float m) { return 700.0f * (std::pow(10.0f, m / 2595.0f) - 1.0f); };
    const float ml = hz2mel(fmin);
    const float mh = hz2mel(fmax);
    std::vector<float> centers((size_t)n_mels + 2);
    for (int i = 0; i < n_mels + 2; i++)
        centers[i] = mel2hz(ml + (mh - ml) * (float)i / (float)(n_mels + 1));

    std::vector<float> fb((size_t)n_mels * n_freqs, 0.0f);
    for (int m = 0; m < n_mels; m++) {
        const float lo = centers[m];
        const float md = centers[m + 1];
        const float hi = centers[m + 2];
        for (int k = 0; k < n_freqs; k++) {
            const float f = (float)k * (float)sr / (float)n_fft;
            float w = 0.0f;
            if (f >= lo && f <= md && md > lo)
                w = (f - lo) / (md - lo);
            else if (f >= md && f <= hi && hi > md)
                w = (hi - f) / (hi - md);
            if (w < 0.0f)
                w = 0.0f;
            if (layout == FbLayout::MelsFreqs)
                fb[(size_t)m * n_freqs + k] = w;
            else
                fb[(size_t)k * n_mels + m] = w;
        }
    }
    return fb;
}

std::vector<float> build_slaney_fb(int sr, int n_fft, int n_mels, float fmin, float fmax, FbLayout layout) {
    const int n_freqs = n_fft / 2 + 1;
    if (fmax <= 0.0f)
        fmax = (float)sr * 0.5f;

    // Slaney mel scale: linear below 1 kHz at f_sp = 200/3 Hz/mel, log
    // above 1 kHz with logstep = ln(6.4)/27. Matches librosa's
    // `mel_to_hz(..., htk=False)` exactly.
    const float f_sp = 200.0f / 3.0f;
    const float min_log_hz = 1000.0f;
    const float min_log_mel = min_log_hz / f_sp; // = 15
    const float logstep = std::log(6.4f) / 27.0f;
    auto hz2mel = [&](float hz) -> float {
        if (hz >= min_log_hz)
            return min_log_mel + std::log(hz / min_log_hz) / logstep;
        return hz / f_sp;
    };
    auto mel2hz = [&](float m) -> float {
        if (m >= min_log_mel)
            return min_log_hz * std::exp(logstep * (m - min_log_mel));
        return f_sp * m;
    };

    const float ml = hz2mel(fmin);
    const float mh = hz2mel(fmax);
    std::vector<float> centers((size_t)n_mels + 2);
    for (int i = 0; i < n_mels + 2; i++)
        centers[i] = mel2hz(ml + (mh - ml) * (float)i / (float)(n_mels + 1));

    std::vector<float> fb((size_t)n_mels * n_freqs, 0.0f);
    for (int m = 0; m < n_mels; m++) {
        const float lo = centers[m];
        const float md = centers[m + 1];
        const float hi = centers[m + 2];
        // Slaney area normalization: 2 / (f_hi - f_lo). Each triangle's
        // weights get scaled so its integral is approximately constant.
        // librosa applies this when norm='slaney' (its default).
        const float enorm = (hi > lo) ? (2.0f / (hi - lo)) : 0.0f;
        for (int k = 0; k < n_freqs; k++) {
            const float f = (float)k * (float)sr / (float)n_fft;
            float w = 0.0f;
            if (f >= lo && f <= md && md > lo)
                w = (f - lo) / (md - lo);
            else if (f >= md && f <= hi && hi > md)
                w = (hi - f) / (hi - md);
            if (w < 0.0f)
                w = 0.0f;
            w *= enorm;
            if (layout == FbLayout::MelsFreqs)
                fb[(size_t)m * n_freqs + k] = w;
            else
                fb[(size_t)k * n_mels + m] = w;
        }
    }
    return fb;
}

int restore_rounded_frontend(std::vector<float>& window, std::vector<float>& mel_fb, int sr, int n_fft, int n_mels) {
    // bf16 keeps 8 significant bits: rounded to nearest, at most 2^-8 relative. The margin covers our own float32 error.
    auto restore = [](std::vector<float>& have, const std::vector<float>& exact) {
        if (have.empty() || have.size() != exact.size())
            return 0;
        const float peak = *std::max_element(exact.begin(), exact.end());
        for (size_t i = 0; i < have.size(); i++)
            if (!(std::fabs(have[i] - exact[i]) <= exact[i] / 250.0f + 1e-5f * peak))
                return 0;
        have = exact;
        return 1;
    };
    std::vector<float> hann(window.size());
    for (size_t i = 0; i < hann.size() && hann.size() > 1; i++)
        hann[i] = (float)(0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * (double)i / (double)(hann.size() - 1)));
    return restore(window, hann) + restore(mel_fb, build_slaney_fb(sr, n_fft, n_mels, 0.0f, (float)sr * 0.5f));
}

} // namespace core_mel

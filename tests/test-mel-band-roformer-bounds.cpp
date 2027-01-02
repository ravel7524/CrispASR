// Model-free bounds & memory-safety regression tests for Mel-Band RoFormer.
#include <catch2/catch_test_macros.hpp>

#include "ggml.h"
#include "gguf.h"
#include "mel_band_roformer.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

struct TempModel {
    std::string path;

    TempModel() {
        path = (std::filesystem::temp_directory_path() /
                ("mel-band-roformer-bounds-" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf"))
                   .string();

        gguf_context* meta = gguf_init_empty();
        REQUIRE(meta != nullptr);

        gguf_set_val_str(meta, "general.architecture", "mel-band-roformer");
        gguf_set_val_u32(meta, "mel-band-roformer.dim", 4);
        gguf_set_val_u32(meta, "mel-band-roformer.depth", 1);
        gguf_set_val_u32(meta, "mel-band-roformer.heads", 1);
        gguf_set_val_u32(meta, "mel-band-roformer.dim_head", 4);
        gguf_set_val_u32(meta, "mel-band-roformer.num_bands", 1);
        gguf_set_val_u32(meta, "mel-band-roformer.num_stems", 1);
        gguf_set_val_u32(meta, "mel-band-roformer.time_transformer_depth", 1);
        gguf_set_val_u32(meta, "mel-band-roformer.freq_transformer_depth", 1);
        gguf_set_val_u32(meta, "mel-band-roformer.mask_estimator_depth", 2);
        gguf_set_val_u32(meta, "mel-band-roformer.stereo", 1);
        gguf_set_val_u32(meta, "mel-band-roformer.audio_channels", 2);
        gguf_set_val_u32(meta, "mel-band-roformer.sample_rate", 16);
        gguf_set_val_u32(meta, "mel-band-roformer.chunk_size", 16);
        gguf_set_val_u32(meta, "mel-band-roformer.stft_n_fft", 16);
        gguf_set_val_u32(meta, "mel-band-roformer.stft_hop_length", 4);
        gguf_set_val_u32(meta, "mel-band-roformer.stft_win_length", 16);
        gguf_set_val_u32(meta, "mel-band-roformer.stft_normalized", 0);

        const size_t mem = 4 * 1024 * 1024;
        ggml_init_params gparams = {mem, nullptr, false};
        ggml_context* gctx = ggml_init(gparams);
        REQUIRE(gctx != nullptr);

        auto add_i32 = [&](const char* name, const std::vector<int32_t>& vals) {
            ggml_tensor* t = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, (int64_t)vals.size());
            ggml_set_name(t, name);
            std::memcpy(t->data, vals.data(), vals.size() * sizeof(int32_t));
            gguf_add_tensor(meta, t);
        };

        auto add_f32_1d = [&](const char* name, int64_t n0, float fill) {
            ggml_tensor* t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, n0);
            ggml_set_name(t, name);
            float* p = (float*)t->data;
            for (int64_t i = 0; i < n0; ++i)
                p[i] = fill;
            gguf_add_tensor(meta, t);
        };

        auto add_f32_2d = [&](const char* name, int64_t n0, int64_t n1, float base) {
            ggml_tensor* t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n0, n1);
            ggml_set_name(t, name);
            float* p = (float*)t->data;
            for (int64_t i = 0; i < n0 * n1; ++i)
                p[i] = base * (float)((i % 7) - 3) * 0.25f;
            gguf_add_tensor(meta, t);
        };

        add_i32("aux.freq_indices", {0, 1});
        add_i32("aux.num_bands_per_freq", std::vector<int32_t>(9, 1));
        add_i32("aux.num_freqs_per_band", {1});

        add_f32_1d("band_split.to_features.0.0.gamma", 4, 1.0f);
        add_f32_2d("band_split.to_features.0.1.weight", 4, 4, 0.2f);
        add_f32_1d("band_split.to_features.0.1.bias", 4, 0.05f);

        for (int axis = 0; axis < 2; ++axis) {
            const std::string pre = "layers.0." + std::to_string(axis) + ".";
            add_f32_1d((pre + "norm.gamma").c_str(), 4, 1.0f);
            const std::string bpre = pre + "layers.0.";
            add_f32_1d((bpre + "0.norm.gamma").c_str(), 4, 1.0f);
            add_f32_2d((bpre + "0.to_qkv.weight").c_str(), 4, 12, 0.1f);
            add_f32_2d((bpre + "0.to_gates.weight").c_str(), 4, 1, 0.1f);
            add_f32_1d((bpre + "0.to_gates.bias").c_str(), 1, 0.0f);
            add_f32_2d((bpre + "0.to_out.0.weight").c_str(), 4, 4, 0.1f);
            add_f32_1d((bpre + "1.net.0.gamma").c_str(), 4, 1.0f);
            add_f32_2d((bpre + "1.net.1.weight").c_str(), 4, 4, 0.1f);
            add_f32_1d((bpre + "1.net.1.bias").c_str(), 4, 0.0f);
            add_f32_2d((bpre + "1.net.4.weight").c_str(), 4, 4, 0.1f);
            add_f32_1d((bpre + "1.net.4.bias").c_str(), 4, 0.0f);
        }

        add_f32_2d("mask_estimators.0.to_freqs.0.0.0.weight", 4, 4, 0.2f);
        add_f32_1d("mask_estimators.0.to_freqs.0.0.0.bias", 4, 0.1f);
        add_f32_2d("mask_estimators.0.to_freqs.0.0.2.weight", 4, 4, 0.2f);
        add_f32_1d("mask_estimators.0.to_freqs.0.0.2.bias", 4, 0.1f);
        add_f32_2d("mask_estimators.0.to_freqs.0.0.4.weight", 4, 8, 0.2f);
        add_f32_1d("mask_estimators.0.to_freqs.0.0.4.bias", 8, 0.0f);

        const bool ok = gguf_write_to_file(meta, path.c_str(), false);
        ggml_free(gctx);
        gguf_free(meta);
        REQUIRE(ok);
    }

    ~TempModel() { std::remove(path.c_str()); }
};

mel_band_roformer_context* load_cpu_model(const std::string& path) {
    mel_band_roformer_params p = mel_band_roformer_default_params();
    p.use_gpu = false;
    p.n_threads = 1;
    p.segment_seconds = 0;
    p.no_segment = false;
    mel_band_roformer_context* ctx = mel_band_roformer_init_from_file(path.c_str(), p);
    REQUIRE(ctx != nullptr);
    return ctx;
}

void check_finite_result(const mel_band_roformer_result* r, int expected_samples) {
    REQUIRE(r != nullptr);
    REQUIRE(r->n_sources == 2);
    REQUIRE(r->n_channels == 2);
    REQUIRE(r->n_samples == expected_samples);
    const size_t n = (size_t)r->n_channels * r->n_samples;
    for (int s = 0; s < r->n_sources; ++s) {
        REQUIRE(r->sources[s] != nullptr);
        for (size_t i = 0; i < n; ++i)
            REQUIRE(std::isfinite(r->sources[s][i]));
    }
}

} // namespace

TEST_CASE("mel_band_roformer segmented mono matches upmixed stereo", "[unit][mel-band][bounds]") {
    TempModel model;
    mel_band_roformer_context* ctx = load_cpu_model(model.path);

    const int n_samples = 24; // > chunk_size (16), triggers segmented path
    std::vector<float> mono((size_t)n_samples);
    std::vector<float> stereo((size_t)n_samples * 2);
    for (int i = 0; i < n_samples; ++i) {
        const float v = std::sin(0.37f * (float)i) * 0.5f;
        mono[(size_t)i] = v;
        stereo[(size_t)i * 2 + 0] = v;
        stereo[(size_t)i * 2 + 1] = v;
    }

    mel_band_roformer_result* r_mono = mel_band_roformer_separate(ctx, mono.data(), n_samples, 1);
    check_finite_result(r_mono, n_samples);
    mel_band_roformer_result* r_stereo = mel_band_roformer_separate(ctx, stereo.data(), n_samples, 2);
    check_finite_result(r_stereo, n_samples);

    const size_t nf = (size_t)n_samples * 2;
    for (int s = 0; s < 2; ++s)
        for (size_t i = 0; i < nf; ++i)
            CHECK(r_mono->sources[s][i] == r_stereo->sources[s][i]);

    mel_band_roformer_result_free(r_mono);
    mel_band_roformer_result_free(r_stereo);
    mel_band_roformer_free(ctx);
}

TEST_CASE("mel_band_roformer segmented multi-channel uses channels 0 and 1", "[unit][mel-band][bounds]") {
    TempModel model;
    mel_band_roformer_context* ctx = load_cpu_model(model.path);

    const int n_samples = 24;
    const int in_ch = 6;
    std::vector<float> multi((size_t)n_samples * in_ch);
    std::vector<float> stereo((size_t)n_samples * 2);
    for (int i = 0; i < n_samples; ++i) {
        for (int c = 0; c < in_ch; ++c)
            multi[(size_t)i * in_ch + c] = std::sin(0.29f * (float)i + 0.7f * (float)c) * 0.4f;
        stereo[(size_t)i * 2 + 0] = multi[(size_t)i * in_ch + 0];
        stereo[(size_t)i * 2 + 1] = multi[(size_t)i * in_ch + 1];
    }

    mel_band_roformer_result* r_multi = mel_band_roformer_separate(ctx, multi.data(), n_samples, in_ch);
    check_finite_result(r_multi, n_samples);
    mel_band_roformer_result* r_stereo = mel_band_roformer_separate(ctx, stereo.data(), n_samples, 2);
    check_finite_result(r_stereo, n_samples);

    const size_t nf = (size_t)n_samples * 2;
    for (int s = 0; s < 2; ++s)
        for (size_t i = 0; i < nf; ++i)
            CHECK(r_multi->sources[s][i] == r_stereo->sources[s][i]);

    mel_band_roformer_result_free(r_multi);
    mel_band_roformer_result_free(r_stereo);
    mel_band_roformer_free(ctx);
}

TEST_CASE("mel_band_roformer handles short stereo clips without reflect_pad OOB", "[unit][mel-band][bounds]") {
    TempModel model;
    mel_band_roformer_context* ctx = load_cpu_model(model.path);

    for (int n_samples : {1, 2, 4, 8}) {
        std::vector<float> stereo((size_t)n_samples * 2);
        for (size_t i = 0; i < stereo.size(); ++i)
            stereo[i] = 0.25f * std::cos(0.41f * (float)i);
        mel_band_roformer_result* r = mel_band_roformer_separate(ctx, stereo.data(), n_samples, 2);
        check_finite_result(r, n_samples);
        mel_band_roformer_result_free(r);
    }

    mel_band_roformer_free(ctx);
}

TEST_CASE("mel_band_roformer rejects invalid channel counts", "[unit][mel-band][bounds]") {
    TempModel model;
    mel_band_roformer_context* ctx = load_cpu_model(model.path);
    const std::vector<float> pcm(48, 0.1f);
    CHECK(mel_band_roformer_separate(ctx, pcm.data(), 24, 0) == nullptr);
    CHECK(mel_band_roformer_separate(ctx, pcm.data(), 24, -1) == nullptr);
    mel_band_roformer_free(ctx);
}

TEST_CASE("mel_band_roformer reflect_pad matches periodic triangle reflection", "[unit][mel-band][bounds]") {
    auto expected_index = [](int n, int k) -> int {
        const int64_t p = 2 * (int64_t)(n - 1);
        int64_t r = (int64_t)k % p;
        if (r < 0)
            r += p;
        if (r >= n)
            r = p - r;
        return (int)r;
    };

    std::vector<float> out;

    // Null input and non-positive pad edge cases.
    mel_band_roformer_test::test_reflect_pad(nullptr, 0, -1, out);
    CHECK(out.empty());
    mel_band_roformer_test::test_reflect_pad(nullptr, 8, 0, out);
    CHECK(out.empty());
    mel_band_roformer_test::test_reflect_pad(nullptr, 0, 1024, out);
    REQUIRE(out.size() == 2048u);
    for (float v : out)
        CHECK(v == 0.0f);

    for (int n : {0, 1, 2, 3, 16, 1024, 1025, 4096}) {
        std::vector<float> x((size_t)n);
        for (int i = 0; i < n; ++i)
            x[(size_t)i] = (float)(i * 3 - 5) * 0.125f;

        for (int pad : {-1, 0, 1024}) {
            mel_band_roformer_test::test_reflect_pad(x.data(), n, pad, out);
            if (pad <= 0) {
                REQUIRE(out.size() == (size_t)n);
                CHECK(out == x);
                continue;
            }
            if (n == 0) {
                REQUIRE(out.size() == (size_t)2 * (size_t)pad);
                for (float v : out)
                    CHECK(v == 0.0f);
                continue;
            }
            REQUIRE(out.size() == (size_t)n + 2 * (size_t)pad);
            if (n == 1) {
                for (float v : out)
                    CHECK(v == x[0]);
                continue;
            }
            for (int i = 0; i < pad; ++i)
                CHECK(out[(size_t)i] == x[(size_t)expected_index(n, i - pad)]);
            for (int i = 0; i < n; ++i)
                CHECK(out[(size_t)pad + (size_t)i] == x[(size_t)i]);
            for (int i = 0; i < pad; ++i)
                CHECK(out[(size_t)pad + (size_t)n + (size_t)i] == x[(size_t)expected_index(n, n + i)]);

            // Bit-for-bit identity with the pre-fix direct formula whenever n > pad.
            if (n > pad) {
                for (int i = 0; i < pad; ++i) {
                    CHECK(out[(size_t)i] == x[(size_t)(pad - i)]);
                    CHECK(out[(size_t)pad + (size_t)n + (size_t)i] == x[(size_t)(n - 2 - i)]);
                }
            }
        }
    }
}

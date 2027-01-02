/*
 * test-audio-formats.cpp — Catch2 tests for crispasr_audio_load with
 * extended format support: AU/SND (µ-law), AMR-NB, WebM (Opus).
 *
 * Each format is decoded via the crispasr_audio_load C ABI and compared
 * against the WAV reference (jfk.wav) decoded through the same path.
 * Lossy codecs won't be bit-exact; we check length similarity, non-silence,
 * and cross-correlation above a threshold.
 */

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

// The C ABI under test — declared in crispasr.h, but we forward-declare to
// avoid pulling the full header into a test TU that doesn't need it.
extern "C" int crispasr_audio_load(const char* path, float** out_pcm, int* out_samples, int* out_sample_rate);
extern "C" int crispasr_audio_load_stereo(const char* path, float** out_left, float** out_right, int* out_samples,
                                          int* out_sample_rate, int* out_channels);
extern "C" void crispasr_audio_free(float* pcm);

// Header-only WAV reader used directly by the indextts/voxcpm2 --voice paths
// (crispasr_audio_load routes WAV through miniaudio, not this), so its own
// malicious-size clamp needs a direct test.
#include "core/mp4_box.h"
#include "core/wav_reader.h"

// setenv/unsetenv are POSIX; MSVC and MinGW need the shim.
#include "portable_env.h"

// ── helpers ──────────────────────────────────────────────────────────

#ifndef SAMPLES_DIR
#define SAMPLES_DIR "."
#endif

static std::string sample(const char* name) {
    return std::string(SAMPLES_DIR) + "/" + name;
}

// Normalised cross-correlation between two float signals (peak over ±lag window).
static double cross_correlation(const float* a, int na, const float* b, int nb,
                                int max_lag = 480 /* 30 ms at 16 kHz */) {
    int n = std::min(na, nb);
    if (n == 0)
        return 0.0;

    double ea = 0, eb = 0;
    for (int i = 0; i < n; ++i) {
        ea += (double)a[i] * a[i];
        eb += (double)b[i] * b[i];
    }
    double norm = std::sqrt(ea * eb);
    if (norm < 1e-12)
        return 0.0;

    double best = -1.0;
    for (int lag = -max_lag; lag <= max_lag; ++lag) {
        double sum = 0;
        for (int i = 0; i < n; ++i) {
            int j = i + lag;
            if (j < 0 || j >= n)
                continue;
            sum += (double)a[i] * b[j];
        }
        double cc = sum / norm;
        if (cc > best)
            best = cc;
    }
    return best;
}

// Check that a signal is not silent.
static bool has_energy(const float* pcm, int n, double min_rms = 0.001) {
    if (n == 0)
        return false;
    double sum_sq = 0;
    for (int i = 0; i < n; ++i)
        sum_sq += (double)pcm[i] * pcm[i];
    return std::sqrt(sum_sq / n) >= min_rms;
}

// ── reference loader ─────────────────────────────────────────────────

struct AudioRef {
    float* pcm = nullptr;
    int samples = 0;
    int sample_rate = 0;

    ~AudioRef() {
        if (pcm)
            crispasr_audio_free(pcm);
    }
};

static AudioRef load_ref() {
    AudioRef ref;
    int rc = crispasr_audio_load(sample("jfk.wav").c_str(), &ref.pcm, &ref.samples, &ref.sample_rate);
    REQUIRE(rc == 0);
    REQUIRE(ref.pcm != nullptr);
    REQUIRE(ref.samples > 100000); // ~11s at 16kHz
    REQUIRE(ref.sample_rate == 16000);
    return ref;
}

// ── test cases ───────────────────────────────────────────────────────

TEST_CASE("crispasr_audio_load decodes WAV reference", "[audio][unit]") {
    auto ref = load_ref();
    REQUIRE(has_energy(ref.pcm, ref.samples));
}

TEST_CASE("crispasr_audio_load decodes AU (µ-law)", "[audio][unit][au]") {
    auto ref = load_ref();

    float* pcm = nullptr;
    int samples = 0, rate = 0;
    int rc = crispasr_audio_load(sample("jfk.au").c_str(), &pcm, &samples, &rate);
    REQUIRE(rc == 0);
    REQUIRE(pcm != nullptr);
    REQUIRE(rate == 16000);
    REQUIRE(has_energy(pcm, samples));

    // Length within 5% of reference (lossy + resample)
    double ratio = (double)samples / ref.samples;
    INFO("AU length ratio: " << ratio);
    REQUIRE(ratio > 0.90);
    REQUIRE(ratio < 1.10);

    // Cross-correlation — µ-law at 8kHz is lossy, 0.70 is reasonable
    double cc = cross_correlation(ref.pcm, ref.samples, pcm, samples);
    INFO("AU cross-correlation: " << cc);
    REQUIRE(cc > 0.70);

    crispasr_audio_free(pcm);
}

// Regression: a crafted Sun-AU header must not drive an unbounded allocation
// or an out-of-bounds read. crispasr_au_decode now clamps data_size to the
// real file size and rejects a data_offset past EOF. Pre-fix, section 1
// allocated ~4 GB from the untrusted data_size (DoS / unhandled bad_alloc)
// and section 2 underflowed end-cur into a huge size_t. We only require the
// process to survive and behave sanely — under ASan this also proves no OOB.
TEST_CASE("crispasr_audio_load rejects malicious AU sizes without over-allocating", "[audio][unit][au]") {
    auto put_be32 = [](std::vector<uint8_t>& b, uint32_t v) {
        b.push_back((uint8_t)(v >> 24));
        b.push_back((uint8_t)(v >> 16));
        b.push_back((uint8_t)(v >> 8));
        b.push_back((uint8_t)v);
    };
    auto write_file = [](const char* p, const std::vector<uint8_t>& bytes) {
        FILE* f = std::fopen(p, "wb");
        REQUIRE(f != nullptr);
        std::fwrite(bytes.data(), 1, bytes.size(), f);
        std::fclose(f);
    };
    const char* path = "crispasr_au_regression_tmp.au";

    SECTION("data_size claims ~4 GB in a tiny file") {
        std::vector<uint8_t> b;
        put_be32(b, 0x2e736e64u); // ".snd"
        put_be32(b, 24);          // data_offset
        put_be32(b, 0xFFFFFFFEu); // data_size ~4 GB (not the 0xFFFFFFFF sentinel)
        put_be32(b, 1);           // encoding = µ-law
        put_be32(b, 8000);        // sample_rate
        put_be32(b, 1);           // channels
        for (int i = 0; i < 8; i++)
            b.push_back(0x7F); // 8 bytes of audio
        write_file(path, b);

        float* pcm = nullptr;
        int samples = 0, rate = 0;
        // Must return without a 4 GB allocation; result is a tiny clip or an error.
        int rc = crispasr_audio_load(path, &pcm, &samples, &rate);
        if (rc == 0) {
            CHECK(samples < 1000);
            crispasr_audio_free(pcm);
        }
    }

    SECTION("data_offset past EOF (size_t underflow path)") {
        std::vector<uint8_t> b;
        put_be32(b, 0x2e736e64u);
        put_be32(b, 0xFFFFFF00u); // data_offset far past EOF
        put_be32(b, 0);           // data_size = 0 → "compute from file" branch
        put_be32(b, 1);
        put_be32(b, 8000);
        put_be32(b, 1);
        for (int i = 0; i < 8; i++)
            b.push_back(0x7F);
        write_file(path, b);

        float* pcm = nullptr;
        int samples = 0, rate = 0;
        int rc = crispasr_audio_load(path, &pcm, &samples, &rate);
        CHECK(rc != 0); // offset past EOF → clean rejection, no underflow
    }

    std::remove(path);
}

// Regression: read_wav_mono_pcm16 sized its int16 buffer from the untrusted
// `data` chunk_size — a tiny WAV claiming data_size ~2 GB forced a ~2 GB alloc.
// Now clamped to the real file size. Require survival + a tiny result.
TEST_CASE("read_wav_mono_pcm16 clamps malicious data_size without over-allocating", "[audio][unit]") {
    std::vector<uint8_t> w;
    auto le32 = [&](uint32_t v) {
        for (int i = 0; i < 4; i++)
            w.push_back((uint8_t)(v >> (8 * i)));
    };
    auto le16 = [&](uint16_t v) {
        w.push_back((uint8_t)v);
        w.push_back((uint8_t)(v >> 8));
    };
    auto tag = [&](const char* s) {
        for (int i = 0; i < 4; i++)
            w.push_back((uint8_t)s[i]);
    };
    tag("RIFF");
    le32(0x7FFFFFFFu);
    tag("WAVE");
    tag("fmt ");
    le32(16);
    le16(1);
    le16(1);
    le32(16000);
    le32(32000);
    le16(2);
    le16(16);
    tag("data");
    le32(0x7FFFFFFEu); // claims ~2 GB
    for (int i = 0; i < 8; i++)
        w.push_back(0x11); // but only 8 real bytes
    const char* path = "crispasr_wav_regression_tmp.wav";
    {
        FILE* f = std::fopen(path, "wb");
        REQUIRE(f != nullptr);
        std::fwrite(w.data(), 1, w.size(), f);
        std::fclose(f);
    }

    std::vector<float> pcm;
    int rate = 0;
    bool ok = crispasr::core::read_wav_mono_pcm16(path, pcm, rate);
    if (ok)
        CHECK(pcm.size() < 1000);
    std::remove(path);
}

// Reachability regression: a crafted MP4 whose stsz box claims a ~4 billion
// sample count must flow through crispasr_audio_load -> crispasr_m4a_decode
// (reached after AudioToolbox/AU/AMR/WebM reject it) without the multi-GB
// resize() (now clamped to box bytes). Builds the minimal
// ftyp + moov{trak{mdia{minf{stbl{stsz}}}}} nesting the box parser walks.
TEST_CASE("crispasr_audio_load survives a malicious MP4 stsz count", "[audio][unit]") {
    auto box = [](const char* type, const std::vector<uint8_t>& payload) {
        std::vector<uint8_t> b;
        uint32_t size = 8u + (uint32_t)payload.size();
        for (int i = 3; i >= 0; i--)
            b.push_back((uint8_t)(size >> (8 * i)));
        for (int i = 0; i < 4; i++)
            b.push_back((uint8_t)type[i]);
        b.insert(b.end(), payload.begin(), payload.end());
        return b;
    };
    auto be32 = [](std::vector<uint8_t>& b, uint32_t v) {
        for (int i = 3; i >= 0; i--)
            b.push_back((uint8_t)(v >> (8 * i)));
    };

    std::vector<uint8_t> stsz_p;
    be32(stsz_p, 0);           // version + flags
    be32(stsz_p, 0);           // sample_size = 0 (non-uniform)
    be32(stsz_p, 0xFFFFFFFFu); // sample_count ~4 billion, box has no entries
    std::vector<uint8_t> moov = box("moov", box("trak", box("mdia", box("minf", box("stbl", box("stsz", stsz_p))))));
    std::vector<uint8_t> ftyp_p = {'M', '4', 'A', ' ', 'i', 's', 'o', 'm'};
    std::vector<uint8_t> ftyp = box("ftyp", ftyp_p);

    std::vector<uint8_t> file;
    file.insert(file.end(), ftyp.begin(), ftyp.end());
    file.insert(file.end(), moov.begin(), moov.end());

    const char* path = "crispasr_mp4_regression_tmp.m4a";
    {
        FILE* f = std::fopen(path, "wb");
        REQUIRE(f != nullptr);
        std::fwrite(file.data(), 1, file.size(), f);
        std::fclose(f);
    }

    float* pcm = nullptr;
    int n = 0, sr = 0;
    // Must return (no ~16 GB resize / crash). Result is an error (no audio data).
    int rc = crispasr_audio_load(path, &pcm, &n, &sr);
    if (rc == 0)
        crispasr_audio_free(pcm);
    SUCCEED("survived malicious MP4 stsz without over-allocating");
    std::remove(path);
}

TEST_CASE("crispasr_audio_load decodes AMR-NB", "[audio][unit][amr]") {
    float* pcm = nullptr;
    int samples = 0, rate = 0;
    int rc = crispasr_audio_load(sample("jfk.amr").c_str(), &pcm, &samples, &rate);

    // AMR support is optional (CRISPASR_HAVE_AMR). If the build doesn't
    // include it, rc will be -2 and we skip the test gracefully.
    if (rc == -2) {
        WARN("AMR decoder not available (CRISPASR_HAVE_AMR not set) — skipping");
        return;
    }
    REQUIRE(rc == 0);
    REQUIRE(pcm != nullptr);
    REQUIRE(rate == 16000);
    REQUIRE(has_energy(pcm, samples));

    auto ref = load_ref();

    // AMR-NB at 12.2kbps is heavily lossy — length within 10%
    double ratio = (double)samples / ref.samples;
    INFO("AMR length ratio: " << ratio);
    REQUIRE(ratio > 0.90);
    REQUIRE(ratio < 1.10);

    // Cross-correlation — AMR is very lossy, 0.50 is a generous floor
    double cc = cross_correlation(ref.pcm, ref.samples, pcm, samples);
    INFO("AMR cross-correlation: " << cc);
    REQUIRE(cc > 0.50);

    crispasr_audio_free(pcm);
}

TEST_CASE("crispasr_audio_load decodes WebM (Opus)", "[audio][unit][webm]") {
    float* pcm = nullptr;
    int samples = 0, rate = 0;
    int rc = crispasr_audio_load(sample("jfk.webm").c_str(), &pcm, &samples, &rate);

    // WebM/Opus requires CRISPASR_HAVE_OPUS. The Opus custom backend might
    // handle it via miniaudio, or our EBML demuxer fallback kicks in.
    if (rc == -2) {
        WARN("WebM decoder not available — skipping");
        return;
    }
    REQUIRE(rc == 0);
    REQUIRE(pcm != nullptr);
    REQUIRE(rate == 16000);
    REQUIRE(has_energy(pcm, samples));

    auto ref = load_ref();

    // Length within 5%
    double ratio = (double)samples / ref.samples;
    INFO("WebM length ratio: " << ratio);
    REQUIRE(ratio > 0.90);
    REQUIRE(ratio < 1.10);

    // Cross-correlation — Opus is high quality, expect >0.80
    double cc = cross_correlation(ref.pcm, ref.samples, pcm, samples);
    INFO("WebM cross-correlation: " << cc);
    REQUIRE(cc > 0.80);

    crispasr_audio_free(pcm);
}

// #771 / #773: MKVToolNix writes EBML-laced blocks. The signed size deltas of a lace use the bias of their own
// varint length (2^(7n-1) - 1); the demuxer assumed one-byte deltas, so any delta beyond +-63 bytes mis-split the
// lace and frames were lost (an hour-long remux lost 28 %). samples/jfk-ebml-laced.webm is jfk.webm with its
// SimpleBlocks re-laced 4 frames each (138 laces, 23 of them with two-byte deltas; ffmpeg decodes both files to
// identical PCM): it must decode to exactly the same samples.
TEST_CASE("crispasr_audio_load decodes EBML-laced WebM like the unlaced file", "[audio][unit][webm]") {
    float *a = nullptr, *b = nullptr;
    int na = 0, nb = 0, ra = 0, rb = 0;
    if (crispasr_audio_load(sample("jfk.webm").c_str(), &a, &na, &ra) == -2) {
        WARN("WebM decoder not available — skipping");
        return;
    }
    REQUIRE(a != nullptr);
    REQUIRE(crispasr_audio_load(sample("jfk-ebml-laced.webm").c_str(), &b, &nb, &rb) == 0);
    REQUIRE(b != nullptr);
    CHECK(rb == ra);
    REQUIRE(nb == na);
    CHECK(std::memcmp(a, b, sizeof(float) * (size_t)na) == 0);
    crispasr_audio_free(a);
    crispasr_audio_free(b);
}

// Is the WebM/Opus path built at all? The live-WebM cases below must not
// silently skip on a decode failure — that is the very regression they guard —
// so they ask this first and only skip when the *plain* WebM sample fails too.
static bool webm_opus_available() {
    float* pcm = nullptr;
    int samples = 0, rate = 0;
    int rc = crispasr_audio_load(sample("jfk.webm").c_str(), &pcm, &samples, &rate);
    if (pcm)
        crispasr_audio_free(pcm);
    return rc == 0;
}

TEST_CASE("crispasr_audio_load decodes live/streaming WebM (Opus, unknown-size clusters)", "[audio][unit][webm]") {
    // Issue #417 — Chrome MediaRecorder (libwebm mkvmuxer against a
    // non-seekable writer) emits the Segment AND every Cluster with the EBML
    // "unknown size" marker, one Cluster per timeslice. The demuxer used to
    // bound each Cluster by that marker read as a literal length, so it stopped
    // at the first Cluster and returned ~0.1 s of an 11 s recording.
    if (!webm_opus_available()) {
        WARN("WebM decoder not available — skipping");
        return;
    }

    float* pcm = nullptr;
    int samples = 0, rate = 0;
    int rc = crispasr_audio_load(sample("jfk-live.webm").c_str(), &pcm, &samples, &rate);
    REQUIRE(rc == 0);
    REQUIRE(pcm != nullptr);
    REQUIRE(rate == 16000);
    REQUIRE(has_energy(pcm, samples));

    auto ref = load_ref();

    // The whole recording, not just the first cluster. The pre-fix decoder
    // produced a ratio of ~0.008 here, so this bound is far tighter than the
    // defect it guards.
    double ratio = (double)samples / ref.samples;
    INFO("live WebM length ratio: " << ratio);
    REQUIRE(ratio > 0.98);
    REQUIRE(ratio < 1.02);

    double cc = cross_correlation(ref.pcm, ref.samples, pcm, samples);
    INFO("live WebM cross-correlation: " << cc);
    REQUIRE(cc > 0.80);

    crispasr_audio_free(pcm);
}

TEST_CASE("crispasr_audio_load handles the 1-byte EBML unknown-size marker", "[audio][unit][webm]") {
    // The unknown-size marker is "all data bits set", which is
    // length-dependent: the 1-byte form is 0xFF, whose *value* is 127. A
    // value-based test misreads it as a 127-byte element. No shipping muxer
    // writes the short form today, so derive it from the live fixture rather
    // than carrying a second one.
    if (!webm_opus_available()) {
        WARN("WebM decoder not available — skipping");
        return;
    }

    std::vector<uint8_t> data;
    {
        FILE* f = std::fopen(sample("jfk-live.webm").c_str(), "rb");
        REQUIRE(f != nullptr);
        std::fseek(f, 0, SEEK_END);
        long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        REQUIRE(n > 0);
        data.resize((size_t)n);
        REQUIRE(std::fread(data.data(), 1, data.size(), f) == data.size());
        std::fclose(f);
    }

    static const uint8_t kWide[8] = {0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
    std::vector<uint8_t> narrow;
    narrow.reserve(data.size());
    int rewritten = 0;
    for (size_t i = 0; i < data.size();) {
        if (i + 8 <= data.size() && std::memcmp(data.data() + i, kWide, 8) == 0) {
            narrow.push_back(0xff);
            i += 8;
            ++rewritten;
        } else {
            narrow.push_back(data[i]);
            ++i;
        }
    }
    INFO("rewritten unknown-size markers: " << rewritten);
    REQUIRE(rewritten > 100); // Segment + one per cluster

    // Fixed name: this is the only writer, and the content is deterministic,
    // so a concurrent ctest shard racing us would write the same bytes.
    const std::string tmp = (std::filesystem::temp_directory_path() / "crispasr-live-unknown-1b.webm").string();
    {
        FILE* f = std::fopen(tmp.c_str(), "wb");
        REQUIRE(f != nullptr);
        REQUIRE(std::fwrite(narrow.data(), 1, narrow.size(), f) == narrow.size());
        std::fclose(f);
    }

    float* pcm = nullptr;
    int samples = 0, rate = 0;
    int rc = crispasr_audio_load(tmp.c_str(), &pcm, &samples, &rate);
    std::remove(tmp.c_str());
    REQUIRE(rc == 0);
    REQUIRE(rate == 16000);
    REQUIRE(has_energy(pcm, samples));

    auto ref = load_ref();
    double ratio = (double)samples / ref.samples;
    INFO("1-byte-marker live WebM length ratio: " << ratio);
    REQUIRE(ratio > 0.98);
    REQUIRE(ratio < 1.02);

    crispasr_audio_free(pcm);
}

TEST_CASE("crispasr_audio_load decodes WebM (Vorbis)", "[audio][unit][webm]") {
    float* pcm = nullptr;
    int samples = 0, rate = 0;
    int rc = crispasr_audio_load(sample("jfk-vorbis.webm").c_str(), &pcm, &samples, &rate);

    if (rc == -2) {
        WARN("WebM/Vorbis decoder not available — skipping");
        return;
    }
    REQUIRE(rc == 0);
    REQUIRE(pcm != nullptr);
    REQUIRE(rate == 16000);
    REQUIRE(has_energy(pcm, samples));

    auto ref = load_ref();

    double ratio = (double)samples / ref.samples;
    INFO("WebM/Vorbis length ratio: " << ratio);
    REQUIRE(ratio > 0.90);
    REQUIRE(ratio < 1.10);

    double cc = cross_correlation(ref.pcm, ref.samples, pcm, samples);
    INFO("WebM/Vorbis cross-correlation: " << cc);
    REQUIRE(cc > 0.70);

    crispasr_audio_free(pcm);
}

TEST_CASE("crispasr_audio_load decodes M4A (AAC)", "[audio][unit][m4a]") {
    float* pcm = nullptr;
    int samples = 0, rate = 0;
    int rc = crispasr_audio_load(sample("jfk.m4a").c_str(), &pcm, &samples, &rate);

    // M4A/AAC requires either CRISPASR_HAVE_FDK_AAC (Linux) or Apple AudioToolbox
    if (rc == -2) {
        WARN("M4A/AAC decoder not available — skipping");
        return;
    }
    REQUIRE(rc == 0);
    REQUIRE(pcm != nullptr);
    REQUIRE(rate == 16000);
    REQUIRE(has_energy(pcm, samples));

    auto ref = load_ref();

    double ratio = (double)samples / ref.samples;
    INFO("M4A length ratio: " << ratio);
    REQUIRE(ratio > 0.90);
    REQUIRE(ratio < 1.10);

    // AAC is good quality. Encoder priming is stripped via elst parsing,
    // but a small residual offset (~240 samples) may remain from SBR/
    // resampling rounding. Use a moderate lag window (500 samples = 31ms).
    double cc = cross_correlation(ref.pcm, ref.samples, pcm, samples, 500);
    INFO("M4A cross-correlation: " << cc);
    REQUIRE(cc > 0.85);

    crispasr_audio_free(pcm);
}

TEST_CASE("crispasr_audio_load decodes ADTS AAC (glint)", "[audio][unit][aac]") {
    // Raw ADTS .aac (ffmpeg-encoded AAC-LC) decoded by the in-tree glint
    // decoder — cross-platform and always available (no runtime lib), so unlike
    // M4A this must succeed everywhere. ffmpeg-encoded -> glint-decoded is the
    // cross-reference roundtrip (HARD RULE #3).
    float* pcm = nullptr;
    int samples = 0, rate = 0;
    int rc = crispasr_audio_load(sample("jfk.aac").c_str(), &pcm, &samples, &rate);
    REQUIRE(rc == 0);
    REQUIRE(pcm != nullptr);
    REQUIRE(rate == 16000);
    REQUIRE(has_energy(pcm, samples));

    auto ref = load_ref();

    double ratio = (double)samples / ref.samples;
    INFO("ADTS AAC length ratio: " << ratio);
    REQUIRE(ratio > 0.90);
    REQUIRE(ratio < 1.10);

    // AAC-LC encoder priming (~1024-2112 samples) shifts the stream; raw ADTS
    // carries no edit list to strip it (unlike M4A's elst), so use a wide lag
    // window (3000 samples = 188 ms) to locate the true correlation peak.
    double cc = cross_correlation(ref.pcm, ref.samples, pcm, samples, 3000);
    INFO("ADTS AAC cross-correlation: " << cc);
    REQUIRE(cc > 0.85);

    crispasr_audio_free(pcm);
}

TEST_CASE("crispasr_audio_load decodes Ogg Opus (glint)", "[audio][unit][opus]") {
    // Real libopus-encoded .opus decoded by the in-tree glint decoder (default
    // for Ogg Opus; RFC-conformant). libopus-encode -> glint-decode is the
    // cross-encoder validation (HARD RULE #3); glint is always available, so
    // unlike WebM this must succeed everywhere.
    float* pcm = nullptr;
    int samples = 0, rate = 0;
    int rc = crispasr_audio_load(sample("jfk.opus").c_str(), &pcm, &samples, &rate);
    REQUIRE(rc == 0);
    REQUIRE(pcm != nullptr);
    REQUIRE(rate == 16000);
    REQUIRE(has_energy(pcm, samples));

    auto ref = load_ref();

    double ratio = (double)samples / ref.samples;
    INFO("Ogg Opus length ratio: " << ratio);
    REQUIRE(ratio > 0.90);
    REQUIRE(ratio < 1.10);

    // Opus is high quality and the decoder applies the pre-skip edit list, so
    // alignment is tight; a moderate lag window suffices.
    double cc = cross_correlation(ref.pcm, ref.samples, pcm, samples, 500);
    INFO("Ogg Opus cross-correlation: " << cc);
    REQUIRE(cc > 0.80);

    crispasr_audio_free(pcm);
}

TEST_CASE("crispasr_audio_load_stereo decodes Ogg Opus (glint, stereo path)", "[audio][unit][opus]") {
    // The stereo loader routes Ogg Opus through glint too (stereo-preserving).
    // jfk.opus is mono, so we expect 1 channel with L == R; the point is to
    // exercise the stereo loader's glint interception and its resample path.
    float* left = nullptr;
    float* right = nullptr;
    int samples = 0, rate = 0, channels = 0;
    int rc = crispasr_audio_load_stereo(sample("jfk.opus").c_str(), &left, &right, &samples, &rate, &channels);
    REQUIRE(rc == 0);
    REQUIRE(left != nullptr);
    REQUIRE(right != nullptr);
    REQUIRE(rate == 16000);
    REQUIRE(samples > 100000);
    REQUIRE(has_energy(left, samples));

    auto ref = load_ref();
    double cc = cross_correlation(ref.pcm, ref.samples, left, samples, 500);
    INFO("stereo Ogg Opus (L) cross-correlation: " << cc);
    REQUIRE(cc > 0.80);

    crispasr_audio_free(left);
    crispasr_audio_free(right);
}

TEST_CASE("crispasr_audio_load rejects missing file", "[audio][unit]") {
    float* pcm = nullptr;
    int samples = 0, rate = 0;
    int rc = crispasr_audio_load("/nonexistent/file.wav", &pcm, &samples, &rate);
    REQUIRE(rc < 0);
    REQUIRE(pcm == nullptr);
}

TEST_CASE("crispasr_audio_load rejects null args", "[audio][unit]") {
    float* pcm = nullptr;
    int samples = 0;
    REQUIRE(crispasr_audio_load(nullptr, &pcm, &samples, nullptr) == -1);
    REQUIRE(crispasr_audio_load("test.wav", nullptr, &samples, nullptr) == -1);
    REQUIRE(crispasr_audio_load("test.wav", &pcm, nullptr, nullptr) == -1);
}

// Regression: a structurally valid WAV declaring an absurd sample rate made
// crispasr_audio_load allocate without bound.
//
// CI's seeded fuzzer found it (run 33840954769): 344 KB of PCM at a declared
// `sampleRate = 1` resamples 16000x to the 16 kHz target — 2.816e9 frames,
// 11.3 GB — and the three chunked-decode loops doubled their buffer with no
// ceiling. The input reaches every surface that accepts a user file.
// tests/fuzz/regressions/wav-1hz-resample-oom.wav replays the exact input;
// this pins the behaviour hermetically, at a size that fits a unit test.
//
// THE POSITIVE CONTROL IS THE POINT. Byte-for-byte the same payload, with only
// the declared sample rate changed, must LOAD — otherwise "rejected" would be
// equally explained by a test that writes an undecodable WAV, and the arm that
// matters would pass for the wrong reason.
TEST_CASE("crispasr_audio_load bounds resample amplification", "[audio][unit]") {
    // 2000 mono int16 samples. At sr=1 that is 2000 s of audio, which the
    // 16 kHz target turns into 32e6 frames from a ~4 KB file (8000x the
    // ~1.03e6-frame ceiling a 4 KB input earns). At sr=16000 it is 0.125 s.
    const uint32_t kSamples = 2000;
    auto make_wav = [&](uint32_t sample_rate) {
        std::vector<uint8_t> w;
        auto le16 = [&](uint16_t v) {
            w.push_back((uint8_t)v);
            w.push_back((uint8_t)(v >> 8));
        };
        auto le32 = [&](uint32_t v) {
            for (int i = 0; i < 4; i++)
                w.push_back((uint8_t)(v >> (8 * i)));
        };
        const uint32_t data_bytes = kSamples * 2;
        w.insert(w.end(), {'R', 'I', 'F', 'F'});
        le32(36 + data_bytes);
        w.insert(w.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
        le32(16);
        le16(1);               // PCM
        le16(1);               // mono
        le32(sample_rate);     // <- the only difference between the arms
        le32(sample_rate * 2); // byte rate
        le16(2);               // block align
        le16(16);              // bits
        w.insert(w.end(), {'d', 'a', 't', 'a'});
        le32(data_bytes);
        for (uint32_t i = 0; i < kSamples; i++) {
            // A real 220 Hz-ish tone, not silence: a decoder that bails early
            // would otherwise be indistinguishable from one that decodes.
            const int16_t v = (int16_t)(8000.0 * std::sin(2.0 * 3.14159265358979 * 220.0 * (double)i / 16000.0));
            le16((uint16_t)v);
        }
        return w;
    };
    auto write_file = [](const char* p, const std::vector<uint8_t>& bytes) {
        FILE* f = std::fopen(p, "wb");
        REQUIRE(f != nullptr);
        std::fwrite(bytes.data(), 1, bytes.size(), f);
        std::fclose(f);
    };

    const char* path = "crispasr_resample_amplification_tmp.wav";
    unsetenv("CRISPASR_MAX_DECODED_FRAMES");

    SECTION("positive control: the same payload at a sane rate decodes") {
        write_file(path, make_wav(16000));
        float* pcm = nullptr;
        int samples = 0, rate = 0;
        const int rc = crispasr_audio_load(path, &pcm, &samples, &rate);
        REQUIRE(rc == 0);
        REQUIRE(pcm != nullptr);
        // No resampling at the target rate, so the count is the stored length
        // give or take a decoder-internal frame; the point of the bound is that
        // it is ~2000 and not ~32e6.
        CHECK(samples > 1900);
        CHECK(samples < 2100);
        crispasr_audio_free(pcm);
    }

    SECTION("sampleRate = 1 is rejected instead of allocating 32e6 frames") {
        write_file(path, make_wav(1));
        float* pcm = nullptr;
        int samples = 0, rate = 0;
        const int rc = crispasr_audio_load(path, &pcm, &samples, &rate);
        CHECK(rc != 0);
        CHECK(pcm == nullptr);
    }

    SECTION("CRISPASR_MAX_DECODED_FRAMES is live") {
        // Same file the positive control accepts, under a ceiling below its
        // length: if the knob were dead this would still return 0, so the two
        // sections together pin the bound in both directions.
        write_file(path, make_wav(16000));
        setenv("CRISPASR_MAX_DECODED_FRAMES", "1000", 1);
        float* pcm = nullptr;
        int samples = 0, rate = 0;
        const int rc = crispasr_audio_load(path, &pcm, &samples, &rate);
        unsetenv("CRISPASR_MAX_DECODED_FRAMES");
        CHECK(rc != 0);
        CHECK(pcm == nullptr);
    }

    unsetenv("CRISPASR_MAX_DECODED_FRAMES");
    std::remove(path);
}

// -- CA2S07 hardening regressions --------------------------------------------

static void write_bytes_file(const char* path, const std::vector<uint8_t>& bytes) {
    FILE* f = std::fopen(path, "wb");
    REQUIRE(f != nullptr);
    REQUIRE(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
    std::fclose(f);
}

static std::vector<uint8_t> read_bytes_file(const char* path) {
    FILE* f = std::fopen(path, "rb");
    REQUIRE(f != nullptr);
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    REQUIRE(n > 0);
    std::vector<uint8_t> buf((size_t)n);
    REQUIRE(std::fread(buf.data(), 1, buf.size(), f) == buf.size());
    std::fclose(f);
    return buf;
}

static void append_be32(std::vector<uint8_t>& b, uint32_t v) {
    b.push_back((uint8_t)(v >> 24));
    b.push_back((uint8_t)(v >> 16));
    b.push_back((uint8_t)(v >> 8));
    b.push_back((uint8_t)v);
}

static void append_be64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 7; i >= 0; --i)
        b.push_back((uint8_t)(v >> (i * 8)));
}

static void append_ebml_vint_8(std::vector<uint8_t>& out, uint64_t val) {
    out.push_back((uint8_t)(0x01u | ((val >> 56) & 0x00u)));
    for (int i = 6; i >= 0; --i)
        out.push_back((uint8_t)((val >> (i * 8)) & 0xFFu));
}

static void append_ebml_id(std::vector<uint8_t>& out, uint32_t id) {
    if (id <= 0xFFu) {
        out.push_back((uint8_t)id);
    } else if (id <= 0xFFFFu) {
        out.push_back((uint8_t)(id >> 8));
        out.push_back((uint8_t)id);
    } else if (id <= 0xFFFFFFu) {
        out.push_back((uint8_t)(id >> 16));
        out.push_back((uint8_t)(id >> 8));
        out.push_back((uint8_t)id);
    } else {
        append_be32(out, id);
    }
}

static bool read_ebml_id_at(const std::vector<uint8_t>& d, size_t& pos, uint32_t& id) {
    if (pos >= d.size() || d[pos] == 0)
        return false;
    uint8_t first = d[pos];
    int len = 0;
    uint8_t mask = 0x80;
    while (len < 4 && !(first & mask)) {
        mask >>= 1;
        ++len;
    }
    ++len;
    if (pos + (size_t)len > d.size())
        return false;
    id = first;
    for (int i = 1; i < len; ++i)
        id = (id << 8) | d[pos + (size_t)i];
    pos += (size_t)len;
    return true;
}

static bool read_ebml_vint_at(const std::vector<uint8_t>& d, size_t& pos, uint64_t& val, bool& unknown) {
    unknown = false;
    if (pos >= d.size() || d[pos] == 0)
        return false;
    uint8_t first = d[pos];
    int len = 0;
    uint8_t mask = 0x80;
    while (len < 8 && !(first & mask)) {
        mask >>= 1;
        ++len;
    }
    ++len;
    if (pos + (size_t)len > d.size())
        return false;
    val = first & (uint8_t)(mask - 1u);
    for (int i = 1; i < len; ++i)
        val = (val << 8) | d[pos + (size_t)i];
    pos += (size_t)len;
    const uint64_t all_ones = (len >= 9) ? UINT64_MAX : ((1ULL << (7 * len)) - 1ULL);
    unknown = (val == all_ones);
    return true;
}

static void append_xiph_len(std::vector<uint8_t>& out, size_t len) {
    while (len >= 255) {
        out.push_back(255);
        len -= 255;
    }
    out.push_back((uint8_t)len);
}

// Rebuilds a WebM/Vorbis file with an optional override for the Vorbis comment
// packet size (padded with valid zero-length comment entries) and/or the
// identification header sample_rate.
static std::vector<uint8_t> rebuild_vorbis_webm(const std::vector<uint8_t>& src,
                                                size_t comment_target_len,
                                                uint32_t override_sample_rate) {
    size_t pos = 0;
    uint32_t ebml_id = 0;
    uint64_t ebml_sz = 0;
    bool unk = false;
    REQUIRE(read_ebml_id_at(src, pos, ebml_id));
    REQUIRE(ebml_id == 0x1A45DFA3u);
    REQUIRE(read_ebml_vint_at(src, pos, ebml_sz, unk));
    const size_t ebml_hdr_end = pos + (size_t)ebml_sz;

    pos = ebml_hdr_end;
    uint32_t seg_id = 0;
    uint64_t seg_sz = 0;
    REQUIRE(read_ebml_id_at(src, pos, seg_id));
    REQUIRE(seg_id == 0x18538067u);
    REQUIRE(read_ebml_vint_at(src, pos, seg_sz, unk));
    const size_t seg_body_start = pos;
    const size_t seg_end = unk ? src.size() : std::min(src.size(), seg_body_start + (size_t)seg_sz);

    // Locate Tracks element and extract its body, rewriting CodecPrivate (0x63A2).
    std::vector<uint8_t> new_seg_body;
    bool patched = false;
    while (pos < seg_end) {
        const size_t elem_start = pos;
        uint32_t id = 0;
        uint64_t sz = 0;
        if (!read_ebml_id_at(src, pos, id) || !read_ebml_vint_at(src, pos, sz, unk))
            break;
        const size_t elem_end = unk ? seg_end : std::min(seg_end, pos + (size_t)sz);
        if (id == 0x1654AE6Bu) { // Tracks
            std::vector<uint8_t> new_tracks_body;
            size_t tp = pos;
            while (tp < elem_end) {
                const size_t te_start = tp;
                uint32_t tid = 0;
                uint64_t tsz = 0;
                if (!read_ebml_id_at(src, tp, tid) || !read_ebml_vint_at(src, tp, tsz, unk))
                    break;
                const size_t te_end = unk ? elem_end : std::min(elem_end, tp + (size_t)tsz);
                if (tid == 0xAEu) { // TrackEntry
                    std::vector<uint8_t> new_te_body;
                    size_t ep = tp;
                    while (ep < te_end) {
                        const size_t ce_start = ep;
                        uint32_t cid = 0;
                        uint64_t csz = 0;
                        if (!read_ebml_id_at(src, ep, cid) || !read_ebml_vint_at(src, ep, csz, unk))
                            break;
                        const size_t ce_end = unk ? te_end : std::min(te_end, ep + (size_t)csz);
                        if (cid == 0x63A2u) { // CodecPrivate
                            REQUIRE(ce_end - ep >= 3);
                            const uint8_t* cp = src.data() + ep;
                            const size_t cp_sz = ce_end - ep;
                            REQUIRE(cp[0] == 2);
                            size_t xp = 1;
                            size_t hs[3] = {};
                            for (int h = 0; h < 2; ++h) {
                                while (xp < cp_sz) {
                                    uint8_t b = cp[xp++];
                                    hs[h] += b;
                                    if (b < 255)
                                        break;
                                }
                            }
                            REQUIRE(xp + hs[0] + hs[1] <= cp_sz);
                            hs[2] = cp_sz - xp - hs[0] - hs[1];
                            std::vector<uint8_t> h0(cp + xp, cp + xp + hs[0]);
                            std::vector<uint8_t> h1(cp + xp + hs[0], cp + xp + hs[0] + hs[1]);
                            std::vector<uint8_t> h2(cp + xp + hs[0] + hs[1], cp + cp_sz);

                            if (override_sample_rate != 0 && h0.size() >= 16) {
                                h0[12] = (uint8_t)(override_sample_rate & 0xFFu);
                                h0[13] = (uint8_t)((override_sample_rate >> 8) & 0xFFu);
                                h0[14] = (uint8_t)((override_sample_rate >> 16) & 0xFFu);
                                h0[15] = (uint8_t)((override_sample_rate >> 24) & 0xFFu);
                            }
                            if (comment_target_len > 0) {
                                REQUIRE(comment_target_len >= h1.size());
                                h1.resize(comment_target_len, 0);
                            }

                            std::vector<uint8_t> new_cp;
                            new_cp.push_back(2);
                            append_xiph_len(new_cp, h0.size());
                            append_xiph_len(new_cp, h1.size());
                            new_cp.insert(new_cp.end(), h0.begin(), h0.end());
                            new_cp.insert(new_cp.end(), h1.begin(), h1.end());
                            new_cp.insert(new_cp.end(), h2.begin(), h2.end());

                            append_ebml_id(new_te_body, cid);
                            append_ebml_vint_8(new_te_body, new_cp.size());
                            new_te_body.insert(new_te_body.end(), new_cp.begin(), new_cp.end());
                            patched = true;
                        } else {
                            new_te_body.insert(new_te_body.end(), src.begin() + (ptrdiff_t)ce_start,
                                               src.begin() + (ptrdiff_t)ce_end);
                        }
                        ep = ce_end;
                    }
                    append_ebml_id(new_tracks_body, tid);
                    append_ebml_vint_8(new_tracks_body, new_te_body.size());
                    new_tracks_body.insert(new_tracks_body.end(), new_te_body.begin(), new_te_body.end());
                } else {
                    new_tracks_body.insert(new_tracks_body.end(), src.begin() + (ptrdiff_t)te_start,
                                           src.begin() + (ptrdiff_t)te_end);
                }
                tp = te_end;
            }
            append_ebml_id(new_seg_body, id);
            append_ebml_vint_8(new_seg_body, new_tracks_body.size());
            new_seg_body.insert(new_seg_body.end(), new_tracks_body.begin(), new_tracks_body.end());
        } else {
            new_seg_body.insert(new_seg_body.end(), src.begin() + (ptrdiff_t)elem_start,
                                src.begin() + (ptrdiff_t)elem_end);
        }
        pos = elem_end;
    }
    REQUIRE(patched);

    std::vector<uint8_t> out;
    out.insert(out.end(), src.begin(), src.begin() + (ptrdiff_t)ebml_hdr_end);
    append_ebml_id(out, 0x18538067u);
    append_ebml_vint_8(out, new_seg_body.size());
    out.insert(out.end(), new_seg_body.begin(), new_seg_body.end());
    return out;
}

TEST_CASE("Sun AU bounds resample amplification and validates channels", "[audio][unit][au]") {
    auto make_au = [](uint32_t sample_rate, uint32_t channels, uint32_t n_frames, uint32_t encoding) {
        std::vector<uint8_t> b;
        append_be32(b, 0x2e736e64u); // ".snd"
        append_be32(b, 24);          // data_offset
        const uint32_t payload = n_frames * channels;
        append_be32(b, payload);
        append_be32(b, encoding); // 1 = ulaw, 2 = int8
        append_be32(b, sample_rate);
        append_be32(b, channels);
        for (uint32_t i = 0; i < payload; ++i)
            b.push_back((uint8_t)(i & 0x7Fu));
        return b;
    };

    const char* path = "crispasr_au_ca2s07_tmp.au";
    unsetenv("CRISPASR_MAX_DECODED_FRAMES");

    SECTION("positive control: 2000-byte AU at 16000 Hz decodes 2000 frames") {
        write_bytes_file(path, make_au(16000, 1, 2000, 1));
        float* pcm = nullptr;
        int samples = 0, rate = 0;
        const int rc = crispasr_audio_load(path, &pcm, &samples, &rate);
        REQUIRE(rc == 0);
        REQUIRE(pcm != nullptr);
        CHECK(rate == 16000);
        CHECK(samples == 2000);
        crispasr_audio_free(pcm);
    }

    SECTION("identical AU bytes at 1 Hz return -3 on mono and stereo loaders") {
        write_bytes_file(path, make_au(1, 1, 2000, 1));
        float* pcm = nullptr;
        int samples = 0, rate = 0;
        const int rc = crispasr_audio_load(path, &pcm, &samples, &rate);
        CHECK(rc == -3);
        CHECK(pcm == nullptr);

        float* left = nullptr;
        float* right = nullptr;
        int ch = 0;
        const int rc_st = crispasr_audio_load_stereo(path, &left, &right, &samples, &rate, &ch);
        CHECK(rc_st == -3);
        CHECK(left == nullptr);
        CHECK(right == nullptr);
    }

    SECTION("CRISPASR_MAX_DECODED_FRAMES=1000 rejects 2000-frame AU with -3") {
        write_bytes_file(path, make_au(16000, 1, 2000, 1));
        setenv("CRISPASR_MAX_DECODED_FRAMES", "1000", 1);
        float* pcm = nullptr;
        int samples = 0, rate = 0;
        const int rc = crispasr_audio_load(path, &pcm, &samples, &rate);
        unsetenv("CRISPASR_MAX_DECODED_FRAMES");
        CHECK(rc == -3);
        CHECK(pcm == nullptr);
    }

    SECTION("huge channel count (0x40000001) is cleanly rejected") {
        std::vector<uint8_t> b;
        append_be32(b, 0x2e736e64u);
        append_be32(b, 24);
        append_be32(b, 4);
        append_be32(b, 1);           // ulaw (1 byte/sample)
        append_be32(b, 16000);
        append_be32(b, 0x40000001u); // wraps frame_size on 32-bit
        for (int i = 0; i < 4; ++i)
            b.push_back(0x7Fu);
        write_bytes_file(path, b);

        float* pcm = nullptr;
        int samples = 0, rate = 0;
        const int rc = crispasr_audio_load(path, &pcm, &samples, &rate);
        CHECK(rc != 0);
        CHECK(pcm == nullptr);
    }

    SECTION("stereo AU decodes cleanly via stereo loader") {
        write_bytes_file(path, make_au(16000, 2, 1000, 1));
        float* left = nullptr;
        float* right = nullptr;
        int samples = 0, rate = 0, ch = 0;
        const int rc = crispasr_audio_load_stereo(path, &left, &right, &samples, &rate, &ch);
        REQUIRE(rc == 0);
        REQUIRE(left != nullptr);
        REQUIRE(right != nullptr);
        CHECK(rate == 16000);
        CHECK(ch == 2);
        CHECK(samples == 1000);
        crispasr_audio_free(left);
        crispasr_audio_free(right);
    }

    unsetenv("CRISPASR_MAX_DECODED_FRAMES");
    std::remove(path);
}

TEST_CASE("WebM/Vorbis handles multi-page comment headers and bounds 1 Hz", "[audio][unit][webm]") {
    const auto src = read_bytes_file(sample("jfk-vorbis.webm").c_str());
    auto ref = load_ref();
    const char* path = "crispasr_vorbis_ca2s07_tmp.webm";
    unsetenv("CRISPASR_MAX_DECODED_FRAMES");

    for (size_t hdr_len : {size_t(65025), size_t(66000)}) {
        DYNAMIC_SECTION("multi-page comment header length " << hdr_len) {
            write_bytes_file(path, rebuild_vorbis_webm(src, hdr_len, 0));
            float* pcm = nullptr;
            int samples = 0, rate = 0;
            const int rc = crispasr_audio_load(path, &pcm, &samples, &rate);
            REQUIRE(rc == 0);
            REQUIRE(pcm != nullptr);
            CHECK(rate == 16000);
            double cc = cross_correlation(ref.pcm, ref.samples, pcm, samples);
            INFO("multi-page WebM/Vorbis cc=" << cc);
            CHECK(cc > 0.70);
            crispasr_audio_free(pcm);
        }
    }

    SECTION("positive control: Vorbis id header sample_rate=16000 decodes") {
        write_bytes_file(path, rebuild_vorbis_webm(src, 0, 16000));
        float* pcm = nullptr;
        int samples = 0, rate = 0;
        const int rc = crispasr_audio_load(path, &pcm, &samples, &rate);
        REQUIRE(rc == 0);
        REQUIRE(pcm != nullptr);
        CHECK(rate == 16000);
        crispasr_audio_free(pcm);
    }

    SECTION("negative: Vorbis id header sample_rate=1 is rejected with -3") {
        write_bytes_file(path, rebuild_vorbis_webm(src, 0, 1));
        float* pcm = nullptr;
        int samples = 0, rate = 0;
        const int rc = crispasr_audio_load(path, &pcm, &samples, &rate);
        CHECK(rc == -3);
        CHECK(pcm == nullptr);
    }

    unsetenv("CRISPASR_MAX_DECODED_FRAMES");
    std::remove(path);
}

TEST_CASE("CRISPASR_MAX_DECODED_FRAMES propagates -3 on ADTS, OggOpus, and WebM", "[audio][unit]") {
    setenv("CRISPASR_MAX_DECODED_FRAMES", "1000", 1);

    SECTION("ADTS AAC mono and stereo") {
        float* pcm = nullptr;
        int samples = 0, rate = 0;
        CHECK(crispasr_audio_load(sample("jfk.aac").c_str(), &pcm, &samples, &rate) == -3);
        CHECK(pcm == nullptr);

        float *l = nullptr, *r = nullptr;
        int ch = 0;
        CHECK(crispasr_audio_load_stereo(sample("jfk.aac").c_str(), &l, &r, &samples, &rate, &ch) == -3);
        CHECK(l == nullptr);
        CHECK(r == nullptr);
    }

    SECTION("Ogg Opus mono and stereo") {
        float* pcm = nullptr;
        int samples = 0, rate = 0;
        CHECK(crispasr_audio_load(sample("jfk.opus").c_str(), &pcm, &samples, &rate) == -3);
        CHECK(pcm == nullptr);

        float *l = nullptr, *r = nullptr;
        int ch = 0;
        CHECK(crispasr_audio_load_stereo(sample("jfk.opus").c_str(), &l, &r, &samples, &rate, &ch) == -3);
        CHECK(l == nullptr);
        CHECK(r == nullptr);
    }

    SECTION("WebM Opus mono and stereo") {
        float* pcm = nullptr;
        int samples = 0, rate = 0;
        CHECK(crispasr_audio_load(sample("jfk.webm").c_str(), &pcm, &samples, &rate) == -3);
        CHECK(pcm == nullptr);

        float *l = nullptr, *r = nullptr;
        int ch = 0;
        CHECK(crispasr_audio_load_stereo(sample("jfk.webm").c_str(), &l, &r, &samples, &rate, &ch) == -3);
        CHECK(l == nullptr);
        CHECK(r == nullptr);
    }

    unsetenv("CRISPASR_MAX_DECODED_FRAMES");
}

TEST_CASE("crispasr_audio_load survives MP4 64-bit box wrap and esds underflow", "[audio][unit]") {
    auto box = [](const char* type, const std::vector<uint8_t>& payload) {
        std::vector<uint8_t> b;
        append_be32(b, 8u + (uint32_t)payload.size());
        for (int i = 0; i < 4; ++i)
            b.push_back((uint8_t)type[i]);
        b.insert(b.end(), payload.begin(), payload.end());
        return b;
    };
    auto ext_box = [](const char* type, uint64_t claimed_size, const std::vector<uint8_t>& payload) {
        std::vector<uint8_t> b;
        append_be32(b, 1u);
        for (int i = 0; i < 4; ++i)
            b.push_back((uint8_t)type[i]);
        append_be64(b, claimed_size);
        b.insert(b.end(), payload.begin(), payload.end());
        return b;
    };

    const char* path = "crispasr_mp4_ca2s07_tmp.m4a";

    SECTION("ftyp + moov with mp4a containing esds(sz32=1, size=8)") {
        std::vector<uint8_t> esds_bad = ext_box("esds", 8u, {});
        std::vector<uint8_t> mp4a_p(28, 0);
        mp4a_p.insert(mp4a_p.end(), esds_bad.begin(), esds_bad.end());
        auto mp4a = box("mp4a", mp4a_p);
        std::vector<uint8_t> stsd_body(8, 0);
        stsd_body[7] = 1; // entry_count = 1
        stsd_body.insert(stsd_body.end(), mp4a.begin(), mp4a.end());

        std::vector<uint8_t> hdlr_p(12, 0);
        hdlr_p[8] = 's'; hdlr_p[9] = 'o'; hdlr_p[10] = 'u'; hdlr_p[11] = 'n';

        auto stbl = box("stbl", box("stsd", stsd_body));
        auto minf = box("minf", stbl);
        std::vector<uint8_t> mdia_p = box("hdlr", hdlr_p);
        mdia_p.insert(mdia_p.end(), minf.begin(), minf.end());
        auto moov = box("moov", box("trak", box("mdia", mdia_p)));
        auto ftyp = box("ftyp", {'M', '4', 'A', ' ', 'i', 's', 'o', 'm'});

        std::vector<uint8_t> file;
        file.insert(file.end(), ftyp.begin(), ftyp.end());
        file.insert(file.end(), moov.begin(), moov.end());
        write_bytes_file(path, file);

        float* pcm = nullptr;
        int n = 0, sr = 0;
        const int rc = crispasr_audio_load(path, &pcm, &n, &sr);
        CHECK(rc != 0);
        CHECK(pcm == nullptr);
    }

    SECTION("ftyp + 64-bit wrap box (size = UINT64_MAX - pos + 1)") {
        auto ftyp = box("ftyp", {'M', '4', 'A', ' ', 'i', 's', 'o', 'm'});
        const uint64_t wrap_size = UINT64_MAX - (uint64_t)ftyp.size() + 1u;
        auto wrap = ext_box("moov", wrap_size, {});
        std::vector<uint8_t> file;
        file.insert(file.end(), ftyp.begin(), ftyp.end());
        file.insert(file.end(), wrap.begin(), wrap.end());
        write_bytes_file(path, file);

        float* pcm = nullptr;
        int n = 0, sr = 0;
        const int rc = crispasr_audio_load(path, &pcm, &n, &sr);
        CHECK(rc != 0);
        CHECK(pcm == nullptr);
    }

    std::remove(path);
}

TEST_CASE("crispasr::core::mp4_read_box rejects 64-bit wrap and underflow", "[audio][unit]") {
    auto ext_box = [](const char* type, uint64_t claimed_size, const std::vector<uint8_t>& payload) {
        std::vector<uint8_t> b;
        append_be32(b, 1u);
        for (int i = 0; i < 4; ++i)
            b.push_back((uint8_t)type[i]);
        append_be64(b, claimed_size);
        b.insert(b.end(), payload.begin(), payload.end());
        return b;
    };

    crispasr::core::MP4Box box;

    // 64-bit wrap: pos + size wraps to 0
    {
        const std::vector<uint8_t> prefix(12, 0);
        auto b = prefix;
        const auto wrap = ext_box("moov", UINT64_MAX - (uint64_t)prefix.size() + 1u, {});
        b.insert(b.end(), wrap.begin(), wrap.end());
        CHECK_FALSE(crispasr::core::mp4_read_box(b.data(), b.size(), prefix.size(), box));
    }

    // 64-bit extended box with size < 16-byte header (8..15) would underflow payload length
    for (uint64_t bad_sz : {uint64_t(0), uint64_t(8), uint64_t(12), uint64_t(15)}) {
        auto b = ext_box("esds", bad_sz, std::vector<uint8_t>(16, 0));
        CHECK_FALSE(crispasr::core::mp4_read_box(b.data(), b.size(), 0, box));
    }

    // Valid 64-bit extended box (size == 24, 16-byte header + 8-byte payload)
    {
        auto b = ext_box("uuid", 24u, std::vector<uint8_t>(8, 0xAB));
        REQUIRE(crispasr::core::mp4_read_box(b.data(), b.size(), 0, box));
        CHECK(box.size == 24u);
        CHECK(box.data_off == 16u);
    }

    // Truncated 64-bit header (< 16 bytes available)
    {
        std::vector<uint8_t> short_ext(12, 0);
        short_ext[3] = 1; // sz32 == 1
        CHECK_FALSE(crispasr::core::mp4_read_box(short_ext.data(), short_ext.size(), 0, box));
    }

    // Out-of-bounds pos
    {
        std::vector<uint8_t> buf(16, 0);
        CHECK_FALSE(crispasr::core::mp4_read_box(buf.data(), buf.size(), 17, box));
    }
}

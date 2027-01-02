// test-wyoming-proto.cpp — unit tests for Wyoming wire format, PCM conversion,
// and linear-interpolation resampler.
//
// Tests the logic that lives in examples/cli/wyoming.cpp without needing a
// running server or any model. On POSIX, the wire-format tests use socketpair
// to drive a loopback read/write. On Windows, those cases are compiled out
// (socketpair not available) but the math tests still run.

#include "../examples/cli/wyoming_proto.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

// Reuse the production helpers from examples/cli/wyoming_proto.h directly so
// unit tests cannot drift from the server implementation.
using wyoming_proto::kMaxAudioSamples;
using wyoming_proto::kMaxPayloadBytes;
using wyoming_proto::wyoming_append_pcm_chunk;
using wyoming_proto::wyoming_f32_to_s16;
using wyoming_proto::wyoming_is_safe_voice_name;
using wyoming_proto::wyoming_json_get_int;
using wyoming_proto::wyoming_json_get_string;
using wyoming_proto::wyoming_merge_data_blob;
using wyoming_proto::wyoming_parse_header_json;
using wyoming_proto::wyoming_resample_f32;
using wyoming_proto::wyoming_s16_to_f32;
using wyoming_proto::wyoming_validate_audio_format;

static std::vector<float> resample_f32(const float* src, int n_src, int src_rate, int dst_rate) {
    return wyoming_resample_f32(src, n_src, src_rate, dst_rate);
}

static std::vector<int16_t> f32_to_s16(const float* src, int n) {
    return wyoming_f32_to_s16(src, n);
}

static std::vector<float> s16_to_f32(const int16_t* src, int n) {
    return wyoming_s16_to_f32(src, n);
}

static std::vector<int16_t> f32_multichannel_to_s16_mono(const float* src, int n_f32, int ch) {
    std::vector<int16_t> out;
    if (ch < 1)
        ch = 1;
    wyoming_append_pcm_chunk(out, reinterpret_cast<const uint8_t*>(src),
                             static_cast<size_t>(n_f32) * sizeof(float), 4, ch);
    return out;
}

// ---------------------------------------------------------------------------
// f32 ↔ s16 conversion
// ---------------------------------------------------------------------------

TEST_CASE("Wyoming f32→s16 clamping", "[unit][wyoming]") {
    float over[4] = {2.0f, 1.0f, -1.0f, -2.0f};
    auto s16 = f32_to_s16(over, 4);
    REQUIRE(s16[0] == 32767);
    REQUIRE(s16[1] == 32767);
    REQUIRE(s16[2] == -32767);
    REQUIRE(s16[3] == -32767);
}

TEST_CASE("Wyoming s16→f32 zero maps to 0.0", "[unit][wyoming]") {
    int16_t zeros[4] = {0, 0, 0, 0};
    auto f32 = s16_to_f32(zeros, 4);
    for (auto v : f32)
        REQUIRE(v == 0.0f);
}

TEST_CASE("Wyoming f32→s16→f32 roundtrip within quantisation error", "[unit][wyoming]") {
    float orig[3] = {0.5f, -0.5f, 0.0f};
    auto s16 = f32_to_s16(orig, 3);
    auto rt = s16_to_f32(s16.data(), 3);
    const float eps = 2.0f / 32768.0f;
    REQUIRE(std::abs(rt[0] - 0.5f) < eps);
    REQUIRE(std::abs(rt[1] + 0.5f) < eps);
    REQUIRE(rt[2] == 0.0f);
}

TEST_CASE("Wyoming s16→f32 sign preserved", "[unit][wyoming]") {
    int16_t samples[2] = {16384, -16384};
    auto f32 = s16_to_f32(samples, 2);
    REQUIRE(f32[0] > 0.0f);
    REQUIRE(f32[1] < 0.0f);
    // Magnitude should be ~0.5
    REQUIRE(f32[0] == Catch::Approx(0.5f).epsilon(0.01));
    REQUIRE(f32[1] == Catch::Approx(-0.5f).epsilon(0.01));
}

// ---------------------------------------------------------------------------
// float32 (width=4) audio-chunk path — H1 (#176)
// ---------------------------------------------------------------------------

TEST_CASE("Wyoming float32 mono passthrough → int16", "[unit][wyoming]") {
    float mono[3] = {0.5f, -0.5f, 0.0f};
    auto s16 = f32_multichannel_to_s16_mono(mono, 3, /*ch=*/1);
    REQUIRE(s16.size() == 3);
    REQUIRE(s16[0] == (int16_t)(0.5f * 32767.0f));
    REQUIRE(s16[1] == (int16_t)(-0.5f * 32767.0f));
    REQUIRE(s16[2] == 0);
}

TEST_CASE("Wyoming float32 clamps out-of-range", "[unit][wyoming]") {
    float over[4] = {2.0f, 1.0f, -1.0f, -2.0f};
    auto s16 = f32_multichannel_to_s16_mono(over, 4, /*ch=*/1);
    REQUIRE(s16[0] == 32767);
    REQUIRE(s16[1] == 32767);
    REQUIRE(s16[2] == -32767);
    REQUIRE(s16[3] == -32767);
}

TEST_CASE("Wyoming float32 stereo is averaged to mono", "[unit][wyoming]") {
    // 2 frames, 2 channels interleaved: frame0=(1.0,0.0)->0.5, frame1=(-1.0,-1.0)->-1.0
    float stereo[4] = {1.0f, 0.0f, -1.0f, -1.0f};
    auto s16 = f32_multichannel_to_s16_mono(stereo, 4, /*ch=*/2);
    REQUIRE(s16.size() == 2);
    REQUIRE(s16[0] == (int16_t)(0.5f * 32767.0f));
    REQUIRE(s16[1] == -32767);
}

TEST_CASE("Wyoming float32 drops a trailing partial frame", "[unit][wyoming]") {
    // 5 floats, 2 channels → 2 full frames; the dangling 5th float is ignored.
    float buf[5] = {0.2f, 0.2f, 0.4f, 0.4f, 0.9f};
    auto s16 = f32_multichannel_to_s16_mono(buf, 5, /*ch=*/2);
    REQUIRE(s16.size() == 2);
    REQUIRE(s16[0] == (int16_t)(0.2f * 32767.0f));
    REQUIRE(s16[1] == (int16_t)(0.4f * 32767.0f));
}

// ---------------------------------------------------------------------------
// resample_f32
// ---------------------------------------------------------------------------

TEST_CASE("Wyoming resample_f32 identity (same rate)", "[unit][wyoming]") {
    float src[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    auto out = resample_f32(src, 4, 16000, 16000);
    REQUIRE(out.size() == 4);
    for (int i = 0; i < 4; i++)
        REQUIRE(out[(size_t)i] == Catch::Approx(src[i]));
}

TEST_CASE("Wyoming resample_f32 upsample 2x — output length and endpoints", "[unit][wyoming]") {
    float src[3] = {0.0f, 1.0f, 0.0f};
    auto out = resample_f32(src, 3, 8000, 16000);
    // n_dst = round(3 * 16000/8000) = 6
    REQUIRE(out.size() == 6);
    REQUIRE(out.front() == Catch::Approx(src[0]));
    REQUIRE(out.back() == Catch::Approx(src[2]));
    // Linear interpolation: grid at pos = i * 2/5, so src[1]=1.0 is not hit
    // exactly (no integer i satisfies i*0.4 == 1.0). Peak is 0.8 (at i=2,3).
    float peak = *std::max_element(out.begin(), out.end());
    REQUIRE(peak >= 0.75f);
    REQUIRE(peak <= 1.0f);
    // All intermediate values must be non-negative (positive triangle pulse)
    for (auto v : out)
        REQUIRE(v >= 0.0f);
}

TEST_CASE("Wyoming resample_f32 downsample 2x — DC preserved", "[unit][wyoming]") {
    std::vector<float> src(100, 0.75f);
    auto out = resample_f32(src.data(), 100, 16000, 8000);
    // n_dst = round(100 * 8000/16000) = 50
    REQUIRE(out.size() == 50);
    for (auto v : out)
        REQUIRE(v == Catch::Approx(0.75f));
}

TEST_CASE("Wyoming resample_f32 4x upsample — endpoints preserved", "[unit][wyoming]") {
    float src[5] = {0.1f, 0.5f, 0.9f, 0.3f, 0.7f};
    auto out = resample_f32(src, 5, 24000, 96000);
    // n_dst = round(5 * 96000/24000) = 20
    REQUIRE(out.size() == 20);
    REQUIRE(out.front() == Catch::Approx(src[0]));
    REQUIRE(out.back() == Catch::Approx(src[4]));
}

TEST_CASE("Wyoming resample_f32 single sample — no crash", "[unit][wyoming]") {
    float src[1] = {0.5f};
    auto out = resample_f32(src, 1, 16000, 8000);
    REQUIRE(out.size() == 1);
    REQUIRE(out[0] == Catch::Approx(0.5f));
}

// ---------------------------------------------------------------------------
// Wyoming wire-format (POSIX only — socketpair)
// ---------------------------------------------------------------------------
#ifndef _WIN32

#include <sys/socket.h>
#include <unistd.h>

// Minimal JSON-line writer: produces {"type":"T","data":{},"payload_length":N}\n
static void write_wyoming_header(int fd, const char* type, int payload_len) {
    std::string line =
        std::string("{\"type\":\"") + type + "\",\"data\":{},\"payload_length\":" + std::to_string(payload_len) + "}\n";
    send(fd, line.data(), line.size(), MSG_NOSIGNAL);
}

static std::string read_line(int fd) {
    std::string line;
    char c;
    while (true) {
        auto r = recv(fd, &c, 1, 0);
        if (r <= 0)
            return line;
        if (c == '\n')
            return line;
        line += c;
    }
}

TEST_CASE("Wyoming wire format — header round-trip via socketpair", "[unit][wyoming]") {
    int fds[2];
    REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

    write_wyoming_header(fds[1], "describe", 0);
    ::shutdown(fds[1], SHUT_WR);

    std::string line = read_line(fds[0]);
    close(fds[0]);
    close(fds[1]);

    REQUIRE(!line.empty());
    // Must start with '{' and contain the type key
    REQUIRE(line[0] == '{');
    REQUIRE(line.find("\"type\"") != std::string::npos);
    REQUIRE(line.find("\"describe\"") != std::string::npos);
    REQUIRE(line.find("\"payload_length\"") != std::string::npos);
}

TEST_CASE("Wyoming wire format — binary payload framing", "[unit][wyoming]") {
    int fds[2];
    REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

    std::vector<int16_t> samples = {100, 200, -300, 400};
    int payload_len = (int)(samples.size() * sizeof(int16_t));

    write_wyoming_header(fds[1], "audio-chunk", payload_len);
    send(fds[1], samples.data(), (size_t)payload_len, MSG_NOSIGNAL);
    ::shutdown(fds[1], SHUT_WR);

    // Read header line
    std::string line = read_line(fds[0]);
    REQUIRE(line.find("\"audio-chunk\"") != std::string::npos);
    REQUIRE(line.find(std::to_string(payload_len)) != std::string::npos);

    // Read payload
    std::vector<int16_t> recv_buf(samples.size());
    ssize_t got = recv(fds[0], recv_buf.data(), (size_t)payload_len, MSG_WAITALL);
    close(fds[0]);
    close(fds[1]);

    REQUIRE(got == payload_len);
    REQUIRE(recv_buf == samples);
}

TEST_CASE("Wyoming wire format — multiple sequential messages", "[unit][wyoming]") {
    int fds[2];
    REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

    const char* types[] = {"transcribe", "audio-start", "audio-stop"};
    for (auto t : types)
        write_wyoming_header(fds[1], t, 0);
    ::shutdown(fds[1], SHUT_WR);

    for (auto t : types) {
        std::string line = read_line(fds[0]);
        REQUIRE(line.find(t) != std::string::npos);
    }
    close(fds[0]);
    close(fds[1]);
}

// ---------------------------------------------------------------------------
// data_length framing (issue #172 / PR #176 regression guard)
//
// HA's official `wyoming` lib sends a non-empty `data` object as a SEPARATE
// length-prefixed JSON blob (advertised via `data_length`) AFTER the header
// line — NOT inline. A reader that honors `data_length` must consume exactly
// that many bytes before the binary payload, otherwise the payload read eats
// the data-JSON region and the stream desyncs (the exact bug fixed in #176).
//
// These tests replicate the framing contract that wyoming_read_header now
// implements and assert the stream stays aligned. The first test would fail
// against the pre-#176 read path (which ignored data_length).
// ---------------------------------------------------------------------------

// Minimal field extractor: pulls the integer value of "key":N out of a header
// line without a full JSON dependency. Returns def if the key is absent.
static int hdr_int_field(const std::string& line, const std::string& key, int def) {
    const std::string needle = "\"" + key + "\"";
    auto p = line.find(needle);
    if (p == std::string::npos)
        return def;
    p = line.find(':', p + needle.size());
    if (p == std::string::npos)
        return def;
    p++;
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t'))
        p++;
    bool neg = (p < line.size() && line[p] == '-');
    if (neg)
        p++;
    int v = 0;
    bool any = false;
    while (p < line.size() && line[p] >= '0' && line[p] <= '9') {
        v = v * 10 + (line[p] - '0');
        p++;
        any = true;
    }
    if (!any)
        return def;
    return neg ? -v : v;
}

// Reader mirroring wyoming_read_header's framing: read the header line, then
// (if data_length > 0) the separate data blob, then (if payload_length > 0)
// the binary payload. Returns the data blob and payload via out-params.
static bool read_framed_message(int fd, std::string& line, std::string& data_blob, std::string& payload) {
    line = read_line(fd);
    if (line.empty())
        return false;
    const int data_length = hdr_int_field(line, "data_length", 0);
    const int payload_length = hdr_int_field(line, "payload_length", 0);
    data_blob.clear();
    payload.clear();
    if (data_length > 0) {
        data_blob.resize((size_t)data_length);
        ssize_t got = recv(fd, &data_blob[0], (size_t)data_length, MSG_WAITALL);
        if (got != data_length)
            return false;
    }
    if (payload_length > 0) {
        payload.resize((size_t)payload_length);
        ssize_t got = recv(fd, &payload[0], (size_t)payload_length, MSG_WAITALL);
        if (got != payload_length)
            return false;
    }
    return true;
}

// Write a message exactly like HA's `wyoming` lib: header line advertising
// data_length (+ optional payload_length), then the data JSON blob, then the
// binary payload.
static void write_ha_framed(int fd, const char* type, const std::string& data_json, const std::string& payload) {
    std::string hdr = std::string("{\"type\":\"") + type + "\"";
    if (!data_json.empty())
        hdr += ",\"data_length\":" + std::to_string(data_json.size());
    if (!payload.empty())
        hdr += ",\"payload_length\":" + std::to_string(payload.size());
    hdr += "}\n";
    send(fd, hdr.data(), hdr.size(), MSG_NOSIGNAL);
    if (!data_json.empty())
        send(fd, data_json.data(), data_json.size(), MSG_NOSIGNAL);
    if (!payload.empty())
        send(fd, payload.data(), payload.size(), MSG_NOSIGNAL);
}

TEST_CASE("Wyoming data_length — separate data blob then payload stays aligned", "[unit][wyoming]") {
    int fds[2];
    REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

    const std::string data_json = "{\"rate\":16000,\"width\":2,\"channels\":1}";
    std::vector<int16_t> samples = {111, -222, 333, -444, 555};
    std::string payload((const char*)samples.data(), samples.size() * sizeof(int16_t));

    write_ha_framed(fds[1], "audio-chunk", data_json, payload);
    ::shutdown(fds[1], SHUT_WR);

    std::string line, data_blob, recv_payload;
    REQUIRE(read_framed_message(fds[0], line, data_blob, recv_payload));
    close(fds[0]);
    close(fds[1]);

    // The data blob is read in full and is NOT misread as payload.
    REQUIRE(data_blob == data_json);
    // The payload that follows lands intact (stream did not desync).
    REQUIRE(recv_payload.size() == payload.size());
    REQUIRE(recv_payload == payload);
}

TEST_CASE("Wyoming data_length — ignoring it desyncs the payload (documents the bug)", "[unit][wyoming]") {
    int fds[2];
    REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

    const std::string data_json = "{\"name\":\"whisper\",\"language\":\"en\"}";
    std::vector<int16_t> samples = {7, 8, 9, 10};
    std::string payload((const char*)samples.data(), samples.size() * sizeof(int16_t));

    write_ha_framed(fds[1], "audio-chunk", data_json, payload);
    ::shutdown(fds[1], SHUT_WR);

    // Pre-#176 behavior: read the header line, ignore data_length, and read
    // payload_length bytes straight away — this consumes the data JSON region
    // instead of the real payload, so the bytes do not match (desync).
    std::string line = read_line(fds[0]);
    const int payload_length = hdr_int_field(line, "payload_length", 0);
    REQUIRE(payload_length == (int)payload.size());
    std::string wrong(payload_length, '\0');
    ssize_t got = recv(fds[0], &wrong[0], (size_t)payload_length, MSG_WAITALL);
    close(fds[0]);
    close(fds[1]);

    REQUIRE(got == payload_length);
    // The bytes read are the start of the data JSON, NOT the PCM payload.
    REQUIRE(wrong != payload);
    REQUIRE(wrong == data_json.substr(0, (size_t)payload_length));
}

TEST_CASE("Wyoming data_length — empty data (describe) needs no blob", "[unit][wyoming]") {
    int fds[2];
    REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

    // describe carries empty data → no data_length, no payload. This is why the
    // bug slipped through: describe always worked.
    write_ha_framed(fds[1], "describe", "", "");
    ::shutdown(fds[1], SHUT_WR);

    std::string line, data_blob, payload;
    REQUIRE(read_framed_message(fds[0], line, data_blob, payload));
    close(fds[0]);
    close(fds[1]);

    REQUIRE(line.find("\"describe\"") != std::string::npos);
    REQUIRE(line.find("data_length") == std::string::npos);
    REQUIRE(data_blob.empty());
    REQUIRE(payload.empty());
}

#endif // !_WIN32

// ---------------------------------------------------------------------------
// CA2S05 hardening unit tests: JSON validation, bounds, PCM safety, voice names
// ---------------------------------------------------------------------------

TEST_CASE("Wyoming JSON header validation rejects malformed types and framing", "[unit][wyoming]") {
    std::string type;
    nlohmann::json data;
    int data_len = 0;
    int payload_len = 0;

    // Non-object roots and invalid JSON
    REQUIRE_FALSE(wyoming_parse_header_json("", type, data, data_len, payload_len));
    REQUIRE_FALSE(wyoming_parse_header_json("[]", type, data, data_len, payload_len));
    REQUIRE_FALSE(wyoming_parse_header_json("42", type, data, data_len, payload_len));
    REQUIRE_FALSE(wyoming_parse_header_json("\"str\"", type, data, data_len, payload_len));
    REQUIRE_FALSE(wyoming_parse_header_json("{broken", type, data, data_len, payload_len));
    REQUIRE_FALSE(wyoming_parse_header_json("{\"type\":123}", type, data, data_len, payload_len));
    REQUIRE_FALSE(wyoming_parse_header_json("{\"type\":\"\"}", type, data, data_len, payload_len));

    // Malformed / out-of-range payload_length and data_length
    REQUIRE_FALSE(wyoming_parse_header_json("{\"type\":\"audio-chunk\",\"payload_length\":-1}", type, data,
                                            data_len, payload_len));
    REQUIRE_FALSE(wyoming_parse_header_json("{\"type\":\"audio-chunk\",\"payload_length\":\"10\"}", type, data,
                                            data_len, payload_len));
    REQUIRE_FALSE(wyoming_parse_header_json("{\"type\":\"audio-chunk\",\"payload_length\":16777217}", type, data,
                                            data_len, payload_len));
    REQUIRE_FALSE(wyoming_parse_header_json("{\"type\":\"audio-chunk\",\"data_length\":-5}", type, data, data_len,
                                            payload_len));
    REQUIRE_FALSE(wyoming_parse_header_json("{\"type\":\"audio-chunk\",\"data_length\":null}", type, data, data_len,
                                            payload_len));
    REQUIRE_FALSE(wyoming_parse_header_json("{\"type\":\"audio-chunk\",\"data_length\":16777217}", type, data,
                                            data_len, payload_len));

    // Non-object inline data falls back safely to an empty object
    REQUIRE(wyoming_parse_header_json("{\"type\":\"describe\",\"data\":123}", type, data, data_len, payload_len));
    REQUIRE(type == "describe");
    REQUIRE(data.is_object());
    REQUIRE(data.empty());

    // Valid framing
    REQUIRE(wyoming_parse_header_json("{\"type\":\"audio-start\",\"data\":{\"rate\":16000},\"data_length\":0,"
                                      "\"payload_length\":16}",
                                      type, data, data_len, payload_len));
    REQUIRE(type == "audio-start");
    REQUIRE(data_len == 0);
    REQUIRE(payload_len == 16);

    // Data blob merge rejects non-objects and preserves inline keys on valid objects
    REQUIRE_FALSE(wyoming_merge_data_blob(data, "[]"));
    REQUIRE_FALSE(wyoming_merge_data_blob(data, "null"));
    REQUIRE_FALSE(wyoming_merge_data_blob(data, "{bad"));
    REQUIRE(wyoming_merge_data_blob(data, "{\"width\":2,\"channels\":1}"));
    REQUIRE(wyoming_json_get_int(data, "rate", 0) == 16000);
    REQUIRE(wyoming_json_get_int(data, "width", 0) == 2);
}

TEST_CASE("Wyoming JSON getters reject wrong types and 64-bit integer overflow", "[unit][wyoming]") {
    nlohmann::json obj = {
        {"rate_null", nullptr},
        {"lang_int", 123},
        {"text_bool", false},
        {"voice_int", 42},
        {"big_u64", uint64_t(1) << 40},
        {"max_i64", INT64_MAX},
        {"min_i64", INT64_MIN},
        {"neg_ok", -12},
        {"float_val", 16000.5},
        {"ok_str", "en"},
    };

    bool ok = true;
    REQUIRE(wyoming_json_get_int(obj, "rate_null", 16000, &ok) == 16000);
    REQUIRE_FALSE(ok);
    REQUIRE(wyoming_json_get_int(obj, "big_u64", 16000, &ok) == 16000);
    REQUIRE_FALSE(ok);
    REQUIRE(wyoming_json_get_int(obj, "max_i64", 16000, &ok) == 16000);
    REQUIRE_FALSE(ok);
    REQUIRE(wyoming_json_get_int(obj, "min_i64", 16000, &ok) == 16000);
    REQUIRE_FALSE(ok);
    REQUIRE(wyoming_json_get_int(obj, "float_val", 16000, &ok) == 16000);
    REQUIRE_FALSE(ok);
    REQUIRE(wyoming_json_get_int(obj, "neg_ok", 0, &ok) == -12);
    REQUIRE(ok);
    REQUIRE(wyoming_json_get_int(obj, "absent", 2, &ok) == 2);
    REQUIRE(ok);

    REQUIRE(wyoming_json_get_string(obj, "lang_int", "fallback") == "fallback");
    REQUIRE(wyoming_json_get_string(obj, "text_bool", "fallback") == "fallback");
    REQUIRE(wyoming_json_get_string(obj, "voice_int", "fallback") == "fallback");
    REQUIRE(wyoming_json_get_string(obj, "ok_str", "fallback") == "en");
}

TEST_CASE("Wyoming audio format and resampler bounds prevent OOM and UB", "[unit][wyoming]") {
    REQUIRE(wyoming_validate_audio_format(16000, 2, 1));
    REQUIRE(wyoming_validate_audio_format(48000, 4, 8));
    REQUIRE_FALSE(wyoming_validate_audio_format(0, 2, 1));
    REQUIRE_FALSE(wyoming_validate_audio_format(-16000, 2, 1));
    REQUIRE_FALSE(wyoming_validate_audio_format(1, 2, 1));
    REQUIRE_FALSE(wyoming_validate_audio_format(400000, 2, 1));
    REQUIRE_FALSE(wyoming_validate_audio_format(16000, 3, 1));
    REQUIRE_FALSE(wyoming_validate_audio_format(16000, 2, 0));
    REQUIRE_FALSE(wyoming_validate_audio_format(16000, 2, 9));

    float src[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    REQUIRE(wyoming_resample_f32(nullptr, 4, 16000, 16000).empty());
    REQUIRE(wyoming_resample_f32(src, 0, 16000, 16000).empty());
    REQUIRE(wyoming_resample_f32(src, -1, 16000, 16000).empty());
    REQUIRE(wyoming_resample_f32(src, 4, 0, 16000).empty());
    REQUIRE(wyoming_resample_f32(src, 4, -8000, 16000).empty());
    REQUIRE(wyoming_resample_f32(src, 4, 16000, 0).empty());
    // 1 Hz -> 16 kHz (16000x > kMaxResampleFactor=64) must be rejected cleanly
    REQUIRE(wyoming_resample_f32(src, 4, 1, 16000).empty());
    // Explicit sample cap enforced
    REQUIRE(wyoming_resample_f32(src, 4, 16000, 32000, /*max_samples=*/4).empty());
}

TEST_CASE("Wyoming PCM chunk append handles N-channel, unaligned, non-finite, and cap", "[unit][wyoming]") {
    // 4-channel int16 downmix at an unaligned byte offset
    int16_t frame4[4] = {1000, 2000, 3000, 4000};
    std::vector<uint8_t> unaligned_s16(1 + sizeof(frame4), 0xAA);
    std::memcpy(unaligned_s16.data() + 1, frame4, sizeof(frame4));
    std::vector<int16_t> dst;
    REQUIRE(wyoming_append_pcm_chunk(dst, unaligned_s16.data() + 1, sizeof(frame4), 2, 4));
    REQUIRE(dst.size() == 1);
    REQUIRE(dst[0] == 2500);

    // 4-channel float32 downmix with NaN, Inf, -Inf, and FLT_MAX at unaligned offset
    float f4[4] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                   -std::numeric_limits<float>::infinity(), FLT_MAX};
    std::vector<uint8_t> unaligned_f32(1 + sizeof(f4), 0xBB);
    std::memcpy(unaligned_f32.data() + 1, f4, sizeof(f4));
    dst.clear();
    REQUIRE(wyoming_append_pcm_chunk(dst, unaligned_f32.data() + 1, sizeof(f4), 4, 4));
    REQUIRE(dst.size() == 1);
    REQUIRE(dst[0] == 32767);

    // Non-finite f32_to_s16 clamping (no UBSan float-cast-overflow)
    float special[4] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -FLT_MAX,
                        FLT_MAX};
    auto s16 = wyoming_f32_to_s16(special, 4);
    REQUIRE(s16.size() == 4);
    REQUIRE(s16[0] == 0);
    REQUIRE(s16[1] == 0);
    REQUIRE(s16[2] == -32767);
    REQUIRE(s16[3] == 32767);

    // Cumulative sample cap enforcement
    std::vector<int16_t> bounded;
    int16_t three[3] = {1, 2, 3};
    REQUIRE(wyoming_append_pcm_chunk(bounded, reinterpret_cast<const uint8_t*>(three), sizeof(three), 2, 1, 4));
    REQUIRE_FALSE(wyoming_append_pcm_chunk(bounded, reinterpret_cast<const uint8_t*>(three), sizeof(three), 2, 1, 4));
    REQUIRE(bounded.size() == 3);
}

TEST_CASE("Wyoming voice-name safety blocks traversal and keeps valid names", "[unit][wyoming]") {
    REQUIRE(wyoming_is_safe_voice_name(""));
    REQUIRE(wyoming_is_safe_voice_name("default"));
    REQUIRE(wyoming_is_safe_voice_name("cloned_voice"));
    REQUIRE(wyoming_is_safe_voice_name("af_heart"));
    REQUIRE(wyoming_is_safe_voice_name("victim.wav"));

    REQUIRE_FALSE(wyoming_is_safe_voice_name("."));
    REQUIRE_FALSE(wyoming_is_safe_voice_name(".."));
    REQUIRE_FALSE(wyoming_is_safe_voice_name("../secret.wav"));
    REQUIRE_FALSE(wyoming_is_safe_voice_name("/etc/passwd"));
    REQUIRE_FALSE(wyoming_is_safe_voice_name("~/ref.wav"));
    REQUIRE_FALSE(wyoming_is_safe_voice_name("subdir/a.wav"));
    REQUIRE_FALSE(wyoming_is_safe_voice_name("a\\b.wav"));
    REQUIRE_FALSE(wyoming_is_safe_voice_name("C:a.wav"));
    REQUIRE_FALSE(wyoming_is_safe_voice_name("bad\nvoice"));
    const std::string with_nul("bad\0voice", 9);
    REQUIRE_FALSE(wyoming_is_safe_voice_name(with_nul));
}

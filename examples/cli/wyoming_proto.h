// wyoming_proto.h -- pure C++17 framing, JSON validation, PCM conversion,
// voice-name safety, and bounded resampling helpers for examples/cli/wyoming.cpp.
//
// Zero socket or ggml headers so unit tests (tests/test-wyoming-proto.cpp) can
// compile and verify the exact production helpers on Linux, macOS, and Windows.

#pragma once

#include "../json.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace wyoming_proto {

static constexpr int kMaxPayloadBytes = 16 * 1024 * 1024;
static constexpr size_t kMaxAudioSamples = 64u * 1024u * 1024u;
static constexpr int kMaxClients = 64;
static constexpr int kMinAudioRate = 8000;
static constexpr int kMaxAudioRate = 384000;
static constexpr int kMaxAudioChannels = 8;
static constexpr int kMaxResampleFactor = 64;

inline int wyoming_json_get_int(const nlohmann::json& obj, const char* key, int def, bool* valid = nullptr) {
    if (valid)
        *valid = true;
    if (!obj.is_object() || !obj.contains(key))
        return def;
    const nlohmann::json& v = obj[key];
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (u > static_cast<uint64_t>(INT_MAX)) {
            if (valid)
                *valid = false;
            return def;
        }
        return static_cast<int>(u);
    }
    if (v.is_number_integer()) {
        const int64_t i = v.get<int64_t>();
        if (i < static_cast<int64_t>(INT_MIN) || i > static_cast<int64_t>(INT_MAX)) {
            if (valid)
                *valid = false;
            return def;
        }
        return static_cast<int>(i);
    }
    if (valid)
        *valid = false;
    return def;
}

inline std::string wyoming_json_get_string(const nlohmann::json& obj, const char* key, const std::string& def = "") {
    if (!obj.is_object() || !obj.contains(key))
        return def;
    const nlohmann::json& v = obj[key];
    return v.is_string() ? v.get<std::string>() : def;
}

inline bool wyoming_parse_header_json(const std::string& line, std::string& type, nlohmann::json& data,
                                      int& data_length, int& payload_length) {
    type.clear();
    data = nlohmann::json::object();
    data_length = 0;
    payload_length = 0;

    if (line.empty())
        return false;

    const nlohmann::json j = nlohmann::json::parse(line, nullptr, false);
    if (j.is_discarded() || !j.is_object())
        return false;

    type = wyoming_json_get_string(j, "type");
    if (type.empty())
        return false;

    if (j.contains("data") && j["data"].is_object())
        data = j["data"];
    else
        data = nlohmann::json::object();

    bool ok_data_len = true;
    bool ok_payload_len = true;
    data_length = wyoming_json_get_int(j, "data_length", 0, &ok_data_len);
    payload_length = wyoming_json_get_int(j, "payload_length", 0, &ok_payload_len);
    if (!ok_data_len || !ok_payload_len)
        return false;
    if (data_length < 0 || data_length > kMaxPayloadBytes)
        return false;
    if (payload_length < 0 || payload_length > kMaxPayloadBytes)
        return false;

    return true;
}

inline bool wyoming_merge_data_blob(nlohmann::json& data, const std::string& blob) {
    const nlohmann::json dj = nlohmann::json::parse(blob, nullptr, false);
    if (dj.is_discarded() || !dj.is_object())
        return false;
    if (!data.is_object())
        data = nlohmann::json::object();
    for (auto it = dj.begin(); it != dj.end(); ++it)
        data[it.key()] = it.value();
    return true;
}

inline bool wyoming_validate_audio_format(int rate, int width, int channels) {
    return rate >= kMinAudioRate && rate <= kMaxAudioRate && (width == 2 || width == 4) && channels >= 1 &&
           channels <= kMaxAudioChannels;
}

inline bool wyoming_is_safe_voice_name(const std::string& name) {
    if (name.empty())
        return true;
    if (name == ".")
        return false;
    if (name.front() == '~')
        return false;
    if (name.find("..") != std::string::npos)
        return false;
    for (unsigned char c : name) {
        if (c < 0x20 || c == 0x7f)
            return false;
        if (c == '/' || c == '\\' || c == ':')
            return false;
    }
    return true;
}

inline int16_t wyoming_f32_sample_to_s16(float v) {
    if (!std::isfinite(v))
        v = 0.0f;
    if (v > 1.0f)
        v = 1.0f;
    if (v < -1.0f)
        v = -1.0f;
    return static_cast<int16_t>(v * 32767.0f);
}

inline std::vector<int16_t> wyoming_f32_to_s16(const float* src, int n) {
    if (!src || n <= 0)
        return {};
    std::vector<int16_t> out(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        out[static_cast<size_t>(i)] = wyoming_f32_sample_to_s16(src[i]);
    return out;
}

inline std::vector<float> wyoming_s16_to_f32(const int16_t* src, int n) {
    if (!src || n <= 0)
        return {};
    std::vector<float> out(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        out[static_cast<size_t>(i)] = static_cast<float>(src[i]) / 32768.0f;
    return out;
}

inline bool wyoming_append_pcm_chunk(std::vector<int16_t>& dst, const uint8_t* bytes, size_t byte_len, int width,
                                     int channels, size_t max_samples = kMaxAudioSamples) {
    if (byte_len == 0)
        return true;
    if (!bytes || (width != 2 && width != 4) || channels < 1 || channels > kMaxAudioChannels)
        return false;

    const size_t n_samples = byte_len / static_cast<size_t>(width);
    const size_t frames = n_samples / static_cast<size_t>(channels);
    if (frames == 0)
        return true;

    if (dst.size() > max_samples || frames > max_samples - dst.size())
        return false;

    if (width == 2) {
        const size_t ch = static_cast<size_t>(channels);
        for (size_t i = 0; i < frames; ++i) {
            if (ch == 1) {
                int16_t s = 0;
                std::memcpy(&s, bytes + i * 2u, sizeof(s));
                dst.push_back(s);
            } else {
                int64_t sum = 0;
                for (size_t c = 0; c < ch; ++c) {
                    int16_t s = 0;
                    std::memcpy(&s, bytes + (i * ch + c) * 2u, sizeof(s));
                    sum += static_cast<int64_t>(s);
                }
                dst.push_back(static_cast<int16_t>(sum / static_cast<int64_t>(ch)));
            }
        }
    } else {
        const size_t ch = static_cast<size_t>(channels);
        for (size_t i = 0; i < frames; ++i) {
            double sum = 0.0;
            for (size_t c = 0; c < ch; ++c) {
                float v = 0.0f;
                std::memcpy(&v, bytes + (i * ch + c) * 4u, sizeof(v));
                if (!std::isfinite(v))
                    v = 0.0f;
                sum += static_cast<double>(v);
            }
            double avg = sum / static_cast<double>(ch);
            if (!std::isfinite(avg))
                avg = 0.0;
            if (avg > 1.0)
                avg = 1.0;
            if (avg < -1.0)
                avg = -1.0;
            dst.push_back(static_cast<int16_t>(avg * 32767.0));
        }
    }
    return true;
}

inline std::vector<float> wyoming_resample_f32(const float* src, int n_src, int src_rate, int dst_rate,
                                               size_t max_samples = kMaxAudioSamples) {
    if (!src || n_src <= 0 || src_rate <= 0 || dst_rate <= 0)
        return {};
    if (src_rate == dst_rate) {
        if (static_cast<size_t>(n_src) > max_samples)
            return {};
        return std::vector<float>(src, src + n_src);
    }

    const int64_t factor_cap = static_cast<int64_t>(n_src) * static_cast<int64_t>(kMaxResampleFactor);
    const size_t hard_cap = (static_cast<uint64_t>(factor_cap) < static_cast<uint64_t>(max_samples))
                                ? static_cast<size_t>(factor_cap)
                                : max_samples;
    const double n_dst_d = static_cast<double>(n_src) * (static_cast<double>(dst_rate) / static_cast<double>(src_rate)) + 0.5;
    if (!std::isfinite(n_dst_d) || n_dst_d < 0.0)
        return {};
    if (n_dst_d > static_cast<double>(hard_cap) || n_dst_d > static_cast<double>(INT_MAX))
        return {};

    const int n_dst = static_cast<int>(n_dst_d);
    if (n_dst <= 0)
        return {};

    std::vector<float> out(static_cast<size_t>(n_dst));
    const double ratio = static_cast<double>(n_src - 1) / static_cast<double>(std::max(n_dst - 1, 1));
    for (int i = 0; i < n_dst; ++i) {
        const double pos = static_cast<double>(i) * ratio;
        const int i0 = std::min(static_cast<int>(pos), n_src - 1);
        const int i1 = std::min(i0 + 1, n_src - 1);
        const float alpha = static_cast<float>(pos - static_cast<double>(i0));
        out[static_cast<size_t>(i)] = src[i0] * (1.0f - alpha) + src[i1] * alpha;
    }
    return out;
}

} // namespace wyoming_proto

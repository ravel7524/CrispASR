// src/core/mp4_box.h -- internal ISOBMFF (MP4/M4A) box header reader.
//
// Shared between src/crispasr_audio.cpp and tests/test-audio-formats.cpp.
// C++11-compatible so crispasr-lib retains cxx_std_11.

#ifndef CRISPASR_CORE_MP4_BOX_H
#define CRISPASR_CORE_MP4_BOX_H

#include <cstddef>
#include <cstdint>

namespace crispasr {
namespace core {

inline uint16_t mp4_be16(const uint8_t* p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

inline uint32_t mp4_be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

inline uint64_t mp4_be64(const uint8_t* p) {
    return ((uint64_t)mp4_be32(p) << 32) | (uint64_t)mp4_be32(p + 4);
}

struct MP4Box {
    uint32_t type;
    uint64_t size;     // total box size including header
    uint64_t data_off; // offset of payload after header
};

// Read box header at position `pos` in buffer; returns false on EOF,
// truncated header, 64-bit size < 16-byte header, or size exceeding
// remaining bytes (overflow-safe without pos + size arithmetic).
inline bool mp4_read_box(const uint8_t* data, size_t data_size, size_t pos, MP4Box& box) {
    if (!data || pos > data_size || data_size - pos < 8u)
        return false;
    const size_t avail = data_size - pos;
    const uint32_t sz32 = mp4_be32(data + pos);
    box.type = mp4_be32(data + pos + 4);
    uint64_t hdr_len = 8u;
    if (sz32 == 1u) {
        if (avail < 16u)
            return false;
        box.size = mp4_be64(data + pos + 8);
        box.data_off = (uint64_t)pos + 16u;
        hdr_len = 16u;
    } else if (sz32 == 0u) {
        box.size = (uint64_t)avail;
        box.data_off = (uint64_t)pos + 8u;
    } else {
        box.size = (uint64_t)sz32;
        box.data_off = (uint64_t)pos + 8u;
    }
    return box.size >= hdr_len && box.size <= (uint64_t)avail;
}

} // namespace core
} // namespace crispasr

#endif // CRISPASR_CORE_MP4_BOX_H

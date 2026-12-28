// qwen3_tts_stream.h - chunk-size rule for qwen3_tts_synthesize_streaming.
//
// Every streamed window decodes up to `overlap` already-played frames again, so
// a small chunk spends most of the codec time on old audio: 8 new frames cost a
// 104-frame decode. Larger chunks cost less per frame but arrive later, and a
// chunk that arrives after the player ran dry is an audible pause.

#pragma once

#include <algorithm>

namespace qwen3_tts_stream {

constexpr double FRAME_MS = 80.0; // 12.5 codec frames per second

// 96 overlap + 48 new frames stay below the 150-frame window that
// codec_decode_codes() decodes in one piece.
constexpr int MAX_CHUNK = 48;

// About 4 s of speech; clips are often short.
constexpr int PAYBACK_FRAMES = 48;

struct Timing {
    double generate_ms = 0.0; // talker time per frame
    double decode_ms = 0.0;   // codec time per window frame (overlap included)
    double buffered_ms = 0.0; // audio delivered but not yet played
};

// Wall time until a chunk of `chunk` new frames is ready.
inline double chunk_cost_ms(int chunk, int context, const Timing& t) {
    return chunk * t.generate_ms + (context + chunk) * t.decode_ms;
}

// Size of the next chunk: twice the current one if that arrives before the
// buffer runs dry. If the current size is slower than playback, small chunks
// pause again and again; doubling then costs one pause of about `current`
// frames and saves one overlap decode per `next` frames, so it is done when it
// pays back within PAYBACK_FRAMES. Never shrinks.
inline int next_chunk(int current, int max_chunk, int emitted, int overlap, const Timing& t) {
    const int next = std::min(max_chunk, 2 * current);
    if (next <= current)
        return current;
    if (chunk_cost_ms(next, std::min(overlap, emitted), t) <= 0.9 * t.buffered_ms)
        return next;
    const bool too_slow = chunk_cost_ms(current, overlap, t) > current * FRAME_MS;
    const bool pays_back = current * FRAME_MS * next <= PAYBACK_FRAMES * overlap * t.decode_ms;
    return too_slow && pays_back ? next : current;
}

} // namespace qwen3_tts_stream

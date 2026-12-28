// Chunk-size rule of the Qwen3-TTS streaming path.

#include <catch2/catch_test_macros.hpp>

#include "qwen3_tts_stream.h"

#include <algorithm>

using namespace qwen3_tts_stream;

namespace {

struct Playback {
    double pause_ms = 0.0;
    int largest_chunk = 0;
};

// Stream 160 frames on a device with fixed speeds; the player starts with the first chunk.
Playback play(double generate_ms, double decode_ms, bool grow) {
    Playback r;
    double now = 0.0, play_end = 0.0;
    int chunk = 8;
    for (int emitted = 0; emitted < 160;) {
        const int n = std::min(chunk, 160 - emitted);
        Timing t{generate_ms, decode_ms, 0.0};
        now += chunk_cost_ms(n, std::min(96, emitted), t);
        if (emitted > 0 && now > play_end)
            r.pause_ms += now - play_end;
        play_end = std::max(play_end, now) + n * FRAME_MS;
        r.largest_chunk = std::max(r.largest_chunk, n);
        const bool first = emitted == 0;
        emitted += n;
        t.buffered_ms = play_end - now;
        if (grow && !first)
            chunk = next_chunk(chunk, MAX_CHUNK, emitted, 96, t);
    }
    return r;
}

} // namespace

TEST_CASE("chunks double up to the limit when the buffer covers them", "[unit][qwen3-tts][stream]") {
    const Timing fast{10.0, 0.5, 5000.0};
    CHECK(next_chunk(8, MAX_CHUNK, 16, 96, fast) == 16);
    CHECK(next_chunk(16, MAX_CHUNK, 96, 96, fast) == 32);
    CHECK(next_chunk(32, MAX_CHUNK, 96, 96, fast) == MAX_CHUNK);
    CHECK(next_chunk(MAX_CHUNK, MAX_CHUNK, 96, 96, fast) == MAX_CHUNK);
    CHECK(next_chunk(100, MAX_CHUNK, 96, 96, fast) == 100);
}

TEST_CASE("a chunk that would arrive late is not enlarged", "[unit][qwen3-tts][stream]") {
    // 8 frames keep up (8*55 + 104*0.8 = 523 ms for 640 ms of audio), 16 would take 970 ms.
    CHECK(next_chunk(8, MAX_CHUNK, 96, 96, {55.0, 0.8, 640.0}) == 8);
    CHECK(next_chunk(8, MAX_CHUNK, 96, 96, {55.0, 0.8, 1200.0}) == 16);
}

TEST_CASE("a size that cannot keep up is enlarged", "[unit][qwen3-tts][stream]") {
    // 8*33 + 104*6 = 888 ms for 640 ms of audio.
    CHECK(next_chunk(8, MAX_CHUNK, 96, 96, {33.0, 6.0, 0.0}) == 16);
    // Slow talker, cheap codec: larger chunks would hardly save anything.
    CHECK(next_chunk(8, MAX_CHUNK, 96, 96, {75.0, 1.0, 0.0}) == 8);
}

TEST_CASE("growing chunks cost at most one short pause", "[unit][qwen3-tts][stream]") {
    for (double generate_ms : {5.0, 12.0, 23.5, 33.0, 50.0, 55.0, 68.0, 75.0})
        for (double decode_ms : {0.1, 0.6, 1.0, 2.0, 4.0, 6.0, 9.0}) {
            CAPTURE(generate_ms, decode_ms);
            CHECK(play(generate_ms, decode_ms, true).pause_ms <=
                  play(generate_ms, decode_ms, false).pause_ms + 8 * FRAME_MS);
        }
    // Expensive codec: the growth removes most of the pauses.
    CHECK(play(33.0, 6.0, true).pause_ms < 0.2 * play(33.0, 6.0, false).pause_ms);
    CHECK(play(33.0, 6.0, true).largest_chunk == MAX_CHUNK);
}

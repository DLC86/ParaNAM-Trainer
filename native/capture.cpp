#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>

#if defined(_WIN32)
#define PN_EXPORT extern "C" __declspec(dllexport)
#else
#define PN_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
// PortAudio v19 callback ABI. Python supplies the library's callback pointer
// directly to the same PortAudio instance used to enumerate audio devices.
struct CallbackTime {
    double inputBufferAdcTime, currentTime, outputBufferDacTime;
};

struct BlockTime {
    double adc, dac;
    unsigned long frames;
};

enum State { idle, running, cancel_requested, done };
enum Error { none, wrong_size, incomplete, timing_buffer_full, dropout };

struct Capture {
    Capture(int inputs, int outputs, unsigned long block)
        : inputs(inputs), outputs(outputs), block(block) {}

    const int inputs, outputs;
    const unsigned long block;
    std::atomic<int> state{idle};
    std::atomic<std::size_t> position{0};
    std::atomic<unsigned long> last_block{0};
    std::atomic<bool> monitor{false};
    std::atomic<float> noise{0};
    std::atomic<int> channels[4]{{-1}, {-1}, {-1}, {-1}};
    std::atomic<float> peaks[4]{};
    uint32_t random = 918;

    const float *send = nullptr, *pilot = nullptr;
    float *returned = nullptr, *loopback = nullptr;
    std::size_t length = 0, time_count = 0, time_capacity = 0;
    BlockTime *times = nullptr;
    int in = -1, out = -1, loop_in = -1, loop_out = -1, left = -1, right = -1;
    int error = none;
    unsigned long flags = 0;
};

static_assert(std::atomic<int>::is_always_lock_free);
static_assert(std::atomic<bool>::is_always_lock_free);
static_assert(std::atomic<unsigned long>::is_always_lock_free);
static_assert(std::atomic<std::size_t>::is_always_lock_free);
static_assert(std::atomic<float>::is_always_lock_free);

void peak(std::atomic<float>& target, float value) {
    float previous = target.load(std::memory_order_relaxed);
    while (value > previous && !target.compare_exchange_weak(
        previous, value, std::memory_order_relaxed)) {}
}

void process_idle(Capture& capture, const float* input, float* output, unsigned long frames) {
    float amplitude = capture.noise.load(std::memory_order_relaxed);
    int channels[4];
    for (int i = 0; i < 4; ++i)
        channels[i] = capture.channels[i].load(std::memory_order_relaxed);
    if (!input || (channels[0] < 0 && channels[1] < 0 && amplitude == 0)) return;
    float values[4]{};
    for (unsigned long frame = 0; frame < frames; ++frame) {
        if (amplitude != 0) {
            // Xorshift32 has no state allocation and maps to bounded white noise.
            auto x = capture.random;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            capture.random = x;
            float sample = amplitude * (static_cast<float>(x >> 8) / 8388608.0f - 1.0f);
            for (int i = 2; i < 4; ++i) {
                if (channels[i] >= 0) {
                    output[channels[i]] = sample;
                    values[i] = std::max(values[i], std::abs(sample));
                }
            }
        }
        for (int i = 0; i < 2; ++i)
            if (channels[i] >= 0) values[i] = std::max(values[i], std::abs(input[channels[i]]));
        input += capture.inputs;
        output += capture.outputs;
    }
    for (int i = 0; i < 4; ++i) peak(capture.peaks[i], values[i]);
}
}  // namespace

PN_EXPORT void* pn_capture_new(int inputs, int outputs, unsigned long block) {
    return new (std::nothrow) Capture(inputs, outputs, block);
}

PN_EXPORT void pn_capture_free(Capture* capture) { delete capture; }

PN_EXPORT void pn_capture_idle(Capture* capture, int in, int loop_in, int out, int loop_out) {
    int channels[] = {in, loop_in, out, loop_out};
    for (int i = 0; i < 4; ++i) capture->channels[i].store(channels[i], std::memory_order_relaxed);
}

PN_EXPORT void pn_capture_noise(Capture* capture, float amplitude, float* peaks) {
    capture->noise.store(amplitude, std::memory_order_relaxed);
    for (int i = 0; i < 4; ++i) peaks[i] = capture->peaks[i].exchange(0, std::memory_order_relaxed);
}

PN_EXPORT void pn_capture_monitor(Capture* capture, int enabled) {
    capture->monitor.store(enabled != 0, std::memory_order_relaxed);
}

PN_EXPORT int pn_capture_start(
    Capture* capture, const float* send, const float* pilot, float* returned, float* loopback,
    std::size_t length, BlockTime* times, std::size_t time_capacity,
    int in, int out, int loop_in, int loop_out, int left, int right
) {
    if (capture->state.load(std::memory_order_acquire) != idle) return 0;
    capture->send = send;
    capture->pilot = pilot;
    capture->returned = returned;
    capture->loopback = loopback;
    capture->length = length;
    capture->times = times;
    capture->time_capacity = time_capacity;
    capture->time_count = 0;
    capture->in = in;
    capture->out = out;
    capture->loop_in = loop_in;
    capture->loop_out = loop_out;
    capture->left = left;
    capture->right = right;
    capture->error = none;
    capture->flags = 0;
    capture->position.store(0, std::memory_order_relaxed);
    capture->state.store(running, std::memory_order_release);
    return 1;
}

PN_EXPORT void pn_capture_cancel(Capture* capture) {
    int expected = running;
    capture->state.compare_exchange_strong(expected, cancel_requested);
}

PN_EXPORT int pn_capture_poll(Capture* capture, std::size_t* position, unsigned long* block) {
    int state = capture->state.load(std::memory_order_acquire);
    *position = capture->position.load(std::memory_order_acquire);
    *block = capture->last_block.load(std::memory_order_relaxed);
    return state;
}

PN_EXPORT int pn_capture_finish(Capture* capture, std::size_t* count, unsigned long* flags) {
    if (capture->state.load(std::memory_order_acquire) != done) return -1;
    *count = capture->time_count;
    *flags = capture->flags;
    int error = capture->error;
    capture->state.store(idle, std::memory_order_release);
    return error;
}

PN_EXPORT int pn_capture_callback(
    const void* incoming, void* outgoing, unsigned long frames,
    const CallbackTime* time, unsigned long flags, void* context
) {
    auto& capture = *static_cast<Capture*>(context);
    auto input = static_cast<const float*>(incoming);
    auto output = static_cast<float*>(outgoing);
    if (output) std::fill_n(output, frames * capture.outputs, 0.0f);
    capture.last_block.store(frames, std::memory_order_relaxed);
    int state = capture.state.load(std::memory_order_acquire);
    if (state != running) {
        if (state == cancel_requested) capture.state.store(done, std::memory_order_release);
        if (state == idle && output) process_idle(capture, input, output, frames);
        return 0;  // paContinue
    }

    // paInputOverflow | paOutputUnderflow. Other flags do not imply lost PCM.
    if ((flags & 0x06) || !frames || !input || !output || (capture.block && frames != capture.block)
        || capture.time_count == capture.time_capacity) {
        capture.flags = flags;
        capture.error = (flags & 0x06) ? dropout : (!frames || !input || !output) ? incomplete
            : (capture.block && frames != capture.block) ? wrong_size : timing_buffer_full;
        capture.state.store(done, std::memory_order_release);
        return 0;
    }

    capture.times[capture.time_count++] = {
        time ? time->inputBufferAdcTime : 0, time ? time->outputBufferDacTime : 0, frames,
    };
    auto begin = capture.position.load(std::memory_order_relaxed);
    auto end = begin + std::min<std::size_t>(frames, capture.length - begin);
    bool monitor = capture.monitor.load(std::memory_order_relaxed);
    for (auto frame = begin; frame < end; ++frame) {
        float sample = input[capture.in];
        capture.returned[frame] = sample;
        output[capture.out] = capture.send[frame];
        if (capture.pilot) {
            capture.loopback[frame] = input[capture.loop_in];
            output[capture.loop_out] = capture.pilot[frame];
        }
        if (monitor) {
            if (capture.left >= 0) output[capture.left] = sample;
            if (capture.right >= 0) output[capture.right] = sample;
        }
        input += capture.inputs;
        output += capture.outputs;
    }
    capture.position.store(end, std::memory_order_release);
    if (end == capture.length) capture.state.store(done, std::memory_order_release);
    return 0;
}

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <memory>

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

// Single-producer/single-consumer calibration PCM queue. The audio callback
// never allocates, locks or calls Python; only the stream owner drains it.
constexpr std::size_t tone_capacity = 65536;
struct ToneSample { float value; unsigned generation; };

struct Capture {
    Capture(int inputs, int outputs, unsigned long block)
        : inputs(inputs), outputs(outputs), block(block),
          input_peaks(new std::atomic<float>[inputs]{}),
          output_peaks(new std::atomic<float>[outputs]{}),
          send_gains(new std::atomic<float>[outputs]{}) {}

    const int inputs, outputs;
    const unsigned long block;
    std::unique_ptr<std::atomic<float>[]> input_peaks, output_peaks, send_gains;
    std::atomic<int> state{idle};
    std::atomic<std::size_t> position{0};
    std::atomic<unsigned long> last_block{0};
    std::atomic<bool> monitor{false};
    std::atomic<float> test_amplitude{0};
    std::atomic<double> test_phase_step{0};
    std::atomic<int> channels[4]{{-1}, {-1}, {-1}, {-1}};
    std::atomic<float> peaks[4]{};
    double test_phase = 0; // callback-owned

    // One writer (stream owner), one reader (callback). Odd generations mark a
    // configuration update in progress; even generations identify PCM packets.
    std::atomic<unsigned> tone_generation{0}, tone_ack{0};
    std::atomic<int> tone_in{-1}, tone_out{-1};
    std::atomic<float> tone_rate{48000}, tone_frequency{1000}, tone_target{0};
    std::atomic<std::size_t> tone_read{0}, tone_write{0};
    std::atomic<bool> tone_bad{false};
    ToneSample tone_samples[tone_capacity];
    double tone_phase = 0, tone_gain = 0;  // callback-owned


    const float *send = nullptr, *pilot = nullptr;
    float *returned = nullptr, *loopback = nullptr;
    float *extra = nullptr;
    const int *extra_channels = nullptr;
    int extra_count = 0;
    std::size_t length = 0, time_count = 0, time_capacity = 0;
    BlockTime *times = nullptr;
    int in = -1, out = -1, loop_in = -1, loop_out = -1, left = -1, right = -1;
    int error = none;
    unsigned long flags = 0;
};

static_assert(std::atomic<int>::is_always_lock_free);
static_assert(std::atomic<unsigned>::is_always_lock_free);
static_assert(std::atomic<bool>::is_always_lock_free);
static_assert(std::atomic<unsigned long>::is_always_lock_free);
static_assert(std::atomic<std::size_t>::is_always_lock_free);
static_assert(std::atomic<float>::is_always_lock_free);
static_assert(std::atomic<double>::is_always_lock_free);

void peak(std::atomic<float>& target, float value) {
    float previous = target.load(std::memory_order_relaxed);
    while (value > previous && !target.compare_exchange_weak(
        previous, value, std::memory_order_relaxed)) {}
}

bool process_tone(Capture& c, const float* input, float* output,
                  unsigned long frames, unsigned long flags) {
    unsigned generation = c.tone_generation.load(std::memory_order_acquire);
    if (generation & 1u) return true;
    int out = c.tone_out.load(std::memory_order_relaxed);
    int in = c.tone_in.load(std::memory_order_relaxed);
    float rate = c.tone_rate.load(std::memory_order_relaxed);
    float frequency = c.tone_frequency.load(std::memory_order_relaxed);
    float target = c.tone_target.load(std::memory_order_relaxed);
    if (generation != c.tone_generation.load(std::memory_order_acquire)) return true;
    if (out < 0) {
        c.tone_gain = c.tone_phase = 0;
        return false;
    }
    if (out >= c.outputs || in < 0 || in >= c.inputs || !output || rate <= 0) {
        c.tone_bad.store(true, std::memory_order_release);
        return true;
    }
    auto write = c.tone_write.load(std::memory_order_relaxed);
    const auto read = c.tone_read.load(std::memory_order_acquire);
    bool good = input && !flags && frames && frames <= tone_capacity - (write - read);
    if (!good) c.tone_bad.store(true, std::memory_order_release);
    constexpr double tau = 6.2831853071795864769;
    const double step = 1.0 / (rate * 0.02);
    const double phase_step = tau * frequency / rate;
    for (unsigned long frame = 0; frame < frames; ++frame) {
        c.tone_gain += std::clamp(double(target) - c.tone_gain, -step, step);
        output[frame * c.outputs + out] = float(c.tone_gain * std::sin(c.tone_phase));
        c.tone_phase += phase_step;
        if (c.tone_phase >= tau) c.tone_phase -= tau;
        if (good) {
            c.tone_samples[write % tone_capacity] = {input[frame * c.inputs + in], generation};
            ++write;
        }
    }
    if (good) c.tone_write.store(write, std::memory_order_release);
    if (target == 0 && c.tone_gain == 0)
        c.tone_ack.store(generation, std::memory_order_release);
    return true;
}

void process_idle(Capture& capture, const float* input, float* output, unsigned long frames) {
    float amplitude = capture.test_amplitude.load(std::memory_order_relaxed);
    const double phase_step = capture.test_phase_step.load(std::memory_order_relaxed);
    constexpr double tau = 6.2831853071795864769;
    if (amplitude == 0) capture.test_phase = 0;
    int channels[4];
    for (int i = 0; i < 4; ++i)
        channels[i] = capture.channels[i].load(std::memory_order_relaxed);
    if (!input) return;
    for (int channel = 0; channel < capture.inputs; ++channel) {
        float maximum = 0;
        for (unsigned long frame = 0; frame < frames; ++frame)
            maximum = std::max(maximum, std::abs(input[frame * capture.inputs + channel]));
        peak(capture.input_peaks[channel], maximum);
    }
    float values[4]{};
    const float* first_output = output;
    for (unsigned long frame = 0; frame < frames; ++frame) {
        if (amplitude != 0) {
            float sample = float(amplitude * std::sin(capture.test_phase));
            capture.test_phase += phase_step;
            if (capture.test_phase >= tau) capture.test_phase -= tau;
            for (int channel = 0; channel < capture.outputs; ++channel) {
                const float gain = capture.send_gains[channel].load(std::memory_order_relaxed);
                if (gain != 0) {
                    output[channel] = sample * gain;
                }
            }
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
    for (int channel = 0; channel < capture.outputs; ++channel) {
        if (capture.send_gains[channel].load(std::memory_order_relaxed) == 0) continue;
        float maximum = 0;
        for (unsigned long frame = 0; frame < frames; ++frame)
            maximum = std::max(maximum, std::abs(first_output[frame * capture.outputs + channel]));
        peak(capture.output_peaks[channel], maximum);
    }
}
}  // namespace

PN_EXPORT void* pn_capture_new(int inputs, int outputs, unsigned long block) {
    return new (std::nothrow) Capture(inputs, outputs, block);
}

PN_EXPORT void pn_capture_free(Capture* capture) { delete capture; }

PN_EXPORT void pn_capture_idle(Capture* capture, int in, int loop_in, int out, int loop_out,
                              double phase_step) {
    int channels[] = {in, loop_in, out, loop_out};
    for (int i = 0; i < 4; ++i) capture->channels[i].store(channels[i], std::memory_order_relaxed);
    capture->test_phase_step.store(phase_step, std::memory_order_relaxed);
}

PN_EXPORT void pn_capture_idle_levels(Capture* capture, float amplitude, float* peaks) {
    capture->test_amplitude.store(amplitude, std::memory_order_relaxed);
    for (int i = 0; i < 4; ++i) peaks[i] = capture->peaks[i].exchange(0, std::memory_order_relaxed);
}

PN_EXPORT void pn_capture_send_outputs(Capture* c, const float* gains, int count) {
    for (int channel = 0; channel < c->outputs; ++channel)
        c->send_gains[channel].store(channel < count ? gains[channel] : 0, std::memory_order_relaxed);
}

PN_EXPORT void pn_capture_output_levels(Capture* c, float* levels, int count) {
    for (int channel = 0; channel < std::min(count, c->outputs); ++channel)
        levels[channel] = c->output_peaks[channel].exchange(0, std::memory_order_relaxed);
}

PN_EXPORT void pn_capture_input_levels(Capture* c, float* levels, int count) {
    for (int channel = 0; channel < std::min(count, c->inputs); ++channel)
        levels[channel] = c->input_peaks[channel].exchange(0, std::memory_order_relaxed);
}

PN_EXPORT unsigned pn_capture_tone(Capture* c, int in, int out, float rate,
                                    float frequency, float amplitude) {
    c->tone_generation.fetch_add(1, std::memory_order_acq_rel);
    c->tone_in.store(in, std::memory_order_relaxed);
    c->tone_out.store(out, std::memory_order_relaxed);
    c->tone_rate.store(rate, std::memory_order_relaxed);
    c->tone_frequency.store(frequency, std::memory_order_relaxed);
    c->tone_target.store(amplitude, std::memory_order_relaxed);
    return c->tone_generation.fetch_add(1, std::memory_order_release) + 1;
}

PN_EXPORT std::size_t pn_capture_tone_read(Capture* c, unsigned generation,
    float* samples, std::size_t capacity, int* bad, int* silent) {
    auto read = c->tone_read.load(std::memory_order_relaxed);
    const auto write = c->tone_write.load(std::memory_order_acquire);
    std::size_t count = 0;
    while (read != write && count < capacity) {
        const auto sample = c->tone_samples[read % tone_capacity];
        if (sample.generation == generation) samples[count++] = sample.value;
        ++read;
    }
    c->tone_read.store(read, std::memory_order_release);
    *bad = c->tone_bad.exchange(false, std::memory_order_acq_rel);
    *silent = c->tone_ack.load(std::memory_order_acquire) == generation;
    return count;
}

PN_EXPORT void pn_capture_monitor(Capture* capture, int enabled) {
    capture->monitor.store(enabled != 0, std::memory_order_relaxed);
}

PN_EXPORT int pn_capture_inputs(Capture* c, float* samples, const int* channels, int count) {
    if (c->state.load(std::memory_order_acquire) != idle || count < 0 || count > c->inputs) return 0;
    for (int i = 0; i < count; ++i)
        if (!samples || !channels || channels[i] < 0 || channels[i] >= c->inputs) return 0;
    c->extra = samples;
    c->extra_channels = channels;
    c->extra_count = count;
    return 1;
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
        if (state == idle && !process_tone(capture, input, output, frames, flags) && output)
            process_idle(capture, input, output, frames);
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
        for (int channel = 0; channel < capture.extra_count; ++channel)
            capture.extra[frame * capture.extra_count + channel] = input[capture.extra_channels[channel]];
        output[capture.out] = capture.send[frame];
        for (int channel = 0; channel < capture.outputs; ++channel) {
            const float gain = capture.send_gains[channel].load(std::memory_order_relaxed);
            if (gain != 0) output[channel] = capture.send[frame] * gain;
        }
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

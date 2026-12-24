// SPDX-License-Identifier: GPL-3.0-only
// Vulkan compute engines for the Fast CPU worker.
// - vk_a2_*: A2 forward/backward for a batch of windows. Same math and weight order as the Fast CPU bridge
//   (nam-cpu-trainer A2BackpropT with ParaNAM's conditioning fix), with weights per window.
// - vk_mrstft_*: the gradient of the batch MRSTFT loss of paranam/fast_cpu_loss.py (spectral_gradient).
// Sums run in a fixed order without atomics, so results repeat bit for bit on one device.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <future>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <random>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <cmath>
#include <complex>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <string>
#include <vector>

#ifdef _WIN32
#define PUBLIC extern "C" __declspec(dllexport)
#else
#define PUBLIC extern "C" __attribute__((visibility("default")))
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
// Relative L2 limits: changing arithmetic is allowed a small, bounded
// rounding difference; scheduling/layout changes retain the stricter limit.
static constexpr double kArithmeticRelativeTolerance = 1e-3;
static constexpr double kKernelRelativeTolerance = 1e-4;
static constexpr double kReferenceRepeatTolerance = 1e-5;
// The startup self-check uses random weights, where the FP16 gradient error is
// far larger than on the complete step (RX 7600, packed: 9e-3 against 7e-4).
// It only rejects broken arithmetic; the benchmark applies the 0.1% limit to
// the complete step before a profile is published.
static constexpr double kSelfCheckOutputTolerance = .02;
static constexpr double kSelfCheckGradientTolerance = .05;
#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) throw std::runtime_error(std::string(#x) + " = " + std::to_string(r_)); } while (0)

// SPIR-V compiled from shaders/*.comp by CMake (glslc -mfmt=c)
#define SHADER(name) static const uint32_t kSpv_##name[] =
SHADER(rechannel)
#include "rechannel.inc"
;
SHADER(layer_fwd)
#include "layer_fwd.inc"
;
SHADER(head_fwd)
#include "head_fwd.inc"
;
SHADER(head_bwd)
#include "head_bwd.inc"
;
SHADER(layer_dpre)
#include "layer_dpre.inc"
;
SHADER(layer_dx)
#include "layer_dx.inc"
;
SHADER(layer_wgrad)
#include "layer_wgrad.inc"
;
SHADER(head_wgrad)
#include "head_wgrad.inc"
;
SHADER(rech_wgrad)
#include "rech_wgrad.inc"
;
SHADER(reduce)
#include "reduce.inc"
;
SHADER(reduce_hier)
#include "reduce_hier.inc"
;
SHADER(mr_fwd)
#include "mr_fwd.inc"
;
SHADER(mr_norm)
#include "mr_norm.inc"
;
SHADER(mr_bwd)
#include "mr_bwd.inc"
;
SHADER(mr_ola)
#include "mr_ola.inc"
;
SHADER(loss)
#include "loss.inc"
;
SHADER(loss_level)
#include "loss_level.inc"
;
SHADER(loss_peak)
#include "loss_peak.inc"
;
SHADER(ir_mse)
#include "ir_mse.inc"
;
SHADER(ir_fft)
#include "ir_fft.inc"
;
SHADER(hyper)
#include "hyper.inc"
;
SHADER(gather)
#include "gather.inc"
;
#if defined(PARANAM_COOP_SHADER) && defined(VK_KHR_cooperative_matrix)
SHADER(layer_fwd_coop)
#include "layer_fwd_coop.inc"
;
SHADER(layer_dx_coop)
#include "layer_dx_coop.inc"
;
SHADER(layer_wgrad_coop)
#include "layer_wgrad_coop.inc"
;
#endif
SHADER(layer_fwd_p16)
#include "layer_fwd_p16.inc"
;
SHADER(layer_dx_p16)
#include "layer_dx_p16.inc"
;
SHADER(rechannel_h16)
#include "rechannel_h16.inc"
;
SHADER(layer_fwd_h16)
#include "layer_fwd_h16.inc"
;
SHADER(layer_dpre_h16)
#include "layer_dpre_h16.inc"
;
SHADER(layer_dx_h16)
#include "layer_dx_h16.inc"
;
SHADER(layer_wgrad_h16)
#include "layer_wgrad_h16.inc"
;
SHADER(rech_wgrad_h16)
#include "rech_wgrad_h16.inc"
;
#define ENTRY(name) {#name, kSpv_##name, sizeof kSpv_##name}
struct Spirv { const char* name; const uint32_t* code; size_t bytes; };
const Spirv kShaders[] = {ENTRY(rechannel), ENTRY(layer_fwd), ENTRY(head_fwd), ENTRY(head_bwd), ENTRY(layer_dpre),
                          ENTRY(layer_dx), ENTRY(layer_wgrad), ENTRY(head_wgrad), ENTRY(rech_wgrad), ENTRY(reduce), ENTRY(reduce_hier),
                          ENTRY(mr_fwd), ENTRY(mr_norm), ENTRY(mr_bwd), ENTRY(mr_ola), ENTRY(layer_fwd_p16), ENTRY(layer_dx_p16),
                          ENTRY(rechannel_h16), ENTRY(layer_fwd_h16), ENTRY(layer_dpre_h16),
                          ENTRY(layer_dx_h16), ENTRY(layer_wgrad_h16), ENTRY(rech_wgrad_h16),
                          ENTRY(loss), ENTRY(ir_mse), ENTRY(ir_fft), ENTRY(loss_level), ENTRY(loss_peak), ENTRY(hyper), ENTRY(gather)
#if defined(PARANAM_COOP_SHADER) && defined(VK_KHR_cooperative_matrix)
                          , ENTRY(layer_fwd_coop), ENTRY(layer_dx_coop), ENTRY(layer_wgrad_coop)
#endif
};

thread_local std::string lastError;  // per thread: Full and Lite run on two threads

namespace {
struct Region { uint32_t base = 0, stride = 0; };

// Batch MRSTFT resolutions: FFT size, hop, window length (paranam/fast_cpu_loss.py: RESOLUTIONS)
constexpr int kRes[3][3] = {{1024, 120, 600}, {2048, 240, 1200}, {512, 50, 240}};

constexpr uint32_t kWG = 64;
uint32_t groups(uint32_t n, uint32_t size = kWG) { return (n + size - 1) / size; }

// Allow a stable-only candidate set for reproducible A/B comparisons.
// PARANAM_VULKAN_AUTOTUNE=0 still disables calibration entirely.
bool extendedAutotune(const char* mode) {
    if (const char* value = std::getenv("PARANAM_VULKAN_EXTENDED_AUTOTUNE"))
        return std::atoi(value) != 0;
    return true;  // normal production calibration includes all validated candidates
}

// Cache only kernel choices, never weights or optimizer state. The kind
// contains the layout version; exact keys include device, driver and shape.
// Stable filenames allow the app-wide profile to survive a new binary.
bool readOnlyTune() { return std::getenv("PARANAM_VULKAN_TUNE_READONLY") != nullptr; }
bool recordTuneDefaults() { return !readOnlyTune() && std::getenv("PARANAM_VULKAN_RECORD_DEFAULTS"); }
std::filesystem::path tunePath(const std::string& kind, const std::string& key) {
    const char* dir = std::getenv("PARANAM_VULKAN_TUNE_CACHE_DIR");
    if (!dir || !*dir) return {};
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char c : kind + "|stable-v3|" + key) {
        hash ^= c; hash *= 1099511628211ull;
    }
    return std::filesystem::u8path(dir) / (kind + "-" + std::to_string(hash) + ".tune");
}
template<size_t N> bool loadTune(const std::string& kind,const std::string& key,std::array<int,N>& v) {
    try {
        auto path = tunePath(kind,key);
        if (path.empty()) return false;
        auto read = [&](const std::filesystem::path& file, size_t count) {
            std::ifstream in(file);
            std::string saved;
            std::array<int,N> choice{};
            if (!(in >> std::quoted(saved)) || saved != key) return false;
            for (size_t i=0;i<count;++i) if (!(in >> choice[i])) return false;
            in >> std::ws;
            if (!in.eof()) return false;
            v=choice;
            return true;
        };
        if (read(path,N)) return true;
        if (!readOnlyTune()) return false;
        // Pre-0.10.3 filenames included the compiler timestamp. Read the
        // exact quoted key, not the old hash. Only migrate known layouts:
        // v5 -> v6 adds three optional, disabled-by-default choices.
        for (const auto& entry : std::filesystem::directory_iterator(path.parent_path())) {
            if (!entry.is_regular_file() || entry.path().extension()!=".tune") continue;
            const auto name=entry.path().filename().string();
            if (name.rfind(kind+"-",0)==0 && read(entry.path(),N)) return true;
        }
        if ((kind=="acoustic-v7" || kind=="acoustic-v6") && N==19) {
            for (const auto& entry : std::filesystem::directory_iterator(path.parent_path())) {
                if (!entry.is_regular_file() || entry.path().extension()!=".tune") continue;
                if (entry.path().filename().string().rfind("acoustic-v5-",0)==0 && read(entry.path(),16)) return true;
            }
        }
        return false;
    } catch (const std::exception&) { return false; }
}

// Only the explicit offline benchmark may use a looser synthetic kernel
// precheck. Its published profile must pass the complete resident step at
// the original 0.01% tolerance, including within the same arithmetic mode.
bool offlineKernelProbe() {
    return !readOnlyTune() && std::getenv("PARANAM_VULKAN_BENCHMARK_ARITHMETIC");
}
double kernelProbeTolerance() {
    return offlineKernelProbe() ? 10. * kKernelRelativeTolerance : kKernelRelativeTolerance;
}
bool kernelProbeClose(const std::vector<float>& ref, const float* values, double tolerance) {
    double diff=0., norm=0.;
    for(size_t i=0;i<ref.size();++i) {
        if(!std::isfinite(values[i]) || !std::isfinite(ref[i])) return false;
        const double delta=double(values[i])-ref[i];
        diff+=delta*delta; norm+=double(ref[i])*ref[i];
    }
    return diff<=tolerance*tolerance*norm;
}


template<size_t N> void saveTune(const std::string& kind,const std::string& key,const std::array<int,N>& v) {
    if (readOnlyTune()) return;
    try {
        auto path=tunePath(kind,key);
        if (path.empty()) return;
        auto temp=path;
        temp += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                "." + std::to_string(std::random_device{}()) + ".tmp";
        std::ofstream out(temp);
        out << std::quoted(key);
        for (int i:v) out << ' ' << i;
        out.close();
        std::error_code ec;
        if (out) std::filesystem::rename(temp,path,ec);
        std::filesystem::remove(temp,ec);
    } catch (const std::exception&) {}
}

// Compare two validated variants in ABBA order. Each block contains two
// untimed submissions and four timed submissions; re-recording and pipeline
// creation are outside the GPU timing. Opposite ordering cancels drift.
struct TuneComparison { bool stable=false, faster=false; double reference=0., candidate=0.; };
template<class Choice, class Sample>
TuneComparison compareTune(const char* label, Choice reference, Choice candidate, Sample sample) {
    TuneComparison result;
    for (int attempt=0; attempt<2; ++attempt) {
        double a=sample(reference), b=sample(candidate);
        double c=sample(candidate), d=sample(reference);
        if (!(a>0 && b>0 && c>0 && d>0) || !std::isfinite(a+b+c+d)) {
            std::fprintf(stderr,"Vulkan %s comparison: invalid or noisy sample; not cached\n",label);
            continue;
        }
        result.reference=(a+d)*.5; result.candidate=(b+c)*.5;
        // Both repeated blocks must agree; don't persist unstable results.
        result.stable=std::max(a,d)<=1.10*std::min(a,d) &&
                      std::max(b,c)<=1.10*std::min(b,c);
        result.faster=result.stable && b<a*.99 && c<d*.99;
        std::fprintf(stderr,"Vulkan %s comparison: reference %.3f/%.3f ms, candidate %.3f/%.3f ms (%s)\n",
            label,a,d,b,c,result.stable?(result.faster?"faster":"retained"):"unstable");
        if(result.stable) return result;
    }
    return result;
}
bool firstWarmup(int device) {
    static std::mutex mutex;
    static std::map<int,std::string> scope;
    const char* dir=std::getenv("PARANAM_VULKAN_TUNE_CACHE_DIR");
    // Standalone diagnostics also get a warm-up, without persisting results.
    std::string key=dir?dir:"standalone";
    std::lock_guard<std::mutex> lock(mutex);
    if(scope[device]==key) return false;
    scope[device]=key;return true;
}
template<class Submit> void warmTune(bool physical, int device, Submit submit) {
    // Real work, not a sleep: allow idle clocks to reach operating frequency.
    const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(2);
    submit();
    if(physical && firstWarmup(device)) while(std::chrono::steady_clock::now()<until) submit();
}
template<class Submit> double tuneBlock(Submit timed) {
    for(int attempt=0;attempt<2;++attempt) {
        std::array<double,7> times{};
        for(auto& ms:times) ms=timed();
        if(!std::all_of(times.begin(),times.end(),[](double t){return t>0 && std::isfinite(t);})) continue;
        std::sort(times.begin(),times.end());
        if(times.back()<=1.20*times.front()) return times[3];
    }
    return -1.;
}

// One device, one storage buffer ("arena") holding every array, a host-visible staging buffer, and command
// buffers recorded once and resubmitted. Kernels address the arena by float index (push constants).
// A resident audio allocation is shared by the two widths of one physical GPU.
// They use the same logical device and queue, with external host synchronization.
struct DeviceContext {
    VkInstance inst{}; VkDevice dev{}; std::mutex queueMutex;
    VkQueue sideQueue{};  // second compute queue for the peer width, when requested and available
    ~DeviceContext() { if (dev) vkDestroyDevice(dev, nullptr); if (inst) vkDestroyInstance(inst, nullptr); }
};
struct AudioStorage {
    VkDevice dev{}; VkBuffer buffer{}; VkDeviceMemory memory{}; uint64_t samples = 0, uploaded = 0, revision = 0; bool fp32 = false;
    ~AudioStorage() { if (buffer) vkDestroyBuffer(dev, buffer, nullptr); if (memory) vkFreeMemory(dev, memory, nullptr); }
};
// Shared host cache, independent of GPU, width and model. Exact sample comparison
// protects against hash collisions; identical rounded target audio has the same
// spectra at every width/device. Sharding lets unrelated windows compute in parallel.
struct HostTargetCache {
    struct Entry {
        std::vector<float> samples;
        std::shared_ptr<std::vector<float>> spectra;
        uint64_t age = 0;
    };
    struct Shard {
        std::mutex mutex;
        std::unordered_map<uint64_t, Entry> entries;
        uint64_t bytes = 0, clock = 0;
    };
    std::array<Shard, 16> shards;
    static uint64_t hash(const float* samples, size_t count) {
        uint64_t h = 1469598103934665603ull ^ count;
        for (size_t i = 0; i < count; ++i) {
            uint32_t bits; std::memcpy(&bits, samples+i, 4);
            h = (h ^ bits) * 1099511628211ull;
        }
        return h;
    }
    template<class Compute>
    std::shared_ptr<std::vector<float>> get(uint64_t hash, const float* t, size_t n,
                                            size_t stride, uint64_t budget, bool& hit, Compute compute) {
        hit = false;
        auto& shard = shards[(hash ^ (hash >> 32)) % shards.size()];
        std::lock_guard<std::mutex> lock(shard.mutex);
        auto it = shard.entries.find(hash);
        if (it != shard.entries.end() && it->second.samples.size() == n &&
            it->second.spectra->size() == stride && !std::memcmp(it->second.samples.data(), t, n*4)) {
            it->second.age = ++shard.clock;
            hit = true;
            return it->second.spectra;
        }
        auto spectra = std::make_shared<std::vector<float>>(stride);
        compute(spectra->data());
        // Keep independently computed collisions out of the cache; never return
        // spectra for different samples. A zero budget still computes accurately.
        uint64_t bytes = (uint64_t(n)+stride)*4, maxBytes = budget/shards.size();
        if (it != shard.entries.end() || bytes > maxBytes) return spectra;
        while (shard.bytes + bytes > maxBytes && !shard.entries.empty()) {
            auto oldest = std::min_element(shard.entries.begin(), shard.entries.end(),
                [](const auto& a, const auto& b) { return a.second.age < b.second.age; });
            shard.bytes -= (oldest->second.samples.size()+oldest->second.spectra->size())*4;
            shard.entries.erase(oldest);
        }
        shard.entries.emplace(hash, Entry{std::vector<float>(t,t+n), spectra, ++shard.clock});
        shard.bytes += bytes;
        return spectra;
    }
};
static HostTargetCache hostTargetCache;

// Double complex FFT with cached twiddles and bit-reversal indices. Real input
// packs two samples into one complex transform of half the original size.
struct TargetRealFFT {
    int n;
    std::vector<int> reverse;
    std::vector<std::complex<double>> roots;
    explicit TargetRealFFT(int size) : n(size), reverse(size/2), roots(size/2+1) {
        for (int k = 0; k <= n/2; ++k)
            roots[k] = std::polar(1., -2. * M_PI * k / n);
        for (int i = 1, j = 0; i < n/2; ++i) {
            int bit = n/4;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit; reverse[i] = j;
        }
    }
    void transform(std::vector<std::complex<double>>& a, float* dst) const {
        const int half = n/2;
        for (int i = 1; i < half; ++i) if (i < reverse[i]) std::swap(a[i], a[reverse[i]]);
        for (int len = 2; len <= half; len <<= 1)
            for (int i = 0; i < half; i += len)
                for (int j = 0; j < len/2; ++j) {
                    const auto u = a[i+j], v = a[i+j+len/2] * roots[j*(n/len)];
                    a[i+j] = u+v; a[i+j+len/2] = u-v;
                }
        // Reconstruct X[k] = E[k] + W[k] O[k]. DC/Nyquist are real.
        dst[0] = float(a[0].real()+a[0].imag()); dst[1] = 0.f;
        for (int k = 1; k < half; ++k) {
            const auto v = a[k], u = std::conj(a[half-k]);
            const auto x = .5 * ((v+u) + std::complex<double>(0.,-1.) * roots[k] * (v-u));
            dst[2*k] = float(x.real()); dst[2*k+1] = float(x.imag());
        }
        dst[n] = float(a[0].real()-a[0].imag()); dst[n+1] = 0.f;
    }
};
struct Base {
    std::shared_ptr<DeviceContext> context;
    std::shared_ptr<AudioStorage> audioStorage;
    VkInstance inst{}; VkPhysicalDevice phys{}; VkDevice dev{}; VkQueue queue{}, uploadQueue{}; uint32_t family = 0, uploadFamily = 0;
    bool dualQueue = false;  // this engine submits on the context's second compute queue
    VkBuffer arena{}, staging{}; VkDeviceMemory arenaMem{}, stagingMem{}; float* mapped = nullptr;
    VkDescriptorSetLayout dsl{}; VkDescriptorPool pool{}; VkDescriptorSet set{}; VkPipelineLayout layout{};
    std::map<std::string, VkShaderModule> modules;
    std::map<std::string, VkPipeline> pipes;
    VkCommandPool cpool{}; std::vector<VkCommandBuffer> cmds; VkFence fence{};
    std::vector<VkQueryPool> queryPools;
    double tsPeriod = 1;
    uint32_t timestampBits = 64;
    static constexpr uint32_t kQueries = 256;  // per command buffer
    // Metal counter sample buffers are limited to 4096 entries. HyperA2
    // with resident audio and prefetch can record more than 16 commands.
    static constexpr uint32_t kCommandsPerQueryPool = 4096 / kQueries;
    VkQueryPool queryPool(uint32_t command) const { return queryPools[command / kCommandsPerQueryPool]; }
    static uint32_t queryOffset(uint32_t command) { return command % kCommandsPerQueryPool * kQueries; }
    double elapsedMs(uint64_t a, uint64_t b) const {
        const uint64_t mask = timestampBits >= 64 ? ~uint64_t(0) : (uint64_t(1) << timestampBits) - 1;
        return double((b - a) & mask) * tsPeriod * 1e-6;
    }
    std::vector<std::vector<std::string>> qnames;
    std::vector<double> lastMs;
    std::vector<uint8_t> timingPending;
    std::vector<int> timingAlias;  // deferred timing read from another command's query pool
    // Static step submissions defer the timestamp readback by default: the
    // fence already proves completion, and timings are fetched on demand
    // by timing() only when profiling or balancing asks for them.
    // PARANAM_VULKAN_LAZY_TIMING=0 restores the eager read.
    bool lazyStepTiming = true;
    bool profile = false;
    // PARANAM_VULKAN_PROFILE=layers: a barrier after every dispatch and one timestamp per kernel and layer, so each
    // dispatch is timed alone (overlapping dispatches such as layer_dx and layer_wgrad then run in turn).
    bool profileLayers = false, profileGroups = false, profileDispatches = false;
    // Per-kernel profile totals for stdout: stderr is invisible in the
    // worker log, so PARANAM_VULKAN_PROFILE=layers aggregates here and
    // prints a throttled summary the training log actually shows.
    std::map<std::string, double> profileTot;
    int profileSubmissions = 0;
    int layerTag = -1;  // layer index appended to dispatch names while profiling layers
    std::string deviceName, driver, tag;
    uint32_t subgroupSize = 64;
    uint32_t vendorID = 0, hardwareID = 0, hardwareDriver = 0;
    bool physicalGPU = false, cooperative = false, cooperativeAvailable = false, radv = false;
    // The RMS level dispatch is recorded only when the job's waveform loss
    // can set coefficient 4 (dual_file_esr_level). The worker clears
    // PARANAM_VULKAN_LEVEL_LOSS for every other loss; standalone engines and
    // benchmarks keep the dispatch, whose shader already early-outs on a
    // zero coefficient.
    bool levelLoss = true;
    uint32_t uniformBase = 0, uniformVecs = 1;
    std::string spectralTuneShape = "spectral";
    uint32_t deviceGroupSize = 1;
    bool half16 = false;  // 16-bit storage buffer access, enabled when the device has it
    bool float16 = false;  // fp16 arithmetic, likewise
    uint64_t arenaFloats = 0, stagingFloats = 0;
    VkPhysicalDeviceLimits limits{};
    int B = 1;
    int deviceIndex = -1;  // Vulkan device to open; -1: PARANAM_VULKAN_DEVICE, else the first discrete GPU
    struct UploadSlot {
        VkBuffer gpu{}, host{}; VkDeviceMemory gpuMem{}, hostMem{}; void* data{};
        VkCommandBuffer cmd{}; VkSemaphore ready{}; bool pending = false;
    };
    std::array<UploadSlot, 2> uploads{};
    VkCommandPool uploadPool{};
    bool uploadEnabled = false;
    int selectedUpload = -1;

    uint32_t alloc(uint64_t perWindow, Region& r) {
        r.base = uint32_t(arenaFloats); r.stride = uint32_t(perWindow);
        arenaFloats += perWindow * B;
        return r.base;
    }
    uint32_t allocOnce(uint64_t floats) { uint32_t b = uint32_t(arenaFloats); arenaFloats += floats; return b; }

    // Instance, device and queue; call before laying out the arena (limits are needed to check it).
    void openDevice(const char* name, Base* peer = nullptr) {
        tag = name;
        profile = std::getenv("PARANAM_VULKAN_PROFILE") != nullptr;
        profileDispatches = profile && std::string(std::getenv("PARANAM_VULKAN_PROFILE")) == "dispatches";
        profileLayers = profileDispatches || (profile && std::string(std::getenv("PARANAM_VULKAN_PROFILE")) == "layers");
        profileGroups = profile && std::string(std::getenv("PARANAM_VULKAN_PROFILE")) == "groups";
        if (const char* v = std::getenv("PARANAM_VULKAN_LEVEL_LOSS")) levelLoss = std::atoi(v) != 0;
        if (const char* v = std::getenv("PARANAM_VULKAN_LAZY_TIMING")) lazyStepTiming = std::atoi(v) != 0;
        if (peer) {
            if (!peer->context || !peer->audioStorage) throw std::runtime_error("invalid resident audio owner");
            if (deviceIndex != peer->deviceIndex) throw std::runtime_error("shared resident audio must use the same Vulkan device");
            context = peer->context; audioStorage = peer->audioStorage;
            inst = peer->inst; phys = peer->phys; dev = peer->dev; family = peer->family;
            // Lite and Full already submit from two host threads with private
            // arenas/fences; a second queue in the same family lets the GPU
            // overlap them. Opt-in: PARANAM_VULKAN_DUAL_QUEUE=1.
            const char* dual = std::getenv("PARANAM_VULKAN_DUAL_QUEUE");
            dualQueue = dual && std::atoi(dual) != 0 && context->sideQueue != VK_NULL_HANDLE;
            queue = dualQueue ? context->sideQueue : peer->queue;
            uploadQueue = peer->uploadQueue; uploadFamily = peer->uploadFamily;
            limits = peer->limits; tsPeriod = peer->tsPeriod; timestampBits = peer->timestampBits; deviceName = peer->deviceName;
            driver = peer->driver; radv = peer->radv; subgroupSize = peer->subgroupSize; vendorID = peer->vendorID;
            half16 = peer->half16; float16 = peer->float16;
            hardwareID = peer->hardwareID; hardwareDriver = peer->hardwareDriver; physicalGPU = peer->physicalGPU; cooperativeAvailable = peer->cooperativeAvailable; cooperative = cooperativeAvailable;
            deviceGroupSize = peer->deviceGroupSize;
            return;
        }
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2; app.pApplicationName = "paranam_vulkan_a2";
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        // The Vulkan loader hides portability devices (including MoltenVK)
        // unless the application requests portability enumeration.
#ifdef VK_KHR_portability_enumeration
        const char* portability = "VK_KHR_portability_enumeration";
        uint32_t nx = 0; CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &nx, nullptr));
        std::vector<VkExtensionProperties> xs(nx);
        CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &nx, xs.data()));
        for (const auto& x : xs)
            if (!std::strcmp(x.extensionName, portability)) {
                ici.enabledExtensionCount = 1; ici.ppEnabledExtensionNames = &portability;
                ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            }
#endif
        const char* layer = "VK_LAYER_KHRONOS_validation";
        if (std::getenv("PARANAM_VULKAN_VALIDATION")) { ici.enabledLayerCount = 1; ici.ppEnabledLayerNames = &layer; }
        CHECK(vkCreateInstance(&ici, nullptr, &inst));
        uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, nullptr);
        std::vector<VkPhysicalDevice> devs(nd); vkEnumeratePhysicalDevices(inst, &nd, devs.data());
        if (!nd) throw std::runtime_error("no Vulkan device");
        int want = deviceIndex >= 0 ? deviceIndex
                 : std::getenv("PARANAM_VULKAN_DEVICE") ? std::atoi(std::getenv("PARANAM_VULKAN_DEVICE")) : -1;
        if (want >= int(nd)) throw std::runtime_error("Vulkan device " + std::to_string(want) + " requested but there are " + std::to_string(nd) + " devices");
        if (want >= 0) phys = devs[want];
        else {  // the first discrete GPU, else the first integrated or virtual one; never a software (CPU) device,
                // which trains slower than the Fast CPU engine (ask for it by index, as the tests do on lavapipe)
            phys = VK_NULL_HANDLE;
            int best = 0;
            for (uint32_t i = 0; i < nd; i++) {
                VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(devs[i], &pr);
                int rank = pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3
                         : pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 2 : 0;
                if (rank > best) { best = rank; phys = devs[i]; }
            }
            if (phys == VK_NULL_HANDLE) throw std::runtime_error("no Vulkan GPU (only software Vulkan devices)");
        }
        // A multi-device group is a prerequisite for Vulkan device-group
        // peer memory. Current arenas remain separate logical devices.
        uint32_t ng=0;
        if(vkEnumeratePhysicalDeviceGroups(inst,&ng,nullptr)==VK_SUCCESS && ng) {
            std::vector<VkPhysicalDeviceGroupProperties> gs(ng);
            for(auto& g:gs) g.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
            if(vkEnumeratePhysicalDeviceGroups(inst,&ng,gs.data())==VK_SUCCESS)
                for(const auto& g:gs)
                    for(uint32_t i=0;i<g.physicalDeviceCount;++i)
                        if(g.physicalDevices[i]==phys) deviceGroupSize=g.physicalDeviceCount;
        }
        VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceSubgroupProperties sub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES}; sub.pNext = &drv;
        VkPhysicalDeviceProperties2 pr2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; pr2.pNext = &sub;
        vkGetPhysicalDeviceProperties2(phys, &pr2);
        const VkPhysicalDeviceProperties& pr = pr2.properties;
        deviceName = pr.deviceName;
        driver = std::string(drv.driverName) + (drv.driverInfo[0] ? std::string(" ") + drv.driverInfo : std::string());
        radv = drv.driverID == VK_DRIVER_ID_MESA_RADV;
        subgroupSize = sub.subgroupSize;
        vendorID = pr.vendorID; hardwareID = pr.deviceID; hardwareDriver = pr.driverVersion;
        physicalGPU = pr.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU;
        limits = pr.limits;
        tsPeriod = pr.limits.timestampPeriod > 0 ? pr.limits.timestampPeriod : 1;
        if (VK_API_VERSION_MAJOR(pr.apiVersion) == 1 && VK_API_VERSION_MINOR(pr.apiVersion) < 2)
            throw std::runtime_error(deviceName + " supports Vulkan 1." + std::to_string(VK_API_VERSION_MINOR(pr.apiVersion)) + ", 1.2 is required");
        if (!(sub.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) || !(sub.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)
            || sub.subgroupSize < 4 || sub.subgroupSize > 64)
            throw std::runtime_error(deviceName + ": compute subgroups of 4 to 64 lanes with arithmetic are required");
        if (limits.maxComputeSharedMemorySize < 32768 || limits.maxComputeWorkGroupSize[0] < 256 || limits.maxComputeWorkGroupInvocations < 256)
            throw std::runtime_error(deviceName + ": 32 KB of shared memory and 256-thread workgroups are required");
        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
        family = UINT32_MAX;
        for (uint32_t i = 0; i < nq; i++) if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits) { family = i; break; }
        if (family == UINT32_MAX) throw std::runtime_error("no compute queue");
        timestampBits = qf[family].timestampValidBits;
        float prio[] = {1.f, 1.f, 1.f};
        VkDeviceQueueCreateInfo qci[2]{};
        qci[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci[0].queueFamilyIndex = family; qci[0].queueCount = 1; qci[0].pQueuePriorities = prio;
        uint32_t queueInfos = 1;
        uploadFamily = family;
        bool wantUpload = false;
        if (const char* v = std::getenv("PARANAM_VULKAN_DOUBLE_BUFFER")) wantUpload = std::atoi(v) != 0;
        // Reserve queue index 1 of the compute family for the peer width
        // (Lite/Full overlap) when requested; uploads take the next index.
        bool wantDual = false;
        if (const char* v = std::getenv("PARANAM_VULKAN_DUAL_QUEUE")) wantDual = std::atoi(v) != 0;
        if (wantDual && qf[family].queueCount >= 2) qci[0].queueCount = 2;
        else wantDual = false;
        uint32_t uploadIndex = 0;
        if (wantUpload) {
            // Prefer a dedicated transfer family, otherwise another handle
            // in the compute family. A single queue cannot overlap submissions.
            for (uint32_t i = 0; i < nq; ++i)
                if (qf[i].queueCount && (qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
                    !(qf[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT))) {
                    uploadFamily = i; break;
                }
            if (uploadFamily != family) {
                qci[1].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
                qci[1].queueFamilyIndex = uploadFamily; qci[1].queueCount = 1; qci[1].pQueuePriorities = prio;
                queueInfos = 2;
            } else if (qf[family].queueCount > qci[0].queueCount) {
                uploadIndex = qci[0].queueCount;
                qci[0].queueCount += 1;
            } else wantUpload = false;
        }
        VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDevice16BitStorageFeatures s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        s16.pNext = &f16;
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; features.pNext = &s16;
        vkGetPhysicalDeviceFeatures2(phys, &features);
        half16 = s16.storageBuffer16BitAccess;
        float16 = f16.shaderFloat16;
        VkPhysicalDevice16BitStorageFeatures on16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        on16.storageBuffer16BitAccess = s16.storageBuffer16BitAccess;
        VkPhysicalDeviceShaderFloat16Int8Features onF16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        onF16.shaderFloat16 = f16.shaderFloat16;
        on16.pNext = &onF16;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = queueInfos; dci.pQueueCreateInfos = qci;
        dci.pNext = &on16;
        // Preserve the Vulkan 1.2 FP16 feature chain and also enable the
        // mandatory portability subset extension when the driver advertises it.
        const char* subset = "VK_KHR_portability_subset";
        uint32_t ne = 0; CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, nullptr));
        std::vector<VkExtensionProperties> es(ne);
        CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, es.data()));
        std::vector<const char*> extensions;
        for (const auto& x : es) if (!std::strcmp(x.extensionName, subset)) extensions.push_back(subset);
#if defined(PARANAM_COOP_SHADER) && defined(VK_KHR_cooperative_matrix)
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        const char* requestHalf=std::getenv("PARANAM_VULKAN_FP16");
        if (requestHalf && std::atoi(requestHalf)!=0 && half16 && float16 && subgroupSize == 32 &&
            std::any_of(es.begin(), es.end(), [](const auto& x) {
                return !std::strcmp(x.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
            })) {
            VkPhysicalDeviceFeatures2 caps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; caps.pNext = &cm;
            vkGetPhysicalDeviceFeatures2(phys, &caps);
            VkPhysicalDeviceCooperativeMatrixPropertiesKHR stages{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; props.pNext = &stages;
            vkGetPhysicalDeviceProperties2(phys, &props);
            auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            uint32_t count = 0;
            if (cm.cooperativeMatrix && (stages.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                get && get(phys, &count, nullptr) == VK_SUCCESS) {
                std::vector<VkCooperativeMatrixPropertiesKHR> modes(count);
                for (auto& m : modes) m.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (get(phys, &count, modes.data()) == VK_SUCCESS)
                    cooperative = std::any_of(modes.begin(), modes.end(), [](const auto& m) {
                        return m.MSize == 16 && m.NSize == 16 && m.KSize == 16 && m.scope == VK_SCOPE_SUBGROUP_KHR &&
                            m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR;
                    });
            }
            if (cooperative) {
                cm.cooperativeMatrixRobustBufferAccess = VK_FALSE;
                onF16.pNext = &cm;
                extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
            }
        }
#endif
        dci.enabledExtensionCount = uint32_t(extensions.size()); dci.ppEnabledExtensionNames = extensions.data();
        VkResult created = vkCreateDevice(phys, &dci, nullptr, &dev);
        if (created != VK_SUCCESS && cooperative) {
            cooperative = false;
            onF16.pNext = nullptr;
            extensions.pop_back();
            dci.enabledExtensionCount = uint32_t(extensions.size());
            created = vkCreateDevice(phys, &dci, nullptr, &dev);
        }
        if (created != VK_SUCCESS && (wantUpload || wantDual)) {
            wantUpload = false; wantDual = false; uploadFamily = family; qci[0].queueCount = 1;
            dci.queueCreateInfoCount = 1;
            CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        } else CHECK(created);
        cooperativeAvailable = cooperative;
        vkGetDeviceQueue(dev, family, 0, &queue);
        if (wantUpload) vkGetDeviceQueue(dev, uploadFamily, uploadFamily == family ? uploadIndex : 0, &uploadQueue);
        // Software Vulkan CI can exercise the exact slot and semaphore path
        // on one queue. This is diagnostic only and never enabled by the UI.
        if (!uploadQueue && std::getenv("PARANAM_VULKAN_TEST_UPLOAD_QUEUE") &&
            std::getenv("PARANAM_VULKAN_DOUBLE_BUFFER") && std::atoi(std::getenv("PARANAM_VULKAN_DOUBLE_BUFFER"))) {
            uploadQueue = queue; uploadFamily = family;
        }
        context = std::make_shared<DeviceContext>();
        context->inst = inst; context->dev = dev;
        if (wantDual) vkGetDeviceQueue(dev, family, 1, &context->sideQueue);
    }

    uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid = 0) {
        VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want && !(mp.memoryTypes[i].propertyFlags & avoid))
                return i;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
        throw std::runtime_error("no memory type");
    }

    uint64_t heapFree(uint32_t heapIndex, bool& tracked) {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        tracked = false;
#ifdef VK_EXT_memory_budget
        uint32_t n = 0;
        if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr) == VK_SUCCESS) {
            std::vector<VkExtensionProperties> extensions(n);
            if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, extensions.data()) == VK_SUCCESS &&
                std::any_of(extensions.begin(), extensions.end(), [](const VkExtensionProperties& e) {
                    return std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
                })) {
                VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
                VkPhysicalDeviceMemoryProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
                props.pNext = &budget;
                vkGetPhysicalDeviceMemoryProperties2(phys, &props);
                if (budget.heapBudget[heapIndex]) {
                    tracked = true;
                    return budget.heapBudget[heapIndex] > budget.heapUsage[heapIndex] ?
                        budget.heapBudget[heapIndex] - budget.heapUsage[heapIndex] : 0;
                }
            }
        }
#endif
        // Without live usage data, budget only a quarter of the heap, not its full capacity.
        return mp.memoryHeaps[heapIndex].size / 4;
    }

    uint64_t audioBudget() {
        // Query the heap of a storage buffer, as selected by makeBuffer.
        VkBuffer buffer{};
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = 4;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        CHECK(vkCreateBuffer(dev, &bi, nullptr, &buffer));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, buffer, &req);
        vkDestroyBuffer(dev, buffer, nullptr);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        uint32_t type = memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        bool tracked;
        uint64_t free = heapFree(mp.memoryTypes[type].heapIndex, tracked);
        // Keep 20% and a minimum 128 MiB of headroom. The host subtracts
        // additional arenas that coexist with the current training engine.
        uint64_t reserve = std::max<uint64_t>(128ull << 20, free / 5);
        return free > reserve ? free - reserve : 0;
    }

    void makeBuffer(uint64_t bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, VkBuffer& buf, VkDeviceMemory& mem, VkMemoryPropertyFlags avoid = 0, bool sharedUpload = false, bool residentAudio = false) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = bytes; bi.usage = usage;
        uint32_t families[] = {family, uploadFamily};
        if (sharedUpload && family != uploadFamily) {
            bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
            bi.queueFamilyIndexCount = 2; bi.pQueueFamilyIndices = families;
        }
        CHECK(vkCreateBuffer(dev, &bi, nullptr, &buf));
        VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = req.size;
        ai.memoryTypeIndex = memType(req.memoryTypeBits, props, avoid);
        if (residentAudio) {
            VkPhysicalDeviceMemoryProperties mp{};
            vkGetPhysicalDeviceMemoryProperties(phys, &mp);
            bool tracked;
            uint64_t free = heapFree(mp.memoryTypes[ai.memoryTypeIndex].heapIndex, tracked);
            uint64_t reserve = std::max<uint64_t>(128ull << 20, free / 5);
            // Recheck the actual allocation immediately before vkAllocateMemory,
            // including alignment and the upcoming arena/staging allocations.
            uint64_t needed = req.size + 4*(arenaFloats+stagingFloats);
            if (free <= reserve || needed > free-reserve)
                throw std::runtime_error("resident audio exceeds safe Vulkan memory budget");
        }
        CHECK(vkAllocateMemory(dev, &ai, nullptr, &mem));
        CHECK(vkBindBufferMemory(dev, buf, mem, 0));
    }

    // Buffers, descriptor set, pipeline layout, command buffers; after the arena layout is known.
    void openBuffers(int commandBuffers, uint64_t optionalArenaStart=0, uint32_t* optionalSize=nullptr) {
        const uint64_t originalArena = arenaFloats, originalStaging = stagingFloats;
        layoutTargetCache(commandBuffers);
        if (arenaFloats >= (1ull << 32)) throw std::runtime_error("arena too large");
        if (arenaFloats * 4 > limits.maxStorageBufferRange)
            throw std::runtime_error(deviceName + ": a " + std::to_string(arenaFloats * 4 / 1000000) + " MB storage buffer exceeds the device limit; reduce NY or batch size");
        auto allocateBuffers = [&]() {
            makeBuffer(arenaFloats * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, arena, arenaMem, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            makeBuffer(stagingFloats * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, staging, stagingMem);
        };
        try { allocateBuffers(); }
        catch (const std::runtime_error&) {
            if (!residualEnabled() && !(optionalSize && *optionalSize)) throw;
            if (staging) vkDestroyBuffer(dev, staging, nullptr);
            if (stagingMem) vkFreeMemory(dev, stagingMem, nullptr);
            if (arena) vkDestroyBuffer(dev, arena, nullptr);
            if (arenaMem) vkFreeMemory(dev, arenaMem, nullptr);
            staging = arena = VK_NULL_HANDLE; stagingMem = arenaMem = VK_NULL_HANDLE;
            if (optionalSize && *optionalSize) {
                arenaFloats = optionalArenaStart;
                *optionalSize = 0;
                std::fprintf(stderr, "WARNING: IR FFT allocation failed; using direct FIR.\n");
            } else {
                disableTargetCache(originalArena, originalStaging);
                --commandBuffers;
                std::fprintf(stderr, "WARNING: MRSTFT target cache allocation failed; using dual-real FFT.\n");
            }
            allocateBuffers();
        }
        if (residualEnabled())
            std::fprintf(stderr, "Vulkan MRSTFT target cache: %zu windows (%llu MiB) on %s\n",
                         targetCache.size(), (unsigned long long)(targetCache.size()*cacheStride*4/(1ull<<20)), deviceName.c_str());
        CHECK(vkMapMemory(dev, stagingMem, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&mapped)));

        VkDescriptorSetLayoutBinding bindings[] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.bindingCount = 3; dli.pBindings = bindings;
        CHECK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
        VkDescriptorPoolSize ps[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 1; dpi.poolSizeCount = 2; dpi.pPoolSizes = ps;
        CHECK(vkCreateDescriptorPool(dev, &dpi, nullptr, &pool));
        VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsa.descriptorPool = pool; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &dsl;
        CHECK(vkAllocateDescriptorSets(dev, &dsa, &set));
        VkDescriptorBufferInfo dbi[] = {{arena, 0, VK_WHOLE_SIZE},
            {audioStorage ? audioStorage->buffer : arena, 0, VK_WHOLE_SIZE},
            {arena, uint64_t(uniformBase)*4, uint64_t(uniformVecs)*16}};
        VkWriteDescriptorSet wr[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].dstSet = set;
            wr[i].dstBinding = i; wr[i].descriptorCount = 1;
            wr[i].descriptorType = i == 2 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i];
        }
        vkUpdateDescriptorSets(dev, 3, wr, 0, nullptr);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
        pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        CHECK(vkCreatePipelineLayout(dev, &pli, nullptr, &layout));

        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        for (uint32_t first = 0; first < uint32_t(commandBuffers); first += kCommandsPerQueryPool) {
            qpi.queryCount = kQueries * std::min(kCommandsPerQueryPool, uint32_t(commandBuffers) - first);
            queryPools.push_back(VK_NULL_HANDLE);
            CHECK(vkCreateQueryPool(dev, &qpi, nullptr, &queryPools.back()));
        }
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex = family;
        cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        CHECK(vkCreateCommandPool(dev, &cpi, nullptr, &cpool));
        cmds.resize(commandBuffers); qnames.resize(commandBuffers); lastMs.assign(commandBuffers, 0); timingPending.assign(commandBuffers,0); timingAlias.assign(commandBuffers,-1);
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cai.commandPool = cpool; cai.commandBufferCount = commandBuffers;
        CHECK(vkAllocateCommandBuffers(dev, &cai, cmds.data()));
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; CHECK(vkCreateFence(dev, &fi, nullptr, &fence));
    }

    virtual ~Base() {
        if (targetGpuHits || targetGpuMisses)
            std::fprintf(stderr, "Vulkan MRSTFT target cache summary (%s): GPU hits %llu, misses %llu; RAM hits %llu, FP64 calculations %llu\\n",
                         deviceName.c_str(), (unsigned long long)targetGpuHits, (unsigned long long)targetGpuMisses,
                         (unsigned long long)targetHostHits.load(), (unsigned long long)targetHostMisses.load());
        if (!dev) { if (inst) vkDestroyInstance(inst, nullptr); return; }
        if (context) {
            std::lock_guard<std::mutex> lock(context->queueMutex);
            vkDeviceWaitIdle(dev);
        } else vkDeviceWaitIdle(dev);
        destroyUploads();
        for (auto& p : pipes) vkDestroyPipeline(dev, p.second, nullptr);
        for (auto& m : modules) vkDestroyShaderModule(dev, m.second, nullptr);
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (cpool) vkDestroyCommandPool(dev, cpool, nullptr);
        for (auto query : queryPools) if (query) vkDestroyQueryPool(dev, query, nullptr);
        if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
        if (pool) vkDestroyDescriptorPool(dev, pool, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        if (arena) vkDestroyBuffer(dev, arena, nullptr);
        if (arenaMem) vkFreeMemory(dev, arenaMem, nullptr);
        if (staging) vkDestroyBuffer(dev, staging, nullptr);
        if (stagingMem) vkFreeMemory(dev, stagingMem, nullptr);
        audioStorage.reset();
        if (!context) { vkDestroyDevice(dev, nullptr); vkDestroyInstance(inst, nullptr); }
    }

    // Only the two streamed input/target slots are duplicated, never the
    // activation arena, model, moments or resident dataset.
    void destroyUploads() {
        for (auto& u : uploads) {
            if (u.ready) vkDestroySemaphore(dev, u.ready, nullptr);
            if (u.data) vkUnmapMemory(dev, u.hostMem);
            if (u.host) vkDestroyBuffer(dev, u.host, nullptr);
            if (u.hostMem) vkFreeMemory(dev, u.hostMem, nullptr);
            if (u.gpu) vkDestroyBuffer(dev, u.gpu, nullptr);
            if (u.gpuMem) vkFreeMemory(dev, u.gpuMem, nullptr);
            u = UploadSlot{};
        }
        if (uploadPool) vkDestroyCommandPool(dev, uploadPool, nullptr);
        uploadPool = VK_NULL_HANDLE; uploadEnabled = false;
    }

    bool allocateUploads(uint64_t bytes) {
        if (!uploadQueue) return false;
        if (uploadEnabled) return true;
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        uint64_t heap = 0;
        uint32_t heapIndex = 0;
        for (uint32_t i = 0; i < mp.memoryHeapCount; ++i)
            if ((mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mp.memoryHeaps[i].size > heap) {
                heap = mp.memoryHeaps[i].size; heapIndex = i;
            }
        // Per width/device, cap both slots together to 32 MiB and 1/128
        // of the largest local heap. Allocation is attempted after audio residency.
        uint64_t budget = std::min<uint64_t>(32ull << 20, heap / 128);
#ifdef VK_EXT_memory_budget
        uint32_t n = 0;
        if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr) == VK_SUCCESS) {
            std::vector<VkExtensionProperties> extensions(n);
            if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, extensions.data()) == VK_SUCCESS &&
                std::any_of(extensions.begin(), extensions.end(), [](const VkExtensionProperties& e) {
                    return std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
                })) {
                VkPhysicalDeviceMemoryBudgetPropertiesEXT budgetInfo{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
                VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
                mp2.pNext = &budgetInfo;
                vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);
                const uint64_t free = budgetInfo.heapBudget[heapIndex] > budgetInfo.heapUsage[heapIndex] ?
                    budgetInfo.heapBudget[heapIndex] - budgetInfo.heapUsage[heapIndex] : 0;
                budget = std::min(budget, free / 16);
            }
        }
#endif
        if (!bytes || bytes * 2 > budget) return false;
        try {
            VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pi.queueFamilyIndex = uploadFamily;
            CHECK(vkCreateCommandPool(dev, &pi, nullptr, &uploadPool));
            for (auto& u : uploads) {
                makeBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, u.gpu, u.gpuMem, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, true);
                makeBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                           u.host, u.hostMem);
                CHECK(vkMapMemory(dev, u.hostMem, 0, VK_WHOLE_SIZE, 0, &u.data));
                VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
                CHECK(vkCreateSemaphore(dev, &si, nullptr, &u.ready));
                VkCommandBufferAllocateInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                ci.commandPool = uploadPool; ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ci.commandBufferCount = 1;
                CHECK(vkAllocateCommandBuffers(dev, &ci, &u.cmd));
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                CHECK(vkBeginCommandBuffer(u.cmd, &bi));
                VkBufferCopy region{0, 0, bytes};
                vkCmdCopyBuffer(u.cmd, u.host, u.gpu, 1, &region);
                CHECK(vkEndCommandBuffer(u.cmd));
            }
            uploadEnabled = true; return true;
        } catch (const std::exception&) {
            destroyUploads(); return false;
        }
    }

    bool enqueueUpload(int slot, const float* input, uint64_t inBytes, const float* target, uint64_t targetBytes) {
        if (!uploadEnabled || slot < 0 || slot > 1 || !input || !target) return false;
        auto& u = uploads[slot];
        // The caller can reuse a slot only after its consuming compute fence.
        if (u.pending) return false;
        std::memcpy(u.data, input, size_t(inBytes));
        std::memcpy(static_cast<char*>(u.data) + inBytes, target, size_t(targetBytes));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1;
        si.pCommandBuffers = &u.cmd; si.signalSemaphoreCount = 1; si.pSignalSemaphores = &u.ready;
        {
            std::lock_guard<std::mutex> lock(context->queueMutex);
            CHECK(vkQueueSubmit(uploadQueue, 1, &si, VK_NULL_HANDLE));
        }
        u.pending = true;
        return true;
    }

    // Pipeline of a shader with specialization constants 0..n-1
    VkPipeline pipe(const std::string& name, const std::vector<int>& spec) {
        std::string key = name;
        for (int v : spec) key += "/" + std::to_string(v);
        auto it = pipes.find(key); if (it != pipes.end()) return it->second;
        if (!modules.count(name)) {
            const Spirv* spv = nullptr;
            for (auto& sh : kShaders) if (name == sh.name) spv = &sh;
            if (!spv) throw std::runtime_error("missing shader " + name);
            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mi.codeSize = spv->bytes; mi.pCode = spv->code;
            CHECK(vkCreateShaderModule(dev, &mi, nullptr, &modules[name]));
        }
        std::vector<VkSpecializationMapEntry> me;
        for (uint32_t i = 0; i < spec.size(); i++) me.push_back({i, 4 * i, 4});
        VkSpecializationInfo si{uint32_t(me.size()), me.data(), spec.size() * 4, spec.data()};
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, modules[name], "main", &si};
        ci.layout = layout;
        CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipes[key]));
        return pipes[key];
    }

    // Batch MRSTFT gradient (kRes): windows and twiddles (`constants`, at constBase), per-frame buffers, passes.
    struct Res { int fft, hop, length, log; uint32_t count, bins, win, tw, spec, part, frames, norm, all, compact, floorBits; } res[3];
    bool compactPartials = false;
    int mrWG = 256;
    std::array<int,3> mrResolutionWG{256,256,256};
    int olaWG=256, fusedOLA=1;
    int resolutionWG(const Res& r) const { return mrResolutionWG[size_t(&r-res)]; }
    uint32_t partialSize(const Res& r) const { return compactPartials ? 2 : 2 * r.count; }
    std::vector<float> constants;
    uint32_t constBase = 0;
    // Experimental double-precision target spectra, cached in a bounded device-local LRU.
    // The host retains only the original window for exact cache-key comparison.
    struct CachedTarget {
        std::vector<float> samples; uint64_t age = 0, hash = 0;
        uint32_t residentOffset = UINT32_MAX;
    };
    std::vector<CachedTarget> targetCache;
    std::unordered_map<uint32_t,size_t> residentSlots;
    uint64_t residentRevision = 0;
    int targetIndexPolicy = 0; // 0 content reference, -1 compare, 1 resident lookup
    unsigned lookupTrials=0;
    double indexedLookupNs=0., referenceLookupNs=0.;
    uint64_t cacheClock = 0, cacheStride = 0, sCacheIndex = 0, sCacheData = 0;
    uint32_t cacheBase = 0, cacheIndex = 0, cacheSamples = 0;
    int cacheCommand = -1;
    bool residentSpectraPrepared = false, cacheUploadPending = false;
    uint64_t hostCacheBudget = 512ull << 20;
    unsigned targetThreads = 4;
    uint64_t targetGpuHits = 0, targetGpuMisses = 0;
    std::atomic<uint64_t> targetHostHits{0}, targetHostMisses{0};
    bool residualEnabled() const { return cacheCommand >= 0; }

    void layoutTargetCache(int& commands) {
        const char* mode = std::getenv("PARANAM_VULKAN_MRSTFT_RESIDUAL");
        if (!cacheSamples || !mode || std::string(mode) != "1") return;
        for (auto& r : res) cacheStride += uint64_t(r.count) * r.bins * 2;
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        uint64_t heap = 0;
        for (uint32_t i = 0; i < mp.memoryHeapCount; ++i)
            if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                heap = std::max(heap, uint64_t(mp.memoryHeaps[i].size));
        // Per engine, at most 256 MiB by default, and at most 1/64 of a local heap.
        // Leave headroom for the other width, audio, optimizer and model arenas.
        uint64_t budget = 256ull << 20;
        if (const char* value = std::getenv("PARANAM_VULKAN_MRSTFT_HOST_CACHE_MB")) {
            double mb = std::atof(value);
            if (std::isfinite(mb) && mb >= 0.) hostCacheBudget = uint64_t(std::min(mb, 4096.) * (1ull << 20));
        }
        if (const char* value = std::getenv("PARANAM_VULKAN_MRSTFT_THREADS"))
            targetThreads = unsigned(std::max(1, std::min(16, std::atoi(value))));
        if (const char* value = std::getenv("PARANAM_VULKAN_MRSTFT_CACHE_MB")) {
            double mb = std::atof(value);
            if (!std::isfinite(mb) || mb <= 0.) return;
            budget = uint64_t(std::min(mb, 512.) * (1ull << 20));
        }
        budget = std::min(budget, heap / 64);
        const uint64_t limit = limits.maxStorageBufferRange / 4;
        if (arenaFloats + B >= limit) return;
        uint64_t slots = std::min(budget / (4 * cacheStride), (limit - arenaFloats - B) / cacheStride);
        if (slots < uint64_t(B)) {
            std::fprintf(stderr, "WARNING: MRSTFT target cache budget too small; using dual-real FFT.\n");
            return;
        }
        targetCache.resize(size_t(slots));
        // Resident offsets index an immutable upload (revision-invalidated on
        // re-upload), so offset lookup is exact and avoids stacking, hashing
        // and comparing every target window on every step. Content lookup
        // remains available for A/B and deterministic runs.
        targetIndexPolicy=1;
        if (const char* v=std::getenv("PARANAM_VULKAN_TARGET_INDEX")) targetIndexPolicy=std::atoi(v)!=0 ? 1 : 0;
        if (const char* d=std::getenv("PARANAM_VULKAN_DETERMINISTIC")) if(std::atoi(d)) targetIndexPolicy=0;
        cacheIndex = allocOnce(B);
        cacheBase = allocOnce(slots * cacheStride);
        sCacheIndex = stagingFloats; stagingFloats += B;
        sCacheData = stagingFloats; stagingFloats += uint64_t(B) * cacheStride;
        cacheCommand = commands++;
    }
    void disableTargetCache(uint64_t oldArena, uint64_t oldStaging) {
        targetCache.clear(); residentSlots.clear(); cacheCommand = -1;
        arenaFloats = oldArena; stagingFloats = oldStaging;
    }
    // FP64 windowing and real FFT, with reusable plans per worker.
    void computeTargetSpectra(const float* target, float* dst) {
        static const std::map<int, TargetRealFFT> plans = {
            {512, TargetRealFFT(512)}, {1024, TargetRealFFT(1024)}, {2048, TargetRealFFT(2048)}};
        for (auto& r : res) {
            const auto& fft = plans.at(r.fft);
            std::vector<std::complex<double>> a(r.fft/2);
            const int pad = r.fft / 2;
            auto sample = [&](uint32_t f, int j) {
                const int q = int(f * r.hop) + j, n = int(cacheSamples);
                const int i = q < pad ? pad-q : (q < n+pad ? q-pad : 2*n+pad-2-q);
                return double(target[i]) * constants[r.win-constBase+j];
            };
            for (uint32_t f = 0; f < r.count; ++f) {
                for (int j = 0; j < r.fft/2; ++j)
                    a[j] = {sample(f,2*j), sample(f,2*j+1)};
                fft.transform(a, dst);
                dst += 2*r.bins;
            }
        }
    }
    void refreshResidentIndex() {
        if (!audioStorage || residentRevision==audioStorage->revision) return;
        residentRevision=audioStorage->revision;
        residentSlots.clear();
        for(auto& slot:targetCache) slot.residentOffset=UINT32_MAX;
    }
    void forgetResidentSlot(size_t slot) {
        auto& item=targetCache[slot];
        if(item.residentOffset!=UINT32_MAX) {
            residentSlots.erase(item.residentOffset);
            item.residentOffset=UINT32_MAX;
        }
    }
    size_t residentLookup(uint32_t offset) const {
        auto it=residentSlots.find(offset);
        return it==residentSlots.end() ? targetCache.size() : it->second;
    }
    size_t contentLookup(const float* t,uint64_t hash,size_t& oldest,uint64_t epoch) const {
        oldest=targetCache.size();
        for(size_t i=0;i<targetCache.size();i++) {
            const auto& item=targetCache[i];
            if(item.hash==hash && !item.samples.empty() && !std::memcmp(item.samples.data(),t,size_t(cacheSamples)*4)) return i;
            if(item.age!=epoch && (oldest==targetCache.size() || item.age<targetCache[oldest].age)) oldest=i;
        }
        return targetCache.size();
    }
    // Fast resident hit path: no target stacking, hashing, FFT or upload.
    // Upload revision invalidates IDs shared by peer engines. A miss falls
    // through to the exact content cache and the existing FP64 transforms.
    bool prepareCachedResident(const uint32_t* starts) {
        if(!residualEnabled() || targetIndexPolicy!=1 || !audioStorage) return false;
        refreshResidentIndex();
        std::vector<size_t> slots(B);
        for(int b=0;b<B;b++) {
            slots[b]=residentLookup(starts[b]);
            if(slots[b]==targetCache.size()) return false;
        }
        if(cacheUploadPending) run(cacheCommand,"target spectra cache");
        const auto epoch=++cacheClock;
        for(int b=0;b<B;b++) {
            auto slot=slots[b]; targetCache[slot].age=epoch;
            uint32_t index=uint32_t(slot);
            std::memcpy(mapped+sCacheIndex+b,&index,4);
        }
        targetGpuHits+=B;
        return true;
    }
    void prepareSpectra(const float* targets,const uint32_t* starts=nullptr) {
        if (!residualEnabled()) return;
        if(starts) refreshResidentIndex();
        // A caller may prepare twice before a step; flush the first upload before
        // overwriting its staging region. Normal training submits upload + step together.
        if (cacheUploadPending) run(cacheCommand, "target spectra cache");
        const uint32_t invalid = UINT32_MAX;
        auto put = [&](int b, uint32_t value) { std::memcpy(mapped+sCacheIndex+b, &value, 4); };
        if (!targets) { for (int b = 0; b < B; ++b) put(b, invalid); return; }
        const uint64_t epoch = ++cacheClock;
        std::vector<size_t> misses;
        for (int b = 0; b < B; ++b) {
            const float* t = targets + size_t(b)*cacheSamples;
            uint64_t hash=0;
            size_t slot=targetCache.size(), oldest=targetCache.size();
            bool contentChecked=false;
            if(starts && targetIndexPolicy!=0) {
                if(targetIndexPolicy<0) {
                    // Paired measurements on actual hits. Verify every probed
                    // offset against exact samples before selecting.
                    double indexNs=0., refNs=0.;
                    auto direct=[&](){auto at=std::chrono::steady_clock::now();size_t i=residentLookup(starts[b]);
                        indexNs=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-at).count();return i;};
                    auto reference=[&](){auto at=std::chrono::steady_clock::now();hash=HostTargetCache::hash(t,cacheSamples);
                        size_t i=contentLookup(t,hash,oldest,epoch);contentChecked=true;
                        refNs=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-at).count();return i;};
                    size_t indexed, ref;
                    if(lookupTrials%2) {indexed=direct();ref=reference();}
                    else {ref=reference();indexed=direct();}
                    slot=ref;
                    if(indexed!=targetCache.size()) {
                        if(indexed!=ref) { targetIndexPolicy=0;residentSlots.clear(); }
                        else {
                            indexedLookupNs+=indexNs; referenceLookupNs+=refNs;
                            if(++lookupTrials>=16) {
                                targetIndexPolicy=indexedLookupNs<referenceLookupNs*.99 ? 1 : 0;
                                std::fprintf(stderr,"Vulkan resident spectrum index autotune: %s\n",targetIndexPolicy ? "offset" : "content");
                            }
                        }
                    }
                } else slot=residentLookup(starts[b]);
            }
            if(slot==targetCache.size() && !contentChecked) {
                hash=HostTargetCache::hash(t,cacheSamples);
                slot=contentLookup(t,hash,oldest,epoch);
            }
            if(slot==targetCache.size()) {
                if(oldest==targetCache.size()) throw std::runtime_error("MRSTFT target cache has no free slot");
                slot=oldest;
                forgetResidentSlot(slot);
                auto& item=targetCache[slot];
                item.samples.assign(t,t+cacheSamples);
                item.hash=hash;
                misses.push_back(slot);
            }
            if(starts && targetIndexPolicy!=0) {
                forgetResidentSlot(slot);
                targetCache[slot].residentOffset=starts[b];
                residentSlots[starts[b]]=slot;
            }
            targetCache[slot].age = epoch;
            put(b, uint32_t(slot));
        }
        targetGpuMisses += misses.size();
        targetGpuHits += uint64_t(B)-misses.size();
        if (misses.empty()) return;
        // Parallelize new target windows. A shared, bounded host LRU prevents
        // redoing the same FP64 transform for every width/GPU or epoch.
        std::atomic<size_t> next{0};
        auto work = [&]() {
            for (;;) {
                size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= misses.size()) return;
                const auto& item = targetCache[misses[i]];
                bool hit = false;
                auto spectra = hostTargetCache.get(item.hash, item.samples.data(), cacheSamples,
                    size_t(cacheStride), hostCacheBudget, hit, [&](float* dst) { computeTargetSpectra(item.samples.data(), dst); });
                (hit ? targetHostHits : targetHostMisses).fetch_add(1, std::memory_order_relaxed);
                std::memcpy(mapped+sCacheData+i*cacheStride, spectra->data(), size_t(cacheStride)*4);
            }
        };
        std::vector<std::future<void>> workers;
        for (size_t i = 1; i < std::min<size_t>(targetThreads, misses.size()); ++i) {
            try { workers.push_back(std::async(std::launch::async, work)); }
            catch (const std::system_error&) { break; } // limited CPU/process quota
        }
        work();
        for (auto& task : workers) task.get();
        begin(cacheCommand);
        for (size_t i = 0; i < misses.size(); ++i)
            copy(sCacheData+i*cacheStride, cacheBase+misses[i]*cacheStride, cacheStride, true);
        barrier(); end();
        cacheUploadPending = true;
    }
    void copyTargetIndices() {
        if (residualEnabled()) copy(sCacheIndex, cacheIndex, B, true);
    }
    void prepareResidentSpectra() {
        if (!residentSpectraPrepared) prepareSpectra(nullptr);
        residentSpectraPrepared = false;
    }

    // Windows, twiddles and buffers for `samples` per window; `total`: windows of the whole batch when this device
    // runs a share of it
    void spectralLayout(uint32_t samples, uint32_t total, float floorDbfs) {
        if (!std::isfinite(floorDbfs) || floorDbfs < -300.f || floorDbfs > 0.f) throw std::runtime_error("invalid MRSTFT soft floor");
        cacheSamples = samples;
        if (const char* v = std::getenv("PARANAM_VULKAN_MRSTFT_WG")) {
            int value = std::atoi(v);
            if (value == 64 || value == 128 || value == 256) mrWG = value;
        }
        if (const char* d = std::getenv("PARANAM_VULKAN_DETERMINISTIC"))
            if (std::atoi(d)) mrWG = 256;
        mrResolutionWG.fill(mrWG);
        for (int i=1;i<3;i++) {
            const char* key=i==1 ? "PARANAM_VULKAN_MRSTFT_WG_2048" : "PARANAM_VULKAN_MRSTFT_WG_512";
            if (const char* v=std::getenv(key)) {
                int value=std::atoi(v);
                if ((value==64 || value==128 || value==256) &&
                    uint32_t(value)<=limits.maxComputeWorkGroupInvocations &&
                    uint32_t(value)<=limits.maxComputeWorkGroupSize[0]) mrResolutionWG[i]=value;
            }
        }
        if (const char* d=std::getenv("PARANAM_VULKAN_DETERMINISTIC")) if(std::atoi(d)) mrResolutionWG.fill(256);
        if (const char* v=std::getenv("PARANAM_VULKAN_FUSED_OLA")) fusedOLA=std::atoi(v)!=0;
        if (const char* v=std::getenv("PARANAM_VULKAN_OLA_WG")) {
            int value=std::atoi(v);
            if ((value==64 || value==128 || value==256) && uint32_t(value)<=limits.maxComputeWorkGroupInvocations &&
                uint32_t(value)<=limits.maxComputeWorkGroupSize[0]) olaWG=value;
        }
        const char* compact = std::getenv("PARANAM_VULKAN_COMPACT_PARTIALS");
        compactPartials = total != uint32_t(B) && (!compact || std::atoi(compact) != 0);
        for (int i = 0; i < 3; i++) {
            Res& r = res[i];
            r.fft = kRes[i][0]; r.hop = kRes[i][1]; r.length = kRes[i][2];
            float floorPower = 0.f;
            if (floorDbfs > -300.f) {
                const double magnitude = r.length * .25 * std::pow(10., double(floorDbfs) / 20.);
                floorPower = static_cast<float>(magnitude * magnitude);
            }
            std::memcpy(&r.floorBits, &floorPower, sizeof(float));
            r.log = 0; while ((1 << r.log) < r.fft) r.log++;
            r.count = samples / r.hop + 1;  // (samples + 2*pad - fft)//hop + 1
            r.bins = r.fft / 2 + 1;
            // Hann window of `length` points zero-padded to the FFT size, as hann() in fast_cpu_loss.py
            r.win = uint32_t(constants.size());
            int left = (r.fft - r.length) / 2;
            for (int j = 0; j < r.fft; j++) {
                int k = j - left;
                constants.push_back(k >= 0 && k < r.length ? float(.5f - .5f * std::cos(2 * M_PI * k / r.length)) : 0.f);
            }
            r.tw = uint32_t(constants.size());
            for (int k = 0; k < r.fft / 2; k++) {
                double a = 2 * M_PI * k / r.fft;
                constants.push_back(float(std::cos(a))); constants.push_back(float(-std::sin(a)));
            }
        }
        constBase = allocOnce(constants.size());
        for (auto& r : res) {
            r.win += constBase; r.tw += constBase;
            r.spec = allocOnce(uint64_t(B) * r.count * r.bins * 3);
            r.part = allocOnce(uint64_t(B) * r.count * 2);
            r.compact = compactPartials ? allocOnce(uint64_t(B) * 2) : r.part;
            r.all = total != uint32_t(B) ? allocOnce(uint64_t(total) * partialSize(r)) : r.part;
            r.frames = allocOnce(uint64_t(B) * r.count * r.fft);
            r.norm = allocOnce(2);
        }
    }
    void spectralForward(Region pred, Region tgt) {
        const uint32_t N = pred.stride;  // samples per window
        uint32_t shift = 0;
        for (auto& r : res) {
            uint32_t pc[] = {pred.base, tgt.base, N, uint32_t(r.hop), r.count, r.win, r.tw, r.spec, r.part,
                             residualEnabled() ? cacheIndex : UINT32_MAX, cacheBase, uint32_t(cacheStride), shift};
            dispatch("mr_fwd", {r.fft, r.log, resolutionWG(r)}, pc, r.count, B, false);
            shift += r.count * r.bins * 2;
        }
        barrier(); stamp("spectra");
    }
    // Only squared-error and target-energy sums are needed by MRSTFT's
    // global spectral-convergence norm. Reduce each window locally, before
    // the host exchange; never normalize individual devices or windows.
    void downloadPartials(uint64_t offset) {
        if (compactPartials) {
            for (auto& r : res) {
                uint32_t pc[] = {r.part, r.count, r.compact, 1u};
                dispatch("mr_norm", {r.fft, r.log, resolutionWG(r)}, pc, B, 1, false);
            }
            barrier(); stamp("compact partials");
        }
        for (auto& r : res) {
            const uint64_t size = uint64_t(B) * partialSize(r);
            copy(r.compact, offset, size, false);
            offset += size;
        }
    }
    void uploadPartials(uint64_t offset, uint32_t total) {
        for (auto& r : res) {
            const uint64_t size = uint64_t(total) * partialSize(r);
            copy(offset, r.all, size, true);
            offset += size;
        }
        barrier(); stamp("partials");
    }
    void spectralBackward(Region grad, uint32_t N, uint32_t total) {
        for (auto& r : res) {
            uint32_t pc[] = {r.all, total * (compactPartials ? 1u : r.count), r.norm, 0u};
            dispatch("mr_norm", {r.fft, r.log, resolutionWG(r)}, pc, 1, 1, false);
        }
        barrier(); stamp("norms");
        for (auto& r : res) {
            uint32_t pc[] = {r.count, r.tw, r.win, r.spec, r.norm, r.frames, total, r.floorBits, residualEnabled() ? cacheIndex : UINT32_MAX};
            dispatch("mr_bwd", {r.fft, r.log, resolutionWG(r)}, pc, (r.count + 1) / 2, B, false);
        }
        barrier(); stamp("frame gradients");
        if (fusedOLA) {
            const auto& a = res[0]; const auto& b = res[1]; const auto& c = res[2];
            uint32_t pc[] = {N, uint32_t(a.hop), a.count, a.frames, grad.base, 1u, 1u,
                             uint32_t(b.hop), b.count, b.frames, uint32_t(b.fft),
                             uint32_t(c.hop), c.count, c.frames, uint32_t(c.fft)};
            dispatch("mr_ola", {a.fft, 1, olaWG}, pc, groups(N,uint32_t(olaWG)), B);
        } else {
            for (int i = 0; i < 3; i++) {
                auto& r = res[i];
                uint32_t pc[] = {N, uint32_t(r.hop), r.count, r.frames, grad.base, i == 0 ? 1u : 0u, i == 2 ? 1u : 0u,
                                 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                dispatch("mr_ola", {r.fft, 0, olaWG}, pc, groups(N,uint32_t(olaWG)), B);
            }
        }
        if (profileGroups) stamp("overlap add");
    }

    void spectralPasses(Region pred, Region tgt, Region grad) {
        spectralForward(pred, tgt);
        spectralBackward(grad, pred.stride, uint32_t(B));
    }

    // Tune MRSTFT independently of the acoustic network, on the actual
    // window/batch shape. Local partials are sufficient to exercise the
    // same kernels even when the real job exchanges norms across devices.
    void autoTuneMRSTFT(Region pred, Region tgt, Region grad,
                        uint64_t hostPred, uint64_t hostTgt, uint64_t hostGrad) {
        const char* mode = std::getenv("PARANAM_VULKAN_AUTOTUNE");
        const char* deterministic = std::getenv("PARANAM_VULKAN_DETERMINISTIC");
        if (!extendedAutotune(mode) || std::getenv("PARANAM_VULKAN_MRSTFT_WG") || std::getenv("PARANAM_VULKAN_MRSTFT_WG_2048") ||
            std::getenv("PARANAM_VULKAN_MRSTFT_WG_512") || std::getenv("PARANAM_VULKAN_FUSED_OLA") || std::getenv("PARANAM_VULKAN_OLA_WG") || (deterministic && std::atoi(deterministic)) ||
            (mode && std::atoi(mode)==0 && !readOnlyTune() && !recordTuneDefaults()) || (!physicalGPU && (!mode || std::atoi(mode)!=2)) ||
            (!mode && uint64_t(B)*pred.stride<8192)) return;
        static std::mutex mutex;
        const std::string key=deviceName+"|"+driver+"|"+std::to_string(vendorID)+":"+std::to_string(hardwareID)+":"+
            std::to_string(hardwareDriver)+":"+std::to_string(B)+":"+std::to_string(pred.stride)+":"+
            std::to_string(res[0].floorBits)+":"+std::to_string(residualEnabled())+":"+std::to_string(deviceIndex)+":"+spectralTuneShape;
        std::lock_guard<std::mutex> lock(mutex);
        using Choice=std::array<int,5>; // each FFT resolution, fused OLA, OLA workgroup
        auto validWG=[&](int wg) { return (wg==64 || wg==128 || wg==256) &&
            uint32_t(wg)<=limits.maxComputeWorkGroupInvocations && uint32_t(wg)<=limits.maxComputeWorkGroupSize[0]; };
        const Choice initial{mrWG,mrWG,mrWG,fusedOLA,olaWG};
        auto apply=[&](Choice c) {
            for(int i=0;i<3;i++) mrResolutionWG[i]=c[i];
            mrWG=c[0]; fusedOLA=c[3]; olaWG=c[4];
        };
        if (recordTuneDefaults()) { saveTune("mrstft-v2",key,initial); return; }
        Choice stored{};
        if (loadTune("mrstft-v2",key,stored) && validWG(stored[0]) && validWG(stored[1]) &&
            validWG(stored[2]) && (stored[3]==0 || stored[3]==1) && validWG(stored[4])) {
            apply(stored);
            std::fprintf(stderr,"Vulkan MRSTFT autotune cache hit: workgroups=%d/%d/%d ola=%d/%d\n",
                         stored[0],stored[1],stored[2],fusedOLA,olaWG); return;
        }
        if (readOnlyTune()) return;
        const uint64_t n=uint64_t(B)*pred.stride;
        uint32_t seed=0x9e3779b9u;
        auto sample=[&]() { seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return float(seed&65535u)/32768.f-1.f; };
        for (uint64_t i=0;i<n;++i) {
            float y=.1f*sample();
            mapped[hostTgt+i]=y; mapped[hostPred+i]=.7f*y+.01f*sample();
        }
        struct Restore {
            Base& self; bool compact, profile, layers, groups, dispatches;
            std::array<uint32_t,3> all;
            ~Restore() {
                self.compactPartials=compact; self.profile=profile; self.profileLayers=layers;
                self.profileGroups=groups;self.profileDispatches=dispatches;
                for(int i=0;i<3;i++) self.res[i].all=all[i];
            }
        } restore{*this,compactPartials,profile,profileLayers,profileGroups,profileDispatches,
                  {res[0].all,res[1].all,res[2].all}};
        compactPartials=false;
        profile=profileLayers=profileGroups=profileDispatches=false;
        for(auto& r:res) r.all=r.part;
        if(residualEnabled()) for(int i=0;i<B;i++) {
            const uint32_t invalid=UINT32_MAX;
            std::memcpy(mapped+sCacheIndex+i,&invalid,4);
        }
        std::vector<float> reference;
        Choice winner=initial;
        bool stable=true;
        auto sampleChoice=[&](Choice choice)->double {
            apply(choice);
            try {
                begin(0);
                copy(hostPred,pred.base,n,true); copy(hostTgt,tgt.base,n,true);
                copyTargetIndices(); barrier();
                spectralPasses(pred,tgt,grad);
                copy(grad.base,hostGrad,n,false);
                end(); run(0,"MRSTFT autotune warmup");
                if(reference.empty()) warmTune(physicalGPU,deviceIndex,[&](){run(0,"MRSTFT thermal warmup");});
                else run(0,"MRSTFT autotune warmup");
                const float* values=mapped+hostGrad;
                if(!std::all_of(values,values+n,[](float x){ return std::isfinite(x); })) return -1.;
                if(reference.empty() && choice==initial) reference.assign(values,values+n);
                else {
                    if(reference.empty()) return -1.;
                    if(!kernelProbeClose(reference,values,kernelProbeTolerance())) return -1.;
                }
                return tuneBlock([&](){run(0,"MRSTFT autotune");return lastMs[0];});
            } catch(const std::runtime_error&) { vkResetCommandBuffer(cmds[0],0); return -1.; }
        };
        const bool baselineMeasured = sampleChoice(winner)>0;
        if (baselineMeasured) {
            auto trial=[&](Choice candidate) {
                if(candidate==winner) return;
                auto r=compareTune("MRSTFT",winner,candidate,sampleChoice);
                stable &= r.stable;
                if(r.faster) winner=candidate;
            };
            for(int i=0;i<5;i++) {
                Choice base=winner;
                if(i==3) { base[i]=1-base[i]; trial(base); }
                else for(int wg:{64,128,256}) if(validWG(wg)) {
                    Choice alt=base;alt[i]=wg;trial(alt);
                }
            }
            if(winner!=initial) { auto r=compareTune("MRSTFT confirm",initial,winner,sampleChoice);stable &= r.stable;if(!r.faster) winner=initial; }
        } else stable=false;
        apply(winner);
        if (stable || baselineMeasured) saveTune("mrstft-v2",key,winner);
        std::fprintf(stderr,"Vulkan MRSTFT autotune (%s, batch=%d, NY=%u): workgroups=%d/%d/%d ola=%d/%d\n",
                     deviceName.c_str(),B,pred.stride,mrResolutionWG[0],mrResolutionWG[1],mrResolutionWG[2],fusedOLA,olaWG);
    }

    // Recording helpers
    VkCommandBuffer cur{}; int curIdx = 0;
    void stamp(const std::string& name) {
        if (!profile) return;
        auto& names = qnames[curIdx];
        if (names.size() + 2 > kQueries) return;
        vkCmdWriteTimestamp(cur, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queryPool(curIdx), queryOffset(curIdx) + uint32_t(names.size()));
        names.push_back(name);
    }
    void barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
            VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
            VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cur, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    template <size_t S>
    void dispatch(const char* name, const std::vector<int>& spec, const uint32_t (&pc)[S], uint32_t gx, uint32_t gy, bool bar = true) {
        static_assert(S * 4 <= 128, "push constants");
        vkCmdBindPipeline(cur, VK_PIPELINE_BIND_POINT_COMPUTE, pipe(name, spec));
        vkCmdPushConstants(cur, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, S * 4, pc);
        vkCmdDispatch(cur, gx, gy, 1);
        if (bar || profileLayers) barrier();
        if (profileGroups) return;  // coarse timestamps only, no extra barriers
        if (profileDispatches) {
            std::string label = name;
            if (layerTag >= 0) label += ".L" + std::to_string(layerTag);
            label += "[";
            for (size_t i = 0; i < spec.size(); i++) {
                if (i) label += ",";
                label += std::to_string(spec[i]);
            }
            label += "]@" + std::to_string(gx) + "x" + std::to_string(gy);
            stamp(label);
        } else if (profileLayers && layerTag >= 0) {
            char tagged[64];
            std::snprintf(tagged, sizeof tagged, "%s.%02d", name, layerTag);
            stamp(tagged);
        } else {
            stamp(name);
        }
    }
    void copy(uint64_t src, uint64_t dst, uint64_t floats, bool toArena) {
        VkBufferCopy r{src * 4, dst * 4, floats * 4};
        vkCmdCopyBuffer(cur, toArena ? staging : arena, toArena ? arena : staging, 1, &r);
    }
    void begin(int idx) {
        cur = cmds[idx]; curIdx = idx; qnames[idx].clear(); timingPending[idx]=0; timingAlias[idx]=-1;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        CHECK(vkBeginCommandBuffer(cur, &bi));
        vkCmdBindDescriptorSets(cur, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdResetQueryPool(cur, queryPool(idx), queryOffset(idx), kQueries);
        vkCmdWriteTimestamp(cur, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool(idx), queryOffset(idx));
        qnames[idx].push_back("start");
    }
    void end() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cur, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdWriteTimestamp(cur, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool(curIdx), queryOffset(curIdx) + uint32_t(qnames[curIdx].size()));
        qnames[curIdx].push_back("end");
        CHECK(vkEndCommandBuffer(cur));
    }
    int pendingFenceCommand = -1;
    void waitPending() {
        if(pendingFenceCommand<0) return;
        CHECK(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX));
        timingPending[pendingFenceCommand]=1;
        pendingFenceCommand=-1;
        cacheUploadPending=false;
    }
    void run(int idx, const char* label, VkSemaphore uploadReady = VK_NULL_HANDLE, bool deferTiming=false, bool deferFence=false) {
        waitPending();
        VkCommandBuffer submission[2] = {cmds[idx], VK_NULL_HANDLE};
        uint32_t count = 1;
        if (cacheUploadPending && idx != cacheCommand) {
            submission[1] = submission[0]; submission[0] = cmds[cacheCommand]; count = 2;
        }
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = count; si.pCommandBuffers = submission;
        VkPipelineStageFlags uploadStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        if (uploadReady) { si.waitSemaphoreCount = 1; si.pWaitSemaphores = &uploadReady; si.pWaitDstStageMask = &uploadStage; }
        CHECK(vkResetFences(dev, 1, &fence));
        {
            std::lock_guard<std::mutex> lock(context->queueMutex);
            CHECK(vkQueueSubmit(queue, 1, &si, fence));
        }
        if (deferFence && !profile) { pendingFenceCommand=idx; return; }
        CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        cacheUploadPending = false;
        if(deferTiming && !profile) { timingPending[idx]=1; timingAlias[idx]=-1; return; }
        timingPending[idx]=0;
        auto& names = qnames[idx];
        std::vector<uint64_t> ts(names.size());
        CHECK(vkGetQueryPoolResults(dev, queryPool(idx), queryOffset(idx), uint32_t(ts.size()), ts.size() * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        lastMs[idx] = elapsedMs(ts.front(), ts.back());
        if (profile) {
            std::map<std::string, double> tot;
            std::map<std::string, unsigned> calls;
            for (size_t i = 1; i < ts.size(); i++) {
                tot[names[i]] += elapsedMs(ts[i - 1], ts[i]);
                ++calls[names[i]];
            }
            std::fprintf(stderr, "%s %s %.3f ms:", tag.c_str(), label, lastMs[idx]);
            for (auto& t : tot) {
                std::fprintf(stderr, " %s %.3f", t.first.c_str(), t.second);
                if (profileDispatches) std::fprintf(stderr, "ms/%u", calls[t.first]);
            }
            std::fprintf(stderr, "\n");
            if (profileLayers || profileDispatches) {
                for (auto& t : tot) {
                    std::string name = t.first;
                    size_t dot = name.rfind('.');
                    if (dot != std::string::npos && dot + 3 == name.size() &&
                        std::isdigit((unsigned char)name[dot + 1]) && std::isdigit((unsigned char)name[dot + 2]))
                        name = name.substr(0, dot);
                    size_t bracket = name.find('[');
                    if (bracket != std::string::npos) name = name.substr(0, bracket);
                    profileTot[name] += t.second;
                }
                if (++profileSubmissions % 128 == 0) {
                    std::printf("Vulkan profile %s %s: mean ms/submission over %d:", tag.c_str(), label, profileSubmissions);
                    for (auto& t : profileTot)
                        std::printf(" %s %.3f", t.first.c_str(), t.second / profileSubmissions);
                    std::printf("\n");
                    std::fflush(stdout);
                }
            }
        }
    }
    // The compute fence has already completed. Do not fetch query results
    // on every batch unless profiling/balancing actually requests them.
    double timing(int idx) noexcept {
        try { waitPending(); } catch (...) { return 0.; }
        if(idx<0 || size_t(idx)>=lastMs.size()) return 0.;
        const int source = timingAlias[idx] >= 0 ? timingAlias[idx] : idx;
        if(timingPending[idx] || timingPending[source]) {
            const auto& names=qnames[source];
            uint64_t ts[2]{};
            if(names.size()==2 && vkGetQueryPoolResults(dev,queryPool(source),queryOffset(source),2,sizeof(ts),ts,8,
                    VK_QUERY_RESULT_64_BIT)==VK_SUCCESS) {
                lastMs[idx]=elapsedMs(ts[0], ts[1]);
                timingPending[idx]=0;
                timingPending[source]=0;
                timingAlias[idx]=-1;
            } else return 0.;
        }
        return lastMs[idx];
    }

};

const int kK[23] = {6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6};
const int kD[23] = {1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239};

// The HyperA2 conditioner of one A2 width (shaders/hyper.comp): MLP forward, weights from base and deltas, the
// gradient of the trained tensors from the weight gradient, and their Adam update. Parameters are one block in
// serialized order (weight and bias of each layer). The passes are recorded into the owner's command buffers.
struct HyperSpec {
    int weights, layers; const int* sizes; float slope; const uint32_t *fwd, *bwd; const float* anchor;
};
struct HyperPart {
    static constexpr uint32_t kSums = 2048;
    bool compactNorm = true;
    std::vector<int> denseMode;
    std::string denseKey(const Base& o, int l) const {
        return o.deviceName+"|"+o.driver+"|"+std::to_string(o.hardwareID)+"|"+
            std::to_string(o.hardwareDriver)+"|"+std::to_string(o.deviceIndex)+"|"+
            std::to_string(size[l])+":"+std::to_string(size[l+1]);
    }
    uint32_t normFloats() const { return compactNorm ? kSums / 64 : kSums; }
    // Adam settings, uploaded with each step: apply (0: none), clip factor, lr/(1-0.9^t) of the base and of the MLP,
    // 1-0.999^t, weight multiplier of each (AdamW decay), L2 decay.
    static constexpr uint32_t kSettings = 8;
    std::vector<uint32_t> size;       // inputs, hidden..., outputs
    std::vector<uint32_t> at;         // offset of each layer's weight in the parameter block
    uint32_t count = 0, nParams = 0;
    float slope = 0;
    Region P, anchor, base, anchored, gDelta, gP, fwdT, bwdT, mB, vB, mP, vP, hp, sums;
    std::vector<Region> h, gh;        // h[0]: the controls, h[L]: the deltas
    std::vector<float> constants;     // anchor and tables, as floats

    void allocate(Base& o, const HyperSpec& spec) {
        if (spec.weights < 1 || spec.layers < 1 || spec.layers > 8) throw std::runtime_error("invalid conditioner");
        count = spec.weights; slope = spec.slope;
        if (const char* v = std::getenv("PARANAM_VULKAN_COMPACT_NORM")) compactNorm = std::atoi(v) != 0;
        for (int i = 0; i <= spec.layers; i++) {
            if (spec.sizes[i] < 1 || spec.sizes[i] > 65536) throw std::runtime_error("invalid conditioner layer size");
            size.push_back(spec.sizes[i]);
        }
        denseMode.resize(spec.layers,0);
        const char* denseOverride=std::getenv("PARANAM_VULKAN_DENSE_SHARED");
        const char* deterministic=std::getenv("PARANAM_VULKAN_DETERMINISTIC");
        if (!(deterministic && std::atoi(deterministic))) for (int l=0;l<spec.layers;++l) {
            std::array<int,1> saved{};
            if(denseOverride) denseMode[l]=std::atoi(denseOverride)!=0;
            else if(readOnlyTune() && loadTune("dense-v1",denseKey(o,l),saved) && saved[0]==1) denseMode[l]=1;
        }
        for (int l = 0; l < spec.layers; l++) { at.push_back(nParams); nParams += size[l] * size[l + 1] + size[l + 1]; }
        const uint32_t out = size.back();
        h.resize(spec.layers + 1); gh.resize(spec.layers);
        auto once = [&](Region& r, uint64_t n) { r.base = o.allocOnce(n); r.stride = 0; };
        for (int l = 0; l <= spec.layers; l++) once(h[l], size[l]);
        for (int l = 1; l < spec.layers; l++) once(gh[l], size[l]);
        for (Region* r : {&P, &gP, &mP, &vP}) once(*r, nParams);
        for (Region* r : {&base, &mB, &vB}) once(*r, count);
        for (Region* r : {&anchor, &anchored, &gDelta}) once(*r, out);
        once(fwdT, uint64_t(count) * 4); once(bwdT, uint64_t(out) * 5); once(hp, kSettings); once(sums, normFloats());
        constants.resize(out + size_t(count) * 4 + size_t(out) * 5);
        std::memcpy(constants.data(), spec.anchor, size_t(out) * 4);
        std::memcpy(constants.data() + out, spec.fwd, size_t(count) * 16);
        std::memcpy(constants.data() + out + size_t(count) * 4, spec.bwd, size_t(out) * 20);
    }
    void copyConstants(Base& o, uint64_t from) {  // anchor and tables from the staging buffer
        const uint32_t out = size.back();
        o.copy(from, anchor.base, out, true);
        o.copy(from + out, fwdT.base, uint64_t(count) * 4, true);
        o.copy(from + out + uint64_t(count) * 4, bwdT.base, uint64_t(out) * 5, true);
    }

    static uint32_t bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
    void pass(Base& o, int mode, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t n, uint32_t k,
              uint32_t items, bool bar = true) {
        uint32_t pc[] = {a, b, c, d, e, n, k, bits(slope)};
        o.dispatch("hyper", {mode}, pc, groups(items), 1, bar);
    }
    void forward(Base& o, uint32_t W) {
        const int L = int(size.size()) - 1;
        for (int l = 0; l < L; l++)
            pass(o, denseMode[l] ? 11 : 0, P.base + at[l], P.base + at[l] + size[l] * size[l + 1], h[l].base, h[l + 1].base, l + 1 < L ? 1 : 0,
                 size[l + 1], size[l], size[l + 1]);
        pass(o, 1, h[L].base, anchor.base, 0, anchored.base, 0, size[L], 0, size[L]);
        pass(o, 2, h[L].base, base.base, anchored.base, W, fwdT.base, count, 0, count);
    }
    void backward(Base& o, uint32_t G, bool film = false) {
        const int L = int(size.size()) - 1;
        if (film) {
            uint32_t pc[] = {G, base.base, 0, gDelta.base, fwdT.base, count, 0, bits(slope)};
            o.dispatch("hyper", {9}, pc, 1, size[L]);
        } else pass(o, 3, G, 0, anchored.base, gDelta.base, bwdT.base, size[L], 0, size[L]);
        for (int l = L - 1; l >= 0; l--) {
            Region g = l + 1 == L ? gDelta : gh[l + 1];
            pass(o, 4, g.base, 0, h[l].base, gP.base + at[l], 0, size[l + 1], size[l], size[l] * size[l + 1] + size[l + 1]);
            if (l > 0) {
                uint32_t pc[] = {g.base, P.base + at[l], h[l].base, gh[l].base, 0, size[l + 1], size[l], bits(slope)};
                o.dispatch("hyper", {5}, pc, 1, size[l]);
            }
        }
    }
    void adam(Base& o, uint32_t G) {
        pass(o, 6, base.base, G, mB.base, vB.base, hp.base, count, 0, count, false);
        pass(o, 6, P.base, gP.base, mP.base, vP.base, hp.base, nParams, 1, nParams);
    }
    void squares(Base& o, uint32_t G) { pass(o, 7, G, gP.base, compactNorm ? 1u : 0u, sums.base, kSums, count, nParams, kSums); }
    // The trained state in the staging buffer: base, parameters, their first and second moments
    uint64_t stateFloats() const { return 3ull * (count + nParams); }
    void copyState(Base& o, uint64_t staged, bool toArena) {
        const Region* r[] = {&base, &P, &mB, &vB, &mP, &vP};
        const uint32_t n[] = {count, nParams, count, count, nParams, nParams};
        for (int i = 0; i < 6; i++) {
            o.copy(toArena ? staged : r[i]->base, toArena ? r[i]->base : staged, n[i], toArena);
            staged += n[i];
        }
    }
};

struct Engine : Base {
    static constexpr uint32_t kCoeffs = 8;  // per window: see vk_a2_step
    bool hasStep = false;
    int lossSegments = 1, stateCopyCommand = -1;
    uint32_t wholeLossRows = 0;
    uint32_t lossFrames() const { return N / lossSegments; }
    uint32_t lossBatch() const { return B * lossSegments; }
    uint32_t lossTotal() const { return wholeLossRows ? wholeLossRows : total * lossSegments; }
    // Acoustic passes see concatenated windows; loss/FFT passes see their
    // original independent rows. No receptive-field samples enter the loss.
    struct LossBatchScope {
        Engine& e;
        int original;
        explicit LossBatchScope(Engine& engine) : e(engine), original(engine.B) { e.B *= e.lossSegments; }
        ~LossBatchScope() { e.B = original; }
    };
    Region lossRegion(Region r) const { r.stride = lossFrames(); return r; }
    void prepareLossSpectra(const float* target) { LossBatchScope scope(*this); prepareSpectra(target); }
    void prepareResidentLossSpectra() { LossBatchScope scope(*this); prepareResidentSpectra(); }
    void copyHyperStateFrom(Engine& source) {
        waitPending(); source.waitPending();
        if (!hyper || !source.hyper || dev != source.dev || C != source.C ||
            hyper->count != source.hyper->count || hyper->size != source.hyper->size)
            throw std::runtime_error("incompatible resident conditioner state");
        auto& a = *source.hyper; auto& b = *hyper;
        Region src[] = {a.base,a.P,a.mB,a.vB,a.mP,a.vP,source.G,a.gP};
        Region dst[] = {b.base,b.P,b.mB,b.vB,b.mP,b.vP,G,b.gP};
        uint32_t n[] = {b.count,b.nParams,b.count,b.count,b.nParams,b.nParams,b.count,b.nParams};
        begin(stateCopyCommand);
        barrier();
        VkBufferCopy regions[8]{};
        for (int i=0;i<8;i++) regions[i] = {uint64_t(src[i].base)*4,uint64_t(dst[i].base)*4,uint64_t(n[i])*4};
        vkCmdCopyBuffer(cur,source.arena,arena,8,regions);
        barrier();
        end();
        run(stateCopyCommand,"resident state switch");
    }
    std::unique_ptr<HyperPart> hyper;  // conditioner on the device (vk_a2_hyper_*)
    uint64_t sCtl = 0, sHp = 0, sSums = 0, sState = 0, sHyper = 0;
    // Training data on the device (vk_a2_set_data): 16-bit samples; each step uploads where its windows start.
    static constexpr uint64_t kChunk = 1 << 22;  // floats per upload
    uint64_t dataSamples = 0, sOffs = 0, sData = 0;
    Region data, offs;
    Region tgt, mrg, co, irTail, irResidual, irGrad;
    uint32_t irTaps = 0;
    uint32_t irFFTSize = 0, irFFTLog = 0, irRawFFT = 0, irResFFT = 0, irTmpFFT = 0, irTw = 0;
    uint64_t sIR = 0, sIRGrad = 0;
    uint32_t mseFrames() const { return N - (irTaps ? irTaps - 1 : 0); }
    uint64_t sTgt = 0, sCo = 0, sPart = 0, sAll = 0;
    uint32_t total = 0;
    bool splitStep() const { return hasStep && lossTotal() != lossBatch(); }
    uint64_t partialFloats() const {
        uint64_t n = 0;
        for (auto& r : res) n += partialSize(r);
        return n;
    }
    int C, S = 16, wgShared = 0, wgSplit = 1, wgTile = 0, h16 = 0, packed = 0; uint32_t N, L0, Hn, count, NCH; float scale;
    uint32_t L[24], n[23], wOff[23], headOff;
    int adaptiveChunks = 0, weightLayout = 0, hierarchicalReduce = 0, forwardWG = 64, weightVec4 = 0;
    int dxWG = 64, dpreWG = 64, wgradTree = 0, tileRows = 4, tapGroup = 1, scopedForward = 0, coopDirect = 0, coopDXCache = 0;
    int dxSlide = 4, scopedBackward = 1;  // backward memory-traffic defaults; env opt-outs below
    int fusedGather = 0, lazyTiming = 0, uniformWeights = 0, activationVec = 0, gradientVec = 0;
    bool validWG(int v) const {
        return (v == 32 || v == 64 || v == 128 || v == 256) &&
            uint32_t(v) <= limits.maxComputeWorkGroupSize[0] && uint32_t(v) <= limits.maxComputeWorkGroupInvocations;
    }
    bool validTile(int v) const {
        return (v == 2 || v == 4 || v == 8) && C >= 8 && C % v == 0 &&
            uint64_t(64) * uint64_t(v*C+3*v+1) * 4 <= limits.maxComputeSharedMemorySize;
    }
    uint32_t tiledParts(int k) const { return (k+tapGroup-1)/tapGroup+1; }
    bool deterministicKernels = false;
    int precisionCheck = 0; // 0 unavailable/not requested, 1 passed, 2 conventional fallback
    double precisionOutputError = std::numeric_limits<double>::quiet_NaN();
    double precisionGradientError = std::numeric_limits<double>::quiet_NaN();
    int layerSamples[23]{};
    uint32_t layerChunks[23]{};

    void configureChunks() {
        for (int i = 0; i < 23; ++i) {
            int samples = S;
            uint32_t chunks = NCH;
            // Keep the arena stride fixed at the baseline so changing a layer
            // never needs reallocation. Cooperative mode keeps its own scaling
            // and summation scheme; do not change its chunks.
            if (adaptiveChunks && S == 16 && !(h16 && cooperative && C >= 8)) {
                samples = adaptiveChunks == 1 ? 64 : adaptiveChunks;
                if (adaptiveChunks == 1) {
                    const uint64_t rows = wgTile ? tileRows : C;
                    const uint64_t parts = wgTile ? uint64_t(tiledParts(kK[i]))*(C/tileRows) : wgSplit ? kK[i]+1 : 1;
                    while (samples > 16) {
                        uint64_t work = (uint64_t(n[i])+64*samples-1)/(64*samples);
                        if (work * uint64_t(B) * parts * rows * C >= 4096) break;
                        samples /= 2;
                    }
                }
                chunks = (n[i] + 64*samples - 1)/(64*samples);
            }
            layerSamples[i] = samples;
            layerChunks[i] = chunks;
        }
    }
    bool fastTanh = false, deferWgrad = true, packedAcc32 = false, arithmeticAuto = false;
    Region derivative[23]{};
    Region in, x[23], act[23], head, out, e, dHead, dPre, dPreNext, dX[2], W, part, G, dsc;  // dsc: each window's gradient scale (packed)
    uint64_t sW, sIn, sOut, sE, sG, sSc;
    int prefetchBase = -1, waveformCommand = -1, waveformDataCommand = -1, mseCommand = -1, acousticWaveformCommand = -1;
    // Shared-weight step variants (W.stride=0): one weight vector for every
    // window, uploaded once instead of replicated per window. Recorded only
    // for non-conditioner step engines; -1 when unavailable.
    int sharedStepCommand = -1, sharedResidentCommand = -1, sharedSplitFinishCommand = -1, sharedPrefetchBase = -1;
    int dxTarget = -4;  // packed: each window's largest |error| is scaled to about 2^dxTarget (flat from -12 to 6 on DC30)

    std::vector<int> spec(int K) const { return {C, K, S}; }
    // The 16-bit build of a kernel that touches activations or layer gradients, when asked for.
    const char* kernel(const char* plain, const char* half) const { return h16 ? half : plain; }

    // A forward layer only writes its activation, the next input, head
    // accumulator and (Fasttanh only) derivative. Restrict its availability
    // and visibility dependencies to these disjoint FP32-sized arena regions.
    // The global upload and final head barriers remain unchanged.
    void forwardRegionBarrier(int i) {
        VkBufferMemoryBarrier bs[4]{};
        uint32_t count = 0;
        auto add = [&](Region r) {
            auto& b = bs[count++];
            b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.buffer = arena;
            b.offset = uint64_t(r.base)*4;
            b.size = uint64_t(r.stride)*B*4;
        };
        add(act[i]); add(head);
        if (i < 22) add(x[i+1]);
        if (fastTanh) add(derivative[i]);
        vkCmdPipelineBarrier(cur,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,0,nullptr,count,bs,0,nullptr);
    }
    // Backward analogue: a layer dispatch only writes one gradient region
    // (dPre from layer_dpre, dX from layer_dx, dHead from head_bwd), so the
    // availability/visibility dependency can be scoped to that region
    // instead of flushing every arena region with a global memory barrier.
    void regionBarrier(Region r) {
        VkBufferMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.buffer = arena;
        b.offset = uint64_t(r.base)*4;
        b.size = uint64_t(r.stride)*B*4;
        vkCmdPipelineBarrier(cur,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,0,nullptr,1,&b,0,nullptr);
    }
    // Copy only the current layer into a small uniform range, including the
    // batch-specific weights when they fit. Static/resident weights copy once.
    // The existing SSBO path handles oversized layers without changing arithmetic.
    bool prepareUniformWeights(int layer) {
        if (!uniformWeights || uniformVecs <= 1) return false;
        uint32_t words = C*C*kK[layer] + 3*C + C*C;
        uint32_t windows = W.stride ? uint32_t(B) : 1u;
        if (uint64_t(words)*windows > uint64_t(uniformVecs)*4) return false;
        std::vector<VkBufferCopy> regions;
        for (uint32_t b=0;b<windows;++b)
            regions.push_back({uint64_t(W.base+wOff[layer]+b*W.stride)*4,
                               uint64_t(uniformBase+b*words)*4, uint64_t(words)*4});
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        // Do not overwrite a uniform range still being read by a previous
        // compute dispatch; also order consecutive arena transfers on Metal.
        before.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT |
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        before.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cur,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&before,0,nullptr,0,nullptr);
        vkCmdCopyBuffer(cur,arena,arena,uint32_t(regions.size()),regions.data());
        VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        after.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        after.dstAccessMask=VK_ACCESS_UNIFORM_READ_BIT;
        vkCmdPipelineBarrier(cur,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,1,&after,0,nullptr,0,nullptr);
        return true;
    }
    void forwardPasses(bool resident = false) {
        { uint32_t pc[] = {in.base, in.stride, x[0].base, x[0].stride, W.base, W.stride, L0,offs.base,data.base};
          dispatch(kernel("rechannel", "rechannel_h16"), {C,6,S,resident ? 1 : 0,
                   resident && audioStorage->fp32 ? 1 : 0}, pc, groups(L0), B); }
        for (int i = 0; i < 23; i++) {
            bool last = i == 22;
            uint32_t pc[] = {x[i].base, x[i].stride, L[i], act[i].base, act[i].stride, n[i],
                             last ? 0u : x[i + 1].base, last ? 0u : x[i + 1].stride, in.base, in.stride, L0,
                             W.base + wOff[i], W.stride, uint32_t(kD[i]), last ? 1u : 0u, head.base, head.stride, Hn, i == 0 ? 1u : 0u,
                             derivative[i].base, derivative[i].stride};
            layerTag = i;
            const bool cm = h16 && cooperative && C >= 8;
            std::vector<int> specialization{C, kK[i], S, fastTanh ? 1 : 0};
            if (!cm) {
                specialization.push_back(packed ? (packedAcc32 ? 1 : 0) : weightLayout);
                specialization.push_back(forwardWG);
                if (!packed) {
                    specialization.push_back(weightVec4);
                    specialization.push_back(prepareUniformWeights(i));
                    specialization.push_back(int(uniformVecs));
                    specialization.push_back(activationVec);
                }
            }
            if (cm) { specialization.push_back(0); specialization.push_back(coopDirect); }
            dispatch(cm ? "layer_fwd_coop" : packed ? "layer_fwd_p16" : kernel("layer_fwd", "layer_fwd_h16"),
                     specialization, pc, cm ? groups(n[i], 16) : groups(n[i], uint32_t(forwardWG)), B, !scopedForward);
            if (scopedForward) forwardRegionBarrier(i);
        }
        layerTag = -1;
        uint32_t sc; std::memcpy(&sc, &scale, 4);
        { uint32_t pc[] = {head.base, head.stride, Hn, out.base, out.stride, N, W.base + headOff, W.stride, sc};
          dispatch("head_fwd", spec(6), pc, groups(N), B); }
        if (profileGroups) stamp("forward");
    }

    void recordForward(bool resident = false) {
        begin(0);
        copy(sW, W.base, uint64_t(B) * count, true);
        if (resident) copy(sOffs,offs.base,uint64_t(B)*2,true);
        else copy(sIn, in.base, uint64_t(B) * L0, true);
        barrier(); stamp("upload");
        if(resident && !fusedGather) {
            uint32_t pc[] = {offs.base,0,data.base,in.base,L0,L0};
            dispatch("gather",{audioStorage->fp32 ? 1 : 0},pc,groups(L0,256),B);
        }
        forwardPasses(resident && fusedGather);
        copy(out.base, sOut, uint64_t(B) * N, false);
        end();
    }

    void backwardPasses(bool summed) {
        { uint32_t pc[] = {e.base, e.stride, N, dHead.base, dHead.stride, Hn, W.base + headOff, W.stride};
          dispatch("head_bwd", spec(6), pc, groups(Hn), B, deferWgrad && !scopedBackward);
          if (deferWgrad && scopedBackward) regionBarrier(dHead); }
        { uint32_t pc[] = {e.base, e.stride, N, head.base, head.stride, Hn, part.base, headOff, count, NCH};
          dispatch("head_wgrad", spec(6), pc, NCH, B, !deferWgrad); }
        int cur_dx = 0;  // dX[cur_dx] receives this layer's input gradient; the other holds dOut
        for (int i = 22; i >= 0; i--) {
            bool last = i == 22;
            layerTag = i;
            Region dOut = dX[1 - cur_dx], dIn = dX[cur_dx];
            // In deferred mode the previous weight gradient reads the other dPre region.
            Region pre = deferWgrad && cur_dx ? dPreNext : dPre;
            { uint32_t pc[] = {dOut.base, dOut.stride, act[i].base, act[i].stride, n[i], dHead.base, dHead.stride, Hn,
                               W.base + wOff[i], W.stride, last ? 1u : 0u, pre.base, pre.stride,
                               derivative[i].base, derivative[i].stride};
              dispatch(kernel("layer_dpre", "layer_dpre_h16"), {C, kK[i], S, fastTanh ? 1 : 0, 0, dpreWG}, pc, groups(n[i],uint32_t(dpreWG)), B, !scopedBackward);
              if (scopedBackward) regionBarrier(pre); }
            { uint32_t pc[] = {pre.base, pre.stride, n[i], dOut.base, dOut.stride, dIn.base, dIn.stride, L[i],
                               uint32_t(kD[i]), W.base + wOff[i], W.stride, last ? 1u : 0u, dsc.base};
              auto specialization = spec(kK[i]);
              if (h16 && cooperative && C >= 8) {
                  specialization.push_back(coopDXCache);
                  dispatch("layer_dx_coop", specialization, pc, groups(L[i], 16), B, deferWgrad);
              } else {
              specialization.push_back(packed ? (packedAcc32 ? 1 : 0) : weightLayout);
              specialization.push_back(packed ? 0 : weightVec4);
               specialization.push_back(dxWG);
              int slide = 1;
              if (!packed) {
                  specialization.push_back(prepareUniformWeights(i));
                  specialization.push_back(int(uniformVecs));
                  specialization.push_back(gradientVec);
                  // Sliding dPre register cache (layer_dx SLIDE): only where
                  // the tap cache fits registers (K<=6, C<=8).
                  slide = (dxSlide > 1 && kK[i] <= 6 && C <= 8) ? dxSlide : 1;
                  specialization.push_back(slide);
              }
              // Slide threads tile outputs in blocks of D*slide with D
              // threads per block, so the thread count is blocks*D.
              uint32_t dxThreads = slide > 1
                  ? ((L[i] + uint32_t(kD[i]) * slide - 1) / (uint32_t(kD[i]) * slide)) * uint32_t(kD[i])
                  : L[i];
              dispatch(packed ? "layer_dx_p16" : kernel("layer_dx", "layer_dx_h16"), specialization, pc,
                       groups(dxThreads, uint32_t(dxWG)), B, deferWgrad && !scopedBackward);
              if (deferWgrad && scopedBackward) regionBarrier(dIn); } }
            { uint32_t pc[] = {pre.base, pre.stride, n[i], x[i].base, x[i].stride, L[i], dOut.base, dOut.stride,
                               act[i].base, act[i].stride, in.base, in.stride, L0, uint32_t(kD[i]), last ? 1u : 0u,
                               part.base, wOff[i], count, layerChunks[i], NCH};
              if (h16 && cooperative && C >= 8) {
                  dispatch("layer_wgrad_coop", spec(kK[i]), pc, NCH * kK[i], B, false);
                  dispatch("layer_wgrad_h16", {C, kK[i], S, wgShared, 1, wgTile, 1, wgradTree, tileRows, 1}, pc,
                           wgTile ? NCH * (C / tileRows) : NCH, B, !deferWgrad);
              } else dispatch(kernel("layer_wgrad", "layer_wgrad_h16"), {C, kK[i], layerSamples[i], wgShared, wgSplit, wgTile, 0, wgradTree, tileRows, tapGroup}, pc,
                       wgTile ? layerChunks[i] * tiledParts(kK[i]) * (C / tileRows) : wgSplit ? layerChunks[i] * (kK[i] + 1) : layerChunks[i], B, !deferWgrad); }
            cur_dx = 1 - cur_dx;
        }
        layerTag = -1;
        Region dX0 = dX[1 - cur_dx];
        { uint32_t pc[] = {dX0.base, dX0.stride, L0, in.base, in.stride, part.base, count, NCH};
          dispatch(kernel("rech_wgrad", "rech_wgrad_h16"), spec(6), pc, NCH, B); }
        { uint32_t pc[28] = {part.base, count, NCH, G.base, summed ? uint32_t(B) : 1u};
          std::copy(layerChunks, layerChunks+23, pc+5);
          dispatch(hierarchicalReduce ? "reduce_hier" : "reduce", spec(6), pc,
                   groups(count, hierarchicalReduce ? 8u : kWG), summed ? 1u : uint32_t(B)); }
        if (profileGroups) stamp("backward");
    }

    void recordBackward(bool summed = false) {
        begin(summed ? 2 : 1);
        copy(sE, e.base, uint64_t(B) * N, true);
        if (packed) copy(sSc, dsc.base, uint64_t(B), true);
        barrier(); stamp("upload");
        backwardPasses(summed);
        copy(G.base, sG, uint64_t(summed ? 1 : B) * count, false);
        end();
    }

    // Tune variants against a numerical reference before selecting by GPU time. Keep the
    // selected variant for every later engine of this device/shape/precision
    // in the worker (including fused engines and resident replicas).
    void checkCooperative() {
        if (!cooperative || !h16 || C < 8) return;
        try {
            for (int k : {6, 15}) {
                pipe("layer_fwd_coop", {C, k, S, fastTanh ? 1 : 0});
                pipe("layer_dx_coop", spec(k));
                pipe("layer_wgrad_coop", spec(k));
                pipe("layer_wgrad_h16", {C, k, S, wgShared, 1, wgTile, 1});
            }
            std::fprintf(stderr, "Vulkan cooperative matrix forward/backward active (%s, C=%d)\n", deviceName.c_str(), C);
        } catch (const std::runtime_error&) {
            cooperative = false;
            std::fprintf(stderr, "Vulkan cooperative matrix pipeline unavailable; using conventional kernels\n");
        }
    }

    // Validate the selected arithmetic on the actual device and driver.
    // The conventional storage16 variant is the reference (same activation
    // and BF16 gradient storage). Never apply an optimizer step in this test.
    void checkExperimentalPrecision() {
        const char* mode = std::getenv("PARANAM_VULKAN_PRECISION_CHECK");
        if (!(packed || (h16 && cooperative && C>=8)) ||
            (mode && std::atoi(mode)==0) || (!physicalGPU && (!mode || std::atoi(mode)!=2))) return;
        const int requestedPacked = packed;
        const bool requestedCoop = cooperative;
        static std::mutex mutex;
        struct PrecisionResult { bool pass; double output, gradient; };
        static std::map<std::string,PrecisionResult> results;
        const auto key = deviceName+"|"+driver+"|"+std::to_string(hardwareDriver)+":"+
            std::to_string(hardwareID)+":"+std::to_string(C)+":"+std::to_string(B)+":"+
            std::to_string(N)+":"+std::to_string(requestedPacked)+":"+std::to_string(packedAcc32)+":"+
            std::to_string(requestedCoop)+":"+std::to_string(arithmeticAuto)+":"+std::to_string(fastTanh)+":"+std::to_string(wgShared)+":"+
            std::to_string(wgSplit)+":"+std::to_string(wgTile)+":"+std::to_string(S)+":"+std::to_string(dxTarget)+":"+
            std::to_string(adaptiveChunks)+":"+std::to_string(weightLayout)+":"+
            std::to_string(hierarchicalReduce)+":"+std::to_string(forwardWG)+":"+std::to_string(deviceIndex)+":"+(std::getenv("PARANAM_VULKAN_TUNE_CACHE_DIR")?std::getenv("PARANAM_VULKAN_TUNE_CACHE_DIR"):"standalone");
        std::lock_guard<std::mutex> lock(mutex);
        auto select = [&](bool passed) {
            packed = passed ? requestedPacked : 0;
            cooperative = passed && requestedCoop;
            precisionCheck = passed ? 1 : 2;
            configureChunks();
        };
        auto cached = results.find(key);
        if(cached != results.end()) {
            precisionOutputError=cached->second.output;
            precisionGradientError=cached->second.gradient;
            select(cached->second.pass); return;
        }
        uint32_t rng=0x9e3779b9u;
        auto sample=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return float(rng&65535u)/32768.f-1.f;};
        // Use the serialized layer layout and a nonzero stimulus.
        for(int b=0;b<B;++b) {
            float* w=mapped+sW+uint64_t(b)*count;
            for(uint32_t i=0;i<count;++i) w[i]=.08f*sample();
            for(int i=0;i<C;++i) w[i]=.7f+.1f*sample();
            for(int i=0;i<23;++i) {
                const uint32_t conv=C*C*kK[i];
                for(int j=0;j<C;++j) w[wOff[i]+conv+C+j]=.3f*sample();
            }
            for(uint32_t i=0;i<L0;++i) mapped[sIn+uint64_t(b)*L0+i]=.2f*sample();
            for(uint32_t i=0;i<N;++i) mapped[sE+uint64_t(b)*N+i]=.01f*sample();
            mapped[sSc+b]=4.f;
        }
        auto submit=[&]() {
            recordForward(); recordBackward(true);
            run(0,"precision self-check forward"); run(2,"precision self-check backward");
        };
        packed=0; cooperative=false; configureChunks();
        submit();  // if the conventional reference fails, propagate the error
        std::vector<float> output(mapped+sOut,mapped+sOut+uint64_t(B)*N);
        std::vector<float> gradient(mapped+sG,mapped+sG+count);
        select(true);
        bool pass=false;
        double yError=std::numeric_limits<double>::infinity(), gError=yError;
        auto relative=[](const std::vector<float>& ref,const float* value) {
            double diff=0,norm=0;
            for(size_t i=0;i<ref.size();++i) {
                if(!std::isfinite(ref[i]) || !std::isfinite(value[i])) return std::numeric_limits<double>::infinity();
                double d=double(value[i])-ref[i]; diff+=d*d; norm+=double(ref[i])*ref[i];
            }
            return std::sqrt(diff/std::max(norm,1e-30));
        };
        try {
            submit();
            yError=relative(output,mapped+sOut); gError=relative(gradient,mapped+sG);
            pass=yError<=kSelfCheckOutputTolerance && gError<=kSelfCheckGradientTolerance;
        } catch(const std::runtime_error&) {
            vkResetCommandBuffer(cmds[0],0); vkResetCommandBuffer(cmds[2],0);
        }
        precisionOutputError=yError; precisionGradientError=gError;
        select(pass); results[key]={pass,yError,gError};
        std::fprintf(stderr,"Vulkan precision self-check (%s C=%d): %s; output L2=%g gradient L2=%g\n",
                     deviceName.c_str(),C,pass?"passed":"fallback to storage16",yError,gError);
    }

    void autoTuneArithmetic() {
        const char* mode=std::getenv("PARANAM_VULKAN_AUTOTUNE");
        if (!arithmeticAuto || deterministicKernels || (mode && std::atoi(mode)==0 && !readOnlyTune() && !recordTuneDefaults()) ||
            (!physicalGPU && (!mode || std::atoi(mode)!=2)) || (!mode && uint64_t(B)*N<8192)) return;
        // mode 0 conventional storage16, 1 packed, 2 packed/FP32 sums,
        // 3 cooperative matrices. Verify against the same storage precision.
        std::vector<int> modes{0};
        if (C==8) modes.push_back(1);
        if (C==3 || C==8) modes.push_back(2);
        if (C>=8 && cooperativeAvailable) modes.push_back(3);
        auto select=[&](int m) { packed=m==1 || m==2; packedAcc32=m==2; cooperative=m==3; configureChunks(); };
        std::string key=deviceName+"|"+driver+"|"+std::to_string(hardwareDriver)+":"+
            std::to_string(hardwareID)+":"+std::to_string(C)+":"+std::to_string(N)+":"+std::to_string(B)+":"+
            std::to_string(fastTanh)+":"+std::to_string(cooperativeAvailable)+":"+std::to_string(subgroupSize)+":"+std::to_string(deviceIndex);
        if (recordTuneDefaults()) { select(0); saveTune("arithmetic-v3",key,std::array<int,1>{0}); return; }
        // The standalone benchmark evaluates each mode on the complete resident
        // step. Do not preselect by isolated forward/backward timing. This
        // temporary cache is published only after the Python benchmark verifies
        // the actual arithmetic, numerical self-check and complete step.
        if (!readOnlyTune()) {
            if (const char* requested=std::getenv("PARANAM_VULKAN_BENCHMARK_ARITHMETIC")) {
                const int m=std::atoi(requested);
                if (std::find(modes.begin(),modes.end(),m)!=modes.end()) {
                    select(m);
                    saveTune("arithmetic-v3",key,std::array<int,1>{m});
                } else {
                    select(0);
                    std::fprintf(stderr,"Vulkan benchmark arithmetic mode %d unavailable\n",m);
                }
                return;
            }
        }
        std::array<int,1> stored{};
        if (loadTune("arithmetic-v3",key,stored) && std::find(modes.begin(),modes.end(),stored[0])!=modes.end()) {
            select(stored[0]); std::fprintf(stderr,"Vulkan arithmetic autotune cache hit: mode=%d\n",stored[0]); return;
        }
        if (readOnlyTune()) return;
        // Same nonzero stimulus as the experimental arithmetic self-check.
        uint32_t rng=0x9e3779b9u;
        auto sample=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return float(rng&65535u)/32768.f-1.f;};
        for(int b=0;b<B;++b) {
            float* w=mapped+sW+uint64_t(b)*count;
            for(uint32_t i=0;i<count;++i) w[i]=.08f*sample();
            for(int i=0;i<C;++i) w[i]=.7f+.1f*sample();
            for(int i=0;i<23;++i)
                for(int j=0;j<C;++j) w[wOff[i]+C*C*kK[i]+C+j]=.3f*sample();
            for(uint32_t i=0;i<L0;++i) mapped[sIn+uint64_t(b)*L0+i]=.2f*sample();
            for(uint32_t i=0;i<N;++i) mapped[sE+uint64_t(b)*N+i]=.01f*sample();
            mapped[sSc+b]=4.f;
        }
        auto submit=[&](){ run(0,"arithmetic forward"); run(2,"arithmetic backward"); };
        auto close=[](const std::vector<float>& ref,const float* got,double tol) {
            double diff=0,norm=0;
            for(size_t i=0;i<ref.size();++i) {
                if(!std::isfinite(got[i]) || !std::isfinite(ref[i])) return false;
                double d=double(got[i])-ref[i]; diff+=d*d; norm+=double(ref[i])*ref[i];
            }
            return diff<=tol*tol*std::max(norm,1e-30);
        };
        std::vector<float> output,gradient;
        int winner=0; bool stable=true;
        auto sampleChoice=[&](int m)->double {
            select(m);
            try {
                recordForward(); recordBackward(true); submit();
                if(output.empty()) warmTune(physicalGPU,deviceIndex,submit); else submit();
                if(m==0 && output.empty()) {
                    output.assign(mapped+sOut,mapped+sOut+uint64_t(B)*N);
                    gradient.assign(mapped+sG,mapped+sG+count);
                    if(!close(output,mapped+sOut,0.) || !close(gradient,mapped+sG,0.)) return -1.;
                } else {
                    const double tolerance = m == 0 ? kReferenceRepeatTolerance : kArithmeticRelativeTolerance;
                    if(!close(output,mapped+sOut,tolerance) || !close(gradient,mapped+sG,tolerance)) return -1.;
                }
                return tuneBlock([&](){submit();return lastMs[0]+lastMs[2];});
            } catch(const std::runtime_error&) {
                vkResetCommandBuffer(cmds[0],0); vkResetCommandBuffer(cmds[2],0); return -1.;
            }
        };
        const bool baselineMeasured = sampleChoice(0)>0;
        if (baselineMeasured) {
            for(int m:modes) if(m!=0) { auto r=compareTune("arithmetic",winner,m,sampleChoice);stable &= r.stable;if(r.faster) winner=m; }
            if(winner) { auto r=compareTune("arithmetic confirm",0,winner,sampleChoice);stable &= r.stable;if(!r.faster) winner=0; }
        } else stable=false;
        select(winner);
        if (stable || baselineMeasured) saveTune("arithmetic-v3",key,std::array<int,1>{winner});
        std::fprintf(stderr,"Vulkan arithmetic autotune (%s, C=%d): mode=%d\n",deviceName.c_str(),C,winner);
    }

    void autoTune() {
        const char* mode = std::getenv("PARANAM_VULKAN_AUTOTUNE");
        if ((mode && std::atoi(mode) == 0 && !readOnlyTune() && !recordTuneDefaults()) || (!physicalGPU && (!mode || std::atoi(mode) != 2)) ||
            deterministicKernels || (!mode && uint64_t(B)*N < 8192)) return;
        for (const char* knob : {"WGRAD_S", "WGRAD_SHARED", "WGRAD_SPLIT", "WGRAD_TILE", "DEFER_WGRAD", "WGRAD_ADAPTIVE", "WEIGHT_LAYOUT", "HIERARCHICAL_REDUCE", "FORWARD_WG", "WEIGHT_VEC4", "DX_WG", "DPRE_WG", "WGRAD_TREE", "WGRAD_TILE_ROWS", "WGRAD_TAP_GROUP", "SCOPED_FORWARD", "COOP_DIRECT", "COOP_DX_CACHE", "UNIFORM_WEIGHTS", "ACTIVATION_VEC", "GRADIENT_VEC"}) {
            std::string name = std::string("PARANAM_VULKAN_") + knob;
            if (std::getenv(name.c_str()) || std::getenv((name + "_C" + std::to_string(C)).c_str())) return;
        }
        const bool extended = extendedAutotune(mode);
        using Choice = std::array<int, 19>; // old knobs, dx/dpre workgroups, tree, tile rows, tap group, scoped barriers
        static std::mutex mutex;
        const std::string key = deviceName + "|" + driver + "|" + std::to_string(vendorID) + ":" +
            std::to_string(hardwareID) + ":" + std::to_string(hardwareDriver) + ":" +
            std::to_string(C) + ":" + std::to_string(N) + ":" + std::to_string(B) + ":" +
            std::to_string(h16) + ":" + std::to_string(packed) + ":" + std::to_string(packedAcc32) + ":" + std::to_string(fastTanh) + ":" +
            std::to_string(wgShared) + ":" + std::to_string(subgroupSize) + ":" + std::to_string(cooperative) +
            ":" + std::to_string(extended)+":"+std::to_string(deviceIndex);
        std::lock_guard<std::mutex> lock(mutex);
        auto apply = [&](const Choice& c) {
            wgSplit = c[0]; wgTile = c[1]; adaptiveChunks = c[2]; weightLayout = c[3]; wgShared = c[4]; hierarchicalReduce = c[5]; forwardWG = c[6]; weightVec4=c[7];
            dxWG=c[8]; dpreWG=c[9]; wgradTree=c[10]; tileRows=c[11]; tapGroup=c[12]; scopedForward=c[13]; coopDirect=c[14]; coopDXCache=c[15]; uniformWeights=c[16]; activationVec=c[17]; gradientVec=c[18];
            configureChunks();
        };
        if (recordTuneDefaults()) {
            saveTune("acoustic-v7",key,Choice{wgSplit,wgTile,adaptiveChunks,weightLayout,wgShared,hierarchicalReduce,forwardWG,weightVec4,
                dxWG,dpreWG,wgradTree,tileRows,tapGroup,scopedForward,coopDirect,coopDXCache,uniformWeights,activationVec,gradientVec});
            return;
        }
        Choice stored{};
        if (loadTune("acoustic-v7",key,stored) && (stored[0]==0 || stored[0]==1) &&
            (stored[1]==0 || stored[1]==1) && (C!=16 || stored[1]==1) && (C!=3 || !stored[1]) &&
            (stored[2]==0 || stored[2]==1 || stored[2]==32 || stored[2]==64) &&
            (stored[3]==0 || stored[3]==1) && (stored[4]==0 || stored[4]==1) &&
            (subgroupSize>=32 || stored[4]==1) && (stored[5]==0 || stored[5]==1) &&
            (stored[6]==32 || stored[6]==64 || stored[6]==128 || stored[6]==256) &&
            uint32_t(stored[6])<=limits.maxComputeWorkGroupSize[0] &&
            uint32_t(stored[6])<=limits.maxComputeWorkGroupInvocations && (stored[7]==0 || stored[7]==1) &&
            validWG(stored[8]) && validWG(stored[9]) && (stored[10]==0 || stored[10]==1) &&
            (stored[1] ? validTile(stored[11]) : stored[11]==4) &&
            (stored[12]==1 || (stored[12]==2 && stored[1])) && (stored[13]==0 || stored[13]==1) && (stored[14]==0 || stored[14]==1) && (stored[15]==0 || stored[15]==1) &&
            (stored[16]==0 || stored[16]==1) && (stored[17]==0 || stored[17]==1) && (stored[18]==0 || stored[18]==1)) {
            // User-edited or older-build profiles are not timed again. A
            // quick same-arithmetic numerical probe protects the actual
            // forward/backward path before accepting the stored choices.
            if (readOnlyTune() && std::getenv("PARANAM_VULKAN_VALIDATE_PROFILE")) {
                Choice defaults{wgSplit,wgTile,adaptiveChunks,weightLayout,wgShared,hierarchicalReduce,forwardWG,weightVec4,
                    dxWG,dpreWG,wgradTree,tileRows,tapGroup,scopedForward,coopDirect,coopDXCache,uniformWeights,activationVec,gradientVec};
                if (stored!=defaults) {
                    const bool oldProfile=profile, oldLayers=profileLayers, oldGroups=profileGroups, oldDispatches=profileDispatches;
                    profile=profileLayers=profileGroups=profileDispatches=false;
                    bool accepted=false;
                    try {
                        uint32_t rng=0x7f4a7c15u;
                        auto sample=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return float(rng&65535u)/32768.f-1.f;};
                        for(size_t i=0;i<size_t(B)*count;++i) mapped[sW+i]=.06f*sample();
                        for(size_t i=0;i<size_t(B)*L0;++i) mapped[sIn+i]=.1f*sample();
                        for(size_t i=0;i<size_t(B)*N;++i) mapped[sE+i]=.01f*sample();
                        for(int i=0;i<B;++i) mapped[sSc+i]=4.f;
                        auto probe=[&](){recordForward();recordBackward(true);run(0,"profile validation forward");run(2,"profile validation backward");};
                        probe();
                        std::vector<float> g(mapped+sG,mapped+sG+count);
                        std::vector<float> y(mapped+sOut,mapped+sOut+size_t(B)*N);
                        apply(stored); probe();
                        accepted=kernelProbeClose(g,mapped+sG,kKernelRelativeTolerance) &&
                                 kernelProbeClose(y,mapped+sOut,kKernelRelativeTolerance);
                    } catch (const std::runtime_error&) {
                        vkResetCommandBuffer(cmds[0],0);vkResetCommandBuffer(cmds[2],0);
                    }
                    profile=oldProfile;profileLayers=oldLayers;profileGroups=oldGroups;profileDispatches=oldDispatches;
                    if(!accepted) {
                        apply(defaults);
                        std::fprintf(stderr,"Vulkan saved acoustic configuration failed numerical validation; using defaults\n");
                        return;
                    }
                }
            }
            apply(stored);
            std::fprintf(stderr,"Vulkan acoustic autotune current job cache hit C=%d: split=%d tile=%d adaptive=%d layout=%d shared=%d hierarchy=%d forward_wg=%d vec4=%d\n",C,stored[0],stored[1],stored[2],stored[3],stored[4],stored[5],stored[6],stored[7]); return;
        }
        if (readOnlyTune()) return;
        // Do not benchmark serialized diagnostic dispatches. Restore the
        // profile mode before recording the actual training commands.
        struct ProfileRestore {
            Base& base;
            bool enabled, layers, groups, dispatches;
            ~ProfileRestore() {
                base.profile = enabled; base.profileLayers = layers;
                base.profileGroups = groups; base.profileDispatches = dispatches;
            }
        } restore{*this, profile, profileLayers, profileGroups, profileDispatches};
        profile = profileLayers = profileGroups = profileDispatches = false;
        Choice initial{wgSplit, wgTile, adaptiveChunks, weightLayout, wgShared, hierarchicalReduce, forwardWG, weightVec4,dxWG,dpreWG,wgradTree,tileRows,tapGroup,scopedForward,coopDirect,coopDXCache,uniformWeights,activationVec,gradientVec}, winner = initial;
        // Compare warmed candidates against the current winner in alternating order.
        std::vector<Choice> candidates{initial};
        if (C != 16 && !(h16 && cooperative && C >= 8)) {
            Choice split=initial;
            split[0]=1-wgSplit; split[1]=0; split[11]=4; split[12]=1;
            candidates.push_back(split);
            if (wgTile) { Choice untiled=initial; untiled[0]=1; untiled[1]=0; untiled[11]=4; untiled[12]=1; candidates.push_back(untiled); }
            if (C == 8 && wgShared) { split[0]=split[1]=1; candidates.push_back(split); }
        }
        uint32_t rng = 0x7f4a7c15u;
        auto sample = [&]() {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            return (float(rng & 65535u) / 32768.f - 1.f);
        };
        for (size_t i = 0; i < size_t(B)*count; ++i) mapped[sW+i] = .06f*sample();
        for (size_t i = 0; i < size_t(B)*L0; ++i) mapped[sIn+i] = .1f*sample();
        for (size_t i = 0; i < size_t(B)*N; ++i) mapped[sE+i] = .01f*sample();
        for (int i = 0; i < B; ++i) mapped[sSc+i] = 4.f;
        std::vector<float> reference, referenceOutput;
        bool stable = true;
        auto close = [](const std::vector<float>& ref, const float* values) {
            return kernelProbeClose(ref,values,kernelProbeTolerance());
        };
        auto sampleChoice = [&](Choice choice)->double {
            apply(choice);
            try {
                recordForward();
                recordBackward(true);
                run(0, "autotune forward");
                run(2, "autotune warmup");
                auto submit=[&](){run(0,"autotune forward");run(2,"autotune backward");};
                if(reference.empty()) warmTune(physicalGPU,deviceIndex,submit); else submit();
                const float* g = mapped + sG;
                const float* y = mapped + sOut;
                if (!std::all_of(g, g+count, [](float v){return std::isfinite(v);}) ||
                    !std::all_of(y, y+size_t(B)*N, [](float v){return std::isfinite(v);})) return -1.;
                if (reference.empty()) {
                    if (choice != initial || !std::any_of(g, g+count, [](float v){return v != 0.f;})) return -1.;
                    reference.assign(g, g+count);
                    referenceOutput.assign(y, y+size_t(B)*N);
                } else if (!close(reference, g) || !close(referenceOutput, y)) return -1.;
                return tuneBlock([&](){submit();return lastMs[0]+lastMs[2];});
            } catch (const std::runtime_error&) {
                // Optional shader failure: discard its recorded commands.
                vkResetCommandBuffer(cmds[0], 0);
                vkResetCommandBuffer(cmds[2], 0);
                return -1.;
            }
        };
        auto trial=[&](Choice choice) {
            if(choice==winner) return;
            auto r=compareTune("acoustic",winner,choice,sampleChoice);
            stable &= r.stable;
            if(r.faster) winner=choice;
        };
        const bool baselineMeasured = sampleChoice(initial)>0;
        if (baselineMeasured) {
            for (size_t i = 1; i < candidates.size(); ++i) trial(candidates[i]);
            if (!(h16 && cooperative && C >= 8)) {
                // The occupancy heuristic is not necessarily optimal for
                // every physical GPU: measure both fixed variants as well.
                Choice chunkBase = winner;
                Choice adaptive = chunkBase;
                adaptive[2] = 1;
                trial(adaptive);
                if (extended) for (int chunks : {32, 64}) {
                    Choice alternative = chunkBase;
                    alternative[2] = chunks;
                    trial(alternative);
                }
                // Subgroups smaller than 32 need the shared-memory path;
                // C16/tiled reductions have a different fixed layout.
                if (extended && subgroupSize >= 32 && C < 16 && !winner[1]) {
                    Choice reduction = winner;
                    reduction[4] = 1 - reduction[4];
                    trial(reduction);
                }
            }
            if (!packed && !(h16 && cooperative && C >= 8)) {
                Choice layoutChoice = winner;
                layoutChoice[3] = 1 - winner[3];
                trial(layoutChoice);
                if(extended && C>=8) { Choice vectorChoice=winner;vectorChoice[7]=1;trial(vectorChoice); }
                if (extended) {
                    for (int knob : {16,17,18}) {
                        Choice alt=winner; alt[knob]=1-alt[knob]; trial(alt);
                    }
                }
            }
            if (extended && uint64_t(B)*NCH >= 8) {
                Choice hierarchy = winner;
                hierarchy[5] = 1;
                trial(hierarchy);
            }
            if (extended && !(h16 && cooperative && C >= 8)) {
                Choice forwardBase = winner;
                for (int wg : {32, 128, 256}) {
                    if (uint32_t(wg)>limits.maxComputeWorkGroupSize[0] || uint32_t(wg)>limits.maxComputeWorkGroupInvocations) continue;
                    Choice alternative = forwardBase;
                    alternative[6] = wg;
                    trial(alternative);
                }
            }
            if (extended) {
                for (int knob : {8,9}) {
                    if (knob==8 && h16 && cooperative && C>=8) continue;
                    Choice base=winner;
                    for (int wg : {32,64,128,256}) if (validWG(wg)) {
                        Choice alt=base; alt[knob]=wg; trial(alt);
                    }
                }
                if (winner[4] || winner[1]) { Choice alt=winner; alt[10]=1; trial(alt); }
                if (C>=8 && validTile(4)) {
                    // Evaluate a tiled branch even if untiled won earlier.
                    // Grouped taps reuse dPre loads; each weight keeps its own
                    // FP32 accumulator and the original serialized index.
                    Choice base=winner; base[0]=base[1]=1;
                    for (int rows : {2,4,8}) if(validTile(rows)) {
                        for (int taps : {1,2}) {
                            if (taps==2 && h16 && cooperative && C>=8) continue;
                            Choice alt=base;alt[11]=rows;alt[12]=taps;trial(alt);
                        }
                    }
                    if (winner[1] && !winner[10]) { Choice alt=winner;alt[10]=1;trial(alt); }
                }
                Choice alt=winner;alt[13]=1;trial(alt);
                if (h16 && cooperative && C>=8) { alt=winner; alt[14]=1;trial(alt); alt=winner;alt[15]=1;trial(alt); }
            }
            if(winner!=initial) { auto r=compareTune("acoustic confirm",initial,winner,sampleChoice);stable &= r.stable;if(!r.faster) winner=initial; }
        } else stable=false;
        apply(winner);
        if (stable || baselineMeasured) { saveTune("acoustic-v7",key,winner); }
        std::fprintf(stderr, "Vulkan kernel autotune (%s, C=%d, batch=%d, NY=%u): split=%d tile=%d adaptive=%d layout=%d shared=%d hierarchy=%d forward_wg=%d vec4=%d (%s candidates)\n",
                     deviceName.c_str(), C, B, N, wgSplit, wgTile, adaptiveChunks, weightLayout, wgShared, hierarchicalReduce, forwardWG, weightVec4,
                     extended ? "extended" : "stable");
        if (adaptiveChunks) {
            std::fprintf(stderr, "Vulkan weight gradient samples per thread (C=%d):", C);
            for (int i = 0; i < 23; ++i) std::fprintf(stderr, " %d", layerSamples[i]);
            std::fprintf(stderr, "\n");
        }
    }

    void layoutIRFFT() {
        const char* mode = std::getenv("PARANAM_VULKAN_IR_FFT");
        // Explicit trial until physical GPU timing and numerical parity have
        // been verified. Deterministic jobs retain the direct FIR.
        if (deterministicKernels || (mode && std::string(mode)=="0")) return;
        if ((!mode || std::string(mode)=="auto") && (!physicalGPU || irTaps<32 ||
            (std::getenv("PARANAM_VULKAN_AUTOTUNE") && std::atoi(std::getenv("PARANAM_VULKAN_AUTOTUNE"))==0))) return;
        uint64_t needed = uint64_t(N)+irTaps-1, L = 1;
        uint32_t lg = 0;
        while (L < needed && L < (1u<<20)) { L <<= 1; ++lg; }
        if (L < needed || groups(uint32_t(L)) > limits.maxComputeWorkGroupCount[0]
            || uint64_t(B)+1 > limits.maxComputeWorkGroupCount[1]) return;
        const uint64_t extra = (uint64_t(6)*B+3)*L;
        if ((arenaFloats+extra)*4 > limits.maxStorageBufferRange || extra*4 > (128ull<<20)) return;
        // The extra FFT workspace must fit the current heap without
        // consuming the reserve used by streaming/resident training.
        try { if ((arenaFloats+stagingFloats+extra)*4 > audioBudget()) return; }
        catch (const std::runtime_error&) { return; }
        irFFTSize = uint32_t(L); irFFTLog = lg;
        irRawFFT = allocOnce(uint64_t(2)*(B+1)*L);
        irResFFT = allocOnce(uint64_t(2)*B*L);
        irTmpFFT = allocOnce(uint64_t(2)*B*L);
        irTw = allocOnce(L);
        std::fprintf(stderr, "Vulkan trainable IR: FFT length %u (%u taps)\n", irFFTSize, irTaps);
    }

    void recordIRFFT() {
        uint32_t pc[] = {out.base, tgt.base, e.base, irTail.base, irGrad.base, co.base,
            N, mseFrames(), irTaps, uint32_t(B), irFFTSize, irFFTLog, irRawFFT, irResFFT, irTmpFFT, irTw, 0, 0, 0};
        auto fft = [&](uint32_t base, uint32_t windows, bool inverse) {
            pc[17] = inverse ? 1u : 0u; pc[18] = base;
            for (uint32_t len = 2; len <= irFFTSize; len <<= 1) {
                pc[16] = len;
                dispatch("ir_fft", {2}, pc, groups(irFFTSize/2), windows);
            }
        };
        dispatch("ir_fft", {0}, pc, groups(irFFTSize), B+1);
        dispatch("ir_fft", {1}, pc, groups(irFFTSize/2), 1);
        fft(irRawFFT, B+1, false);
        dispatch("ir_fft", {3}, pc, groups(irFFTSize), B);
        fft(irTmpFFT, B, true);
        dispatch("ir_fft", {4}, pc, groups(irFFTSize), B);
        fft(irResFFT, B, false);
        dispatch("ir_fft", {5}, pc, groups(irFFTSize), B);
        fft(irTmpFFT, B, true);
        dispatch("ir_fft", {6}, pc, groups(N), B);
        dispatch("ir_fft", {7}, pc, groups(irFFTSize), 1);
        fft(irTmpFFT, 1, true);
        dispatch("ir_fft", {8}, pc, groups(irTaps-1), 1);
    }

    void autoTuneIR() {
        const char* force=std::getenv("PARANAM_VULKAN_IR_FFT");
        if(!irFFTSize || (force && std::string(force)!="auto")) return;
        if (const char* tune=std::getenv("PARANAM_VULKAN_AUTOTUNE")) if(!std::atoi(tune) && !readOnlyTune()) return;
        const uint32_t fft=irFFTSize;
        std::string key=deviceName+"|"+driver+"|"+std::to_string(hardwareDriver)+":"+
            std::to_string(hardwareID)+":"+std::to_string(C)+":"+std::to_string(N)+":"+std::to_string(B)+":"+
            std::to_string(irTaps)+":"+std::to_string(h16)+":"+std::to_string(packed)+":"+std::to_string(cooperative)+":"+std::to_string(deviceIndex);
        std::array<int,1> stored{};
        if(loadTune("ir",key,stored) && (stored[0]==0 || stored[0]==1)) {
            irFFTSize=stored[0]?fft:0; std::fprintf(stderr,"Vulkan IR autotune cache hit: %s\n",stored[0]?"FFT":"direct"); return;
        }
        if (readOnlyTune()) return;
        uint32_t rng=7241;
        auto sample=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return float(rng&65535u)/32768.f-1.f;};
        for(uint32_t i=0;i<count;++i) mapped[sW+i]=.05f*sample();
        for(int i=0;i<C;++i) mapped[sW+i]=.7f;
        for(int i=0;i<23;++i) for(int j=0;j<C;++j) mapped[sW+wOff[i]+C*C*kK[i]+C+j]=.3f*sample();
        for(uint64_t i=0;i<uint64_t(B)*L0;++i) mapped[sIn+i]=.1f*sample();
        for(uint64_t i=0;i<uint64_t(B)*mseFrames();++i) mapped[sTgt+i]=.1f*sample();
        for(uint32_t i=0;i<irTaps-1;++i) mapped[sIR+i]=.01f*sample();
        std::fill(mapped+sCo,mapped+sCo+uint64_t(B)*kCoeffs,0.f);
        for(int b=0;b<B;++b) { mapped[sCo+b*kCoeffs]=2.f/(B*mseFrames()); mapped[sCo+b*kCoeffs+6]=1.f; }
        std::vector<float> ref,irref;
        bool stable=true;
        int winner=0;
        auto sampleChoice=[&](int use)->double {
            irFFTSize=use?fft:0;
            try {
                recordMse(); run(mseCommand,"IR warmup");
                if(ref.empty()) warmTune(physicalGPU,deviceIndex,[&](){run(mseCommand,"IR thermal warmup");});
                else run(mseCommand,"IR warmup");
                if(!use) {
                    ref.assign(mapped+sG,mapped+sG+count);
                    irref.assign(mapped+sIRGrad,mapped+sIRGrad+irTaps-1);
                }
                auto close=[](const std::vector<float>& r,const float* v) {
                    double diff=0,norm=0;
                    for(size_t i=0;i<r.size();++i) {
                        if(!std::isfinite(v[i]) || !std::isfinite(r[i])) return false;
                        double d=double(v[i])-r[i]; diff+=d*d; norm+=double(r[i])*r[i];
                    }
                    return diff<=4e-6*std::max(norm,1e-30);
                };
                if(!close(ref,mapped+sG) || !close(irref,mapped+sIRGrad)) return -1.;
                return tuneBlock([&](){run(mseCommand,"IR autotune");return lastMs[mseCommand];});
            } catch(const std::runtime_error&) {
                vkResetCommandBuffer(cmds[mseCommand],0); return -1.;
            }
        };
        if(sampleChoice(0)>0) {
            auto r=compareTune("IR",0,1,sampleChoice);stable &= r.stable;
            if(r.faster) { r=compareTune("IR confirm",0,1,sampleChoice);stable &= r.stable;if(r.faster) winner=1; }
        } else stable=false;
        irFFTSize=winner?fft:0;
        if(stable) saveTune("ir",key,std::array<int,1>{winner});
        std::fprintf(stderr,"Vulkan IR autotune (%u taps): %s\n",irTaps,winner?"FFT":"direct");
    }

    // MSE-only step for a static or CPU-conditioned model. Every window in
    // this capture uses the same weights, uploaded just once per device.
    void recordMse(bool waveform = false) {
        const uint32_t stride = W.stride;
        W.stride = 0;
        begin(waveform ? acousticWaveformCommand : mseCommand);
        copy(sW, W.base, count, true);
        copy(sIn, in.base, uint64_t(B) * L0, true);
        copy(sTgt, tgt.base, uint64_t(B) * mseFrames(), true);
        copy(sCo, co.base, uint64_t(B) * kCoeffs, true);
        if (irTaps > 1) copy(sIR, irTail.base, irTaps-1, true);
        barrier(); stamp("upload");
        forwardPasses();
        if (irFFTSize) recordIRFFT();
        else if (irTaps > 1) {
            uint32_t pc[] = {out.base, tgt.base, irResidual.base, e.base, irTail.base, irGrad.base,
                             co.base, N, mseFrames(), irTaps, uint32_t(B)};
            dispatch("ir_mse", {0}, pc, groups(mseFrames()), B);
            dispatch("ir_mse", {1}, pc, groups(N), B);
            dispatch("ir_mse", {2}, pc, irTaps-1, 1);
        } else {
            if (waveform && levelLoss) {
                uint32_t level[] = {out.base, co.base, N};
                dispatch("loss_level", {}, level, 1, B);
            }
            uint32_t pc[] = {out.base, tgt.base, out.base, e.base, co.base, N};
            dispatch("loss", {}, pc, groups(N), B);
        }
        if (packed) {
            uint32_t peak[] = {e.base, dsc.base, N, uint32_t(dxTarget)};
            dispatch("loss_peak", {}, peak, 1, B);
        }
        backwardPasses(true);
        copy(G.base, sG, count, false);
        if (irTaps > 1) copy(irGrad.base, sIRGrad, irTaps-1, false);
        end();
        W.stride = stride;
    }

    // A whole training step in one submission: forward, the batch MRSTFT gradient, the waveform loss gradient
    // (loss.comp, from per-window coefficients) and backward.
    void recordStep(bool fromData = false, int slot = -1, bool shared = false) {
        const uint32_t stride = W.stride;
        if (shared) W.stride = 0;  // every window reads the one uploaded weight vector
        begin(slot >= 0 ? (shared ? sharedPrefetchBase : prefetchBase) + slot
              : fromData ? (shared ? sharedResidentCommand : 6)
              : (shared ? sharedStepCommand : 3));
        copy(sW, W.base, shared ? uint64_t(count) : uint64_t(B) * count, true);
        copyBatchAudio(fromData, slot);
        copyTargetIndices();
        copy(sCo, co.base, uint64_t(B) * kCoeffs, true);
        barrier(); stamp("upload");
        if (fromData) {
            if (!fusedGather) { uint32_t pc[] = {offs.base, 0, data.base, in.base, L0, L0};
              dispatch("gather", {audioStorage->fp32 ? 1 : 0}, pc, groups(L0, 256), B, false); }
            { uint32_t pc[] = {offs.base, 1, data.base, tgt.base, N, N};
              dispatch("gather", {audioStorage->fp32 ? 1 : 0}, pc, groups(N, 256), B); }
        }
        forwardPasses(fromData && fusedGather);
        spectralForward(out, tgt);
        if (splitStep()) {
            downloadPartials(sPart);
            end();
            if (slot >= 0) { W.stride = stride; return; }  // the split-finish command is reused
            // The host gathers every device's sums in batch order. Keep the
            // forward activations and spectra resident for the second submit.
            begin(shared ? sharedSplitFinishCommand : 5);
            uploadPartials(sAll, total);
        }
        spectralBackward(mrg, N, total);
        if (levelLoss) { uint32_t pc[] = {out.base, co.base, N};
          dispatch("loss_level", {}, pc, 1, B); }
        { uint32_t pc[] = {out.base, tgt.base, mrg.base, e.base, co.base, N};
          dispatch("loss", {}, pc, groups(N), B); }
        if (packed) {
            uint32_t pc[] = {e.base, dsc.base, N, uint32_t(dxTarget)};
            dispatch("loss_peak", {}, pc, 1, B);
        }
        backwardPasses(true);
        copy(G.base, sG, count, false);
        end();
        W.stride = stride;
    }

    // The step with the conditioner on the device: first Adam from the previous step's gradients (the host gives the
    // clip factor, which needs both widths), then the weights, forward, loss, backward down to the conditioner.
    void recordSegmentLoss() {
        if (levelLoss) { uint32_t pc[] = {out.base, co.base, lossFrames()};
          dispatch("loss_level", {}, pc, 1, B); }
        { uint32_t pc[] = {out.base, tgt.base, mrg.base, e.base, co.base, lossFrames()};
          dispatch("loss", {}, pc, groups(lossFrames()), B); }
    }

    void recordHyperStep(bool fromData = false, int slot = -1, bool waveformOnly = false) {
        HyperPart& h = *hyper;
        const uint32_t stride = W.stride;
        W.stride = 0;  // every window reads the one weight vector the conditioner writes
        begin(waveformOnly ? (fromData ? waveformDataCommand : waveformCommand)
                           : slot >= 0 ? prefetchBase + slot : fromData ? 8 : 6);
        copyBatchAudio(fromData, slot);
        if (!waveformOnly) { LossBatchScope scope(*this); copyTargetIndices(); }
        copy(sCo, co.base, uint64_t(lossBatch()) * kCoeffs, true);
        copy(sCtl, h.h[0].base, h.size[0], true);
        copy(sHp, h.hp.base, HyperPart::kSettings, true);
        barrier(); stamp("upload");
        if (fromData) {
            if (!fusedGather) { uint32_t pc[] = {offs.base, 0, data.base, in.base, L0, L0};
              dispatch("gather", {audioStorage->fp32 ? 1 : 0}, pc, groups(L0, 256), B, false); }
            uint32_t pc[] = {offs.base, 1, data.base, tgt.base, N, N};
            dispatch("gather", {audioStorage->fp32 ? 1 : 0}, pc, groups(N, 256), B);
        }
        h.adam(*this, G.base);
        h.forward(*this, W.base);
        if (profileGroups) stamp("adam and conditioner");
        forwardPasses(fromData && fusedGather);
        if (splitStep() && !waveformOnly) {
            { LossBatchScope scope(*this);
              spectralForward(lossRegion(out), lossRegion(tgt));
              downloadPartials(sPart); }
            end();
            W.stride = stride;
            return;
        }
        { LossBatchScope scope(*this);
          if (!waveformOnly) spectralPasses(lossRegion(out), lossRegion(tgt), lossRegion(mrg));
          recordSegmentLoss(); }
        if (packed) {
            uint32_t pc[] = {e.base, dsc.base, N, uint32_t(dxTarget)};
            dispatch("loss_peak", {}, pc, 1, B);
        }
        if (profileGroups) stamp("waveform gradient");
        backwardPasses(true);
        if (splitStep()) {
            // Waveform-only loss is already normalized over the whole batch.
            // Exchange just the local weight gradient, not spectral partials.
            copy(G.base, sG, count, false);
        } else {
            h.backward(*this, G.base);
            h.squares(*this, G.base);
            if (profileGroups) stamp("conditioner backward and norm");
            copy(h.sums.base, sSums, h.normFloats(), false);
        }
        end();
        W.stride = stride;
    }

    // Each replica keeps its forward activations until all devices' spectral partials
    // have arrived. Reduce A2 gradients locally, then condition on the GLOBAL gradient.
    void recordSplitHyperBackward() {
        const uint32_t stride = W.stride;
        W.stride = 0;
        begin(10);
        { LossBatchScope scope(*this);
          uploadPartials(sAll, lossTotal());
          spectralBackward(lossRegion(mrg), lossFrames(), lossTotal());
          recordSegmentLoss(); }
        if (packed) {
            uint32_t pc[] = {e.base, dsc.base, N, uint32_t(dxTarget)};
            dispatch("loss_peak", {}, pc, 1, B);
        }
        backwardPasses(true);
        copy(G.base, sG, count, false);
        end();
        W.stride = stride;
        begin(11);
        copy(sG, G.base, count, true);
        barrier(); stamp("global gradient");
        hyper->backward(*this, G.base);
        hyper->squares(*this, G.base);
        if (profileGroups) stamp("conditioner backward and norm");
        copy(hyper->sums.base, sSums, hyper->normFloats(), false);
        end();
    }

    void recordHyper() {
        begin(5);
        hyper->copyState(*this, sState, true);
        end();
        begin(7);  // the pending Adam update, if any, and the state back to the host
        copy(sHp, hyper->hp.base, HyperPart::kSettings, true);
        barrier(); stamp("upload");
        hyper->adam(*this, G.base);
        hyper->copyState(*this, sState, false);
        end();
        recordHyperStep();
        if (dataSamples) recordHyperStep(true);
        if (splitStep()) recordSplitHyperBackward();
        recordHyperStep(false, -1, true);
        if (dataSamples) recordHyperStep(true, -1, true);
    }

    // Both fused step recorders must agree with the streamed API: when a
    // slot is selected the ordinary host staging input is NOT populated.
    void copyBatchAudio(bool fromData, int slot) {
        if (fromData) copy(sOffs, offs.base, uint64_t(B) * 2, true);
        else if (slot >= 0) copyPrefetched(slot);
        else {
            copy(sIn, in.base, uint64_t(B) * L0, true);
            copy(sTgt, tgt.base, uint64_t(B) * N, true);
        }
    }

    uint64_t inputBytes() const { return uint64_t(B) * L0 * 4; }
    uint64_t targetBytes() const { return uint64_t(B) * N * 4; }
    void copyPrefetched(int slot) {
        VkBufferCopy regions[] = {{0, uint64_t(in.base) * 4, inputBytes()},
                                  {inputBytes(), uint64_t(tgt.base) * 4, targetBytes()}};
        vkCmdCopyBuffer(cur, uploads[slot].gpu, arena, 2, regions);
    }
    bool enablePrefetch() {
        if (!hasStep || prefetchBase < 0) return false;
        if (uploadEnabled) return true;
        if (!allocateUploads(inputBytes() + targetBytes())) return false;
        for (int slot = 0; slot < 2; ++slot) {
            if (hyper) recordHyperStep(false, slot);
            else {
                recordStep(false, slot);
                if (sharedPrefetchBase >= 0) recordStep(false, slot, true);
            }
        }
        return true;
    }
    void runStreamed(int normal, const char* label, bool deferTiming = false, bool shared = false,
                     int command = -1) {
        const int slot = selectedUpload;
        selectedUpload = -1;
        if (slot < 0) {
            const int cmd = command >= 0 ? command : normal;
            run(cmd, label, VK_NULL_HANDLE, deferTiming);
            if (cmd != normal) {  // keep timing(normal) reading this submission
                if (deferTiming && !profile) { timingPending[normal]=1; timingAlias[normal]=cmd; }
                else lastMs[normal] = lastMs[cmd];
            }
            return;
        }
        const int base = shared ? sharedPrefetchBase : prefetchBase;
        run(base + slot, label, uploads[slot].ready, deferTiming);
        if (deferTiming && !profile) {
            timingPending[normal]=1;
            timingAlias[normal]=base + slot;
        } else lastMs[normal] = lastMs[base + slot];
        uploads[slot].pending = false;
    }

    void retuneGather() {
        const char* mode=std::getenv("PARANAM_VULKAN_AUTOTUNE");
        if (!dataSamples || !audioStorage || audioStorage->uploaded<L0 || deterministicKernels ||
            std::getenv("PARANAM_VULKAN_GATHER_FUSED") || !extendedAutotune(mode) ||
            (mode && std::atoi(mode)==0 && !readOnlyTune() && !recordTuneDefaults()) || (!physicalGPU && (!mode || std::atoi(mode)!=2))) return;
        const std::string key=deviceName+"|"+driver+"|"+std::to_string(hardwareDriver)+":"+
            std::to_string(hardwareID)+":"+std::to_string(deviceIndex)+":"+std::to_string(C)+":"+
            std::to_string(N)+":"+std::to_string(B)+":"+std::to_string(total)+":"+
            std::to_string(h16)+":"+std::to_string(packed)+":"+std::to_string(cooperative)+":"+
            std::to_string(fastTanh)+":"+std::to_string(bool(hyper))+":"+std::to_string(audioStorage->fp32)+":"+
            std::to_string(wgSplit)+":"+std::to_string(wgTile)+":"+std::to_string(weightLayout);
        auto rebuild=[&]() {
            recordForward();
            if(hyper) { recordHyperStep(true); recordHyperStep(true,-1,true); }
            else { recordStep(true); if (sharedResidentCommand >= 0) recordStep(true, -1, true); }
        };
        if (recordTuneDefaults()) { saveTune("resident-gather",key,std::array<int,2>{int(fusedGather),int(lazyTiming)}); return; }
        std::array<int,2> stored{};
        if (loadTune("resident-gather",key,stored) && (stored[0]==0 || stored[0]==1) &&
            (stored[1]==0 || stored[1]==1)) {
            fusedGather=stored[0];
            if (!profile && hyper && !std::getenv("PARANAM_VULKAN_LAZY_TIMING")) lazyTiming=stored[1];
            rebuild();
            return;
        }
        if (readOnlyTune()) return;
        const bool realProfile=profile, realLayers=profileLayers, realGroups=profileGroups, realDispatches=profileDispatches;
        profile=profileLayers=profileGroups=profileDispatches=false;
        // Reuse a real uploaded excerpt, with the same numerical storage.
        // No actual training state or optimizer submission is involved.
        uint32_t rng=0x9e3779b9u;
        auto sample=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return float(rng&65535u)/32768.f-1.f;};
        for(uint64_t j=0;j<uint64_t(B)*count;j++) mapped[sW+j]=.07f*sample();
        for(uint64_t j=0;j<uint64_t(B)*N;j++) mapped[sE+j]=.01f*sample();
        for(int b=0;b<B;b++) {
            mapped[sSc+b]=4.f;
            uint32_t offset=uint32_t((uint64_t(b)*N)%(audioStorage->uploaded-L0+1));
            std::memcpy(mapped+sOffs+2*b,&offset,4);
            std::memcpy(mapped+sOffs+2*b+1,&offset,4);
        }
        std::vector<float> pred,grad;
        auto sampleChoice=[&](int fused)->double {
            fusedGather=fused;
            try {
                recordForward(true);
                run(0,"resident gather autotune");
                run(2,"resident gather backward");
                const float* y=mapped+sOut; const float* g=mapped+sG;
                if(!std::all_of(y,y+uint64_t(B)*N,[](float x){return std::isfinite(x);}) ||
                   !std::all_of(g,g+count,[](float x){return std::isfinite(x);})) return -1.;
                if(pred.empty()) { pred.assign(y,y+uint64_t(B)*N);grad.assign(g,g+count); }
                else if(offlineKernelProbe()) {
                    if(!kernelProbeClose(pred,y,kernelProbeTolerance()) ||
                       !kernelProbeClose(grad,g,kernelProbeTolerance())) return -1.;
                } else if(std::memcmp(pred.data(),y,pred.size()*4) || std::memcmp(grad.data(),g,grad.size()*4)) return -1.;
                return tuneBlock([&](){run(0,"resident gather autotune");return lastMs[0];});
            } catch(const std::runtime_error&) { vkResetCommandBuffer(cmds[0],0);return -1.; }
        };
        int winner=0;
        if(sampleChoice(0)>0) {
            auto r=compareTune("resident gather",0,1,sampleChoice);
            if(r.faster) {
                r=compareTune("resident gather confirm",0,1,sampleChoice);
                if(r.faster) winner=1;
            }
        }
        fusedGather=winner;
        if (!realProfile && hyper && total==uint32_t(B) && !std::getenv("PARANAM_VULKAN_LAZY_TIMING")) {
            lazyTiming=0;
            recordForward(true);
            auto timed=[&](int lazy)->double {
                run(0,"timestamp warmup",VK_NULL_HANDLE,lazy!=0);
                return tuneBlock([&](){
                    auto t=std::chrono::steady_clock::now();
                    run(0,"timestamp autotune",VK_NULL_HANDLE,lazy!=0);
                    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
                });
            };
            auto r=compareTune("timestamp retrieval",0,1,timed);
            if(r.faster) { r=compareTune("timestamp confirm",0,1,timed);if(r.faster) lazyTiming=1; }
        }
        // Restore ordinary forward and update only the resident recordings.
        profile=realProfile;profileLayers=realLayers;profileGroups=realGroups;profileDispatches=realDispatches;
        rebuild();
        saveTune("resident-gather",key,std::array<int,2>{int(fusedGather),int(lazyTiming)});
        std::fprintf(stderr,"Vulkan resident gather autotune: %s\n",fusedGather ? "fused rechannel" : "separate");
    }

    // Upload FP16 or FP32 samples in bounded, word-aligned staging chunks.
    void setData(const void* values, uint64_t samples, bool fp32 = false) {
        if (!dataSamples || samples > dataSamples || fp32 != audioStorage->fp32)
            throw std::runtime_error("engine without room for this data or audio format mismatch");
        const uint64_t item = fp32 ? 4 : 2, perChunk = kChunk*4/item;
        const auto* bytes = static_cast<const uint8_t*>(values);
        for (uint64_t at = 0; at < samples; at += perChunk) {
            const uint64_t n = std::min(perChunk, samples-at);
            const uint64_t words = (n*item+3)/4;
            mapped[sData + words-1] = 0;
            std::memcpy(mapped+sData, bytes+at*item, size_t(n*item));
            begin(9);
            VkBufferCopy upload{sData*4, at*item, words*4};
            vkCmdCopyBuffer(cur, staging, audioStorage->buffer, 1, &upload);
            barrier();
            end();
            run(9, "data");
        }
        audioStorage->uploaded=samples; ++audioStorage->revision;
        retuneGather();
    }

    Engine(int channels, int frames, int batch, float headScale, int device = -1, bool smooth = false,
           bool step = false, float floorDbfs = -300.f, int wholeBatch = 0, const HyperSpec* spec = nullptr,
           uint64_t samples = 0, Engine* peer = nullptr, int taps = 0, int segments = 1, uint32_t groupedRows = 0)
            : C(channels), N(frames), scale(headScale), fastTanh(smooth), hasStep(step),
              total(wholeBatch > 0 ? uint32_t(wholeBatch) : uint32_t(batch)) {
        if (C != 3 && C != 8 && C != 16) throw std::runtime_error("A2 channels must be 3, 8 or 16");
        if (C == 16 && spec) throw std::runtime_error("A2 16-channel device conditioner is not yet supported");
        if (frames < 1 || batch < 1 || batch > 4096) throw std::runtime_error("invalid frames or batch");
        if (step && frames <= 1024) throw std::runtime_error("MRSTFT requires NY greater than 1024 samples");
        if (total < uint32_t(batch) || total > 4096) throw std::runtime_error("invalid whole batch size");
        if (taps < 0 || taps > frames || (taps && (step || spec))) throw std::runtime_error("invalid MSE IR length");
        lossSegments = segments; wholeLossRows = groupedRows;
        if (groupedRows && (!spec || !peer || !samples || segments<1 || segments>4 ||
                            groupedRows>4096 || uint64_t(batch)*segments>=groupedRows ||
                            frames%segments || frames/segments<=1024))
            throw std::runtime_error("invalid mixed resident groups");
        if (!groupedRows && segments != 1 && (segments < 2 || segments > 4 || !spec || !peer || !samples ||
                              frames % segments || frames/segments <= 1024 || total*segments > 4096))
            throw std::runtime_error("invalid joined resident windows");
        irTaps = taps;
        B = batch; deviceIndex = device;
        openDevice(C >= 8 ? "vk_a2 full" : "vk_a2 lite", peer);
        uint32_t rf = 0; for (int i = 0; i < 23; i++) rf += (kK[i] - 1) * kD[i];
        L0 = N + rf + 15; L[0] = L0;
        for (int i = 0; i < 23; i++) { n[i] = L[i] - (kK[i] - 1) * kD[i]; L[i + 1] = n[i]; }
        Hn = L[23];
        uint32_t off = C;  // rechannel first
        for (int i = 0; i < 23; i++) { wOff[i] = off; off += C * C * kK[i] + 2 * C + C * C + C; }
        headOff = off; count = off + C * 16 + 1;
        auto tune = [&](const char* name) {
            const std::string width = std::string(name) + "_C" + std::to_string(C);
            const char* value = std::getenv(width.c_str());
            return value ? value : std::getenv(name);
        };
        // Weight-gradient sums through shared memory on 32-lane subgroups for the Full width (measured on a T4:
        // layer_wgrad 17 -> 10 ms); subgroupAdd elsewhere (RX 7600, and Lite everywhere). Overrides for tuning only.
        wgShared = subgroupSize < 64 && C >= 8;
        // The user can opt out of measurements. Use the existing vendor and
        // subgroup policy, with unsplit full gradients on NVIDIA (less launch
        // overhead in resident jobs); keep FP32 arithmetic at unchanged storage.
        const char* heur=std::getenv("PARANAM_VULKAN_HEURISTIC");
        if (heur && std::atoi(heur) && physicalGPU && vendorID==0x10DE && C==8)
            wgSplit=0;
        if (const char* v = tune("PARANAM_VULKAN_WGRAD_SHARED")) wgShared = std::atoi(v) != 0;
        if (subgroupSize < 32) wgShared = 1;  // the subgroupAdd variant keeps one row for at most two subgroups
        if (const char* v = tune("PARANAM_VULKAN_WGRAD_S")) S = std::max(1, std::atoi(v));
        if (const char* v = tune("PARANAM_VULKAN_WGRAD_SPLIT")) wgSplit = std::atoi(v) != 0;
        wgTile = C == 16 || (radv && C == 8 && validTile(4));
        if (const char* v = tune("PARANAM_VULKAN_WGRAD_TILE")) wgTile = C == 16 || (C == 8 && std::atoi(v) != 0);
        if (const char* v = std::getenv("PARANAM_VULKAN_DEFER_WGRAD")) deferWgrad = std::atoi(v) != 0;
        // Activations in fp16 and layer gradients in bf16 (experimental: changes the results).
        if (const char* v = std::getenv("PARANAM_VULKAN_FP16")) h16 = std::atoi(v) != 0;
        if (h16 && !half16) throw std::runtime_error(deviceName + ": 16-bit memory needs 16-bit storage buffer access");
        spectralTuneShape=std::to_string(C)+":"+std::to_string(h16)+":"+std::to_string(fastTanh);
        // Trial: the Full width's forward conv and input gradient in packed fp16; needs 16-bit memory.
        if (const char* v = std::getenv("PARANAM_VULKAN_DX_SCALE")) dxTarget = std::atoi(v);  // tuning only
        // Not on NVIDIA: on an L4 the packed input gradient slowed training (memory-only 16 bit was 8.5% faster than
        // 32 bit, with packed math 2% slower) and the packed forward conv alone gained nothing. 2 turns it on anyway.
        if (const char* v = std::getenv("PARANAM_VULKAN_PACKED")) {
            int mode = std::atoi(v);
            packedAcc32 = mode == 3;
            packed = h16 && (C == 8 || packedAcc32) && mode != 0 && (vendorID != 0x10DE || mode >= 2);
        }
        const char* coopOverride = std::getenv("PARANAM_VULKAN_COOP");
        const char* packedOverride = std::getenv("PARANAM_VULKAN_PACKED");
        // An explicitly selected experimental mode is kept (subject to the
        // existing numerical check); automatic selection never changes storage.
        arithmeticAuto = h16 && float16 && (!packedOverride || std::string(packedOverride)=="auto") &&
                         (!coopOverride || std::string(coopOverride)=="auto");
        cooperative = cooperativeAvailable && h16 && C>=8 &&
                      coopOverride && std::atoi(coopOverride)!=0;
        if (packed && !float16) {
            std::fprintf(stderr, "WARNING: %s has no fp16 arithmetic; computing in 32 bits.\n", deviceName.c_str());
            packed = false;
        }
        if (const char* v = std::getenv("PARANAM_VULKAN_DETERMINISTIC")) deterministicKernels = std::atoi(v) != 0;
        if (const char* v = tune("PARANAM_VULKAN_WGRAD_ADAPTIVE")) {
            int value = std::atoi(v);
            if (value == 1 || value == 32 || value == 64) adaptiveChunks = value;
        }
        // Long, resident-width RTX 40 batches benefit from the contiguous
        // weight layout with conventional FP32 arithmetic (same storage).
        if (heur && std::atoi(heur) && physicalGPU && vendorID==0x10DE && C==8 &&
                h16 && !packed && !cooperative && N>=4096 && B>=8 &&
                deviceName.find("RTX 40")!=std::string::npos)
            weightLayout=1;
        if (const char* v = tune("PARANAM_VULKAN_WEIGHT_LAYOUT")) weightLayout = std::atoi(v) != 0;
        if (const char* v = tune("PARANAM_VULKAN_WEIGHT_VEC4")) weightVec4 = std::atoi(v) != 0;
        if (const char* v = tune("PARANAM_VULKAN_UNIFORM_WEIGHTS")) uniformWeights = std::atoi(v) != 0;
        if (const char* v = tune("PARANAM_VULKAN_ACTIVATION_VEC")) activationVec = std::atoi(v) != 0;
        if (const char* v = tune("PARANAM_VULKAN_GRADIENT_VEC")) gradientVec = std::atoi(v) != 0;
        if (const char* v = tune("PARANAM_VULKAN_HIERARCHICAL_REDUCE")) hierarchicalReduce = std::atoi(v) != 0;
        if (wgShared) wgradTree = 1;
        if (vendorID == 0x10DE && C == 8) { dxWG = 256; forwardWG = 128; }
        if (const char* v = tune("PARANAM_VULKAN_FORWARD_WG")) {
            int value = std::atoi(v);
            if ((value == 32 || value == 64 || value == 128 || value == 256) &&
                uint32_t(value) <= limits.maxComputeWorkGroupSize[0] && uint32_t(value) <= limits.maxComputeWorkGroupInvocations) forwardWG = value;
        }
        if (const char* v=tune("PARANAM_VULKAN_DX_WG")) if(validWG(std::atoi(v))) dxWG=std::atoi(v);
        if (const char* v=tune("PARANAM_VULKAN_DPRE_WG")) if(validWG(std::atoi(v))) dpreWG=std::atoi(v);
        // Backward defaults measured into the code (RTX 4060 profile: Full
        // backward 6.35ms of 11.1ms GPU/batch, memory-bound): parallel tree
        // reduction for the shared wgrad transpose instead of one lane
        // serially summing 64 shared values per weight, and the workgroup
        // sizes the autotuner kept selecting on NVIDIA Full width. Saved
        // profiles from older builds are invalidated by the acoustic-v7
        // cache key so these defaults actually take effect; explicit env
        // overrides below still win.
        if (const char* v = std::getenv("PARANAM_VULKAN_DX_SLIDE")) {
            int value = std::atoi(v);
            dxSlide = (value == 1 || value == 2 || value == 4 || value == 8) ? value : 1;
        }
        if (const char* v = std::getenv("PARANAM_VULKAN_SCOPED_BACKWARD")) scopedBackward = std::atoi(v) != 0;
        if (const char* v=tune("PARANAM_VULKAN_WGRAD_TREE")) wgradTree=std::atoi(v)!=0;
        if (radv && wgTile && validTile(2)) tileRows=2;
        if (const char* v=tune("PARANAM_VULKAN_WGRAD_TILE_ROWS")) if(wgTile && validTile(std::atoi(v))) tileRows=std::atoi(v);
        if (const char* v=tune("PARANAM_VULKAN_WGRAD_TAP_GROUP")) if(wgTile && std::atoi(v)==2) tapGroup=2;
        if (const char* v=tune("PARANAM_VULKAN_SCOPED_FORWARD")) scopedForward=std::atoi(v)!=0;
        if (const char* v=tune("PARANAM_VULKAN_COOP_DIRECT")) coopDirect=std::atoi(v)!=0;
        if (const char* v=tune("PARANAM_VULKAN_COOP_DX_CACHE")) coopDXCache=std::atoi(v)!=0;
        if (const char* v=std::getenv("PARANAM_VULKAN_GATHER_FUSED")) fusedGather=std::atoi(v)!=0;
        if (const char* v=std::getenv("PARANAM_VULKAN_LAZY_TIMING")) lazyTiming=std::atoi(v)!=0;
        if (deterministicKernels) { wgTile=C==16; fusedGather=lazyTiming=0; adaptiveChunks = 0; weightLayout = 0; hierarchicalReduce = 0; forwardWG = 64; weightVec4=0; uniformWeights=activationVec=gradientVec=0;
            dxWG=dpreWG=64; wgradTree=0; scopedBackward=0; tileRows=4; tapGroup=1; scopedForward=0; coopDirect=0; coopDXCache=0; }
        NCH = (L0 + 64 * S - 1) / (64 * S);
        configureChunks();
        alloc(L0, in);
        for (int i = 0; i < 23; i++) alloc(uint64_t(C) * L[i], x[i]);
        for (int i = 0; i < 23; i++) alloc(uint64_t(C) * n[i], act[i]);
        if (fastTanh) for (int i = 0; i < 23; i++) alloc(uint64_t(C) * n[i], derivative[i]);
        alloc(uint64_t(C) * Hn, head); alloc(N, out); alloc(N, e); alloc(uint64_t(C) * Hn, dHead);
        alloc(uint64_t(C) * L0, dPre); if (deferWgrad) alloc(uint64_t(C) * L0, dPreNext); alloc(uint64_t(C) * L0, dX[0]); alloc(uint64_t(C) * L0, dX[1]);
        alloc(count, W);
        // Keep a small, aligned UBO available for persisted kernel profiles.
        // No extra allocation or copies during a training step unless selected.
        const uint64_t alignment = std::max<uint64_t>(16, limits.minUniformBufferOffsetAlignment);
        const uint64_t pad = ((alignment - (arenaFloats*4)%alignment)%alignment)/4;
        const uint32_t vecs = std::min<uint32_t>(65536,limits.maxUniformBufferRange)/16;
        if (arenaFloats+pad+uint64_t(vecs)*4 < (1ull<<32)) {
            allocOnce(pad); uniformBase=allocOnce(uint64_t(vecs)*4); uniformVecs=vecs;
        }
        alloc(uint64_t(count) * NCH, part); alloc(count, G); alloc(1, dsc);
        sW = 0; sIn = sW + uint64_t(B) * count; sOut = sIn + uint64_t(B) * L0; sE = sOut + uint64_t(B) * N;
        sG = sE + uint64_t(B) * N; sSc = sG + uint64_t(B) * count; stagingFloats = sSc + B;
        if (hasStep) {
            alloc(N, tgt); alloc(N, mrg); alloc(kCoeffs * lossSegments, co);
            { LossBatchScope scope(*this); spectralLayout(lossFrames(), lossTotal(), floorDbfs); }
            sTgt = stagingFloats; sCo = sTgt + uint64_t(B) * N;
            uint64_t sConst = sCo + uint64_t(lossBatch()) * kCoeffs;
            stagingFloats = sConst + constants.size();
            if (splitStep()) {
                sPart = stagingFloats; stagingFloats += uint64_t(lossBatch()) * partialFloats();
                sAll = stagingFloats; stagingFloats += uint64_t(lossTotal()) * partialFloats();
            }
            if (spec) {
                if (uint32_t(spec->weights) != count) throw std::runtime_error("conditioner and A2 weight counts differ");
                hyper.reset(new HyperPart);
                hyper->allocate(*this, *spec);
                sCtl = stagingFloats; sHp = sCtl + hyper->size[0]; sSums = sHp + HyperPart::kSettings;
                sState = sSums + hyper->normFloats(); sHyper = sState + hyper->stateFloats();
                stagingFloats = sHyper + hyper->constants.size();
            }
            if (samples) {
                // ABI extension: bit 32 requests FP32 audio; the lower 32 bits
                // remain the number of samples. Old callers still request FP16.
                const bool audioFP32 = (samples & (1ull << 32)) != 0;
                samples &= ~(1ull << 32);
                if (!samples || samples >= (1ull << 32)) throw std::runtime_error("training data too large");
                dataSamples = samples;
                if (peer) {
                    if (audioStorage->samples != samples || audioStorage->fp32 != audioFP32) throw std::runtime_error("shared audio capacity mismatch");
                } else {
                    const uint64_t audioBytes = audioFP32 ? samples*4 : ((samples+1)/2)*4;
                    if (audioBytes > limits.maxStorageBufferRange)
                        throw std::runtime_error("resident audio exceeds storage buffer range");
                    audioStorage = std::make_shared<AudioStorage>();
                    audioStorage->dev = dev; audioStorage->samples = samples; audioStorage->fp32 = audioFP32;
                    makeBuffer(audioBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, audioStorage->buffer, audioStorage->memory,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false, true);
                }
                data.base = 0; offs.base = allocOnce(uint64_t(B) * 2);
                sOffs = stagingFloats; sData = sOffs + uint64_t(B) * 2; stagingFloats = sData + kChunk;
            }
            int commands = spec && splitStep() ? 12 : samples ? 10 : spec ? 8 : splitStep() ? 6 : 5;
            if (spec) {
                stateCopyCommand = commands++;
                waveformCommand = commands++;
                if (samples) waveformDataCommand = commands++;
            }
            if (!spec) {
                mseCommand = commands++; acousticWaveformCommand = commands++;
                sharedStepCommand = commands++;
                if (samples) sharedResidentCommand = commands++;
                if (splitStep()) sharedSplitFinishCommand = commands++;
            }
            if (uploadQueue) {
                prefetchBase = commands; commands += 2;
                if (!spec) { sharedPrefetchBase = commands; commands += 2; }
            }
            { LossBatchScope scope(*this); openBuffers(commands); }
            std::memcpy(mapped + sConst, constants.data(), constants.size() * 4);
            if (spec) std::memcpy(mapped + sHyper, hyper->constants.data(), hyper->constants.size() * 4);
            begin(4);
            copy(sConst, constBase, constants.size(), true);
            if (spec) hyper->copyConstants(*this, sHyper);
            barrier();  // transfer visibility for compute in following submissions
            end();
            run(4, "constants");
            { LossBatchScope scope(*this); autoTuneMRSTFT(lossRegion(out),lossRegion(tgt),lossRegion(mrg),sOut,sTgt,sE); }
            autoTuneArithmetic();
            checkCooperative();
            configureChunks();
            autoTune();
            checkExperimentalPrecision();
            if (precisionCheck == 2) autoTune(); // retune the actual conventional fallback
            // Split hyper uses command 5 for state upload, not the ordinary split finish.
            if (!spec || (!splitStep() && lossSegments == 1 && !wholeLossRows)) recordStep();
            if (samples && !spec) recordStep(true);
            if (!spec) {
                recordStep(false, -1, true);
                if (samples) recordStep(true, -1, true);
            }
            if (spec) recordHyper();
        } else {
            alloc(N, tgt); alloc(kCoeffs, co);
            sTgt = stagingFloats; sCo = sTgt + uint64_t(B) * N;
            stagingFloats = sCo + uint64_t(lossBatch()) * kCoeffs;
            if (irTaps > 1) {
                irTail.base = allocOnce(irTaps-1);
                irResidual.base = allocOnce(uint64_t(B)*mseFrames());
                irGrad.base = allocOnce(irTaps-1);
                sIR = stagingFloats; sIRGrad = sIR + irTaps-1;
                stagingFloats = sIRGrad + irTaps-1;
                layoutIRFFT();
            }
            mseCommand = 3;
            if (!irTaps) acousticWaveformCommand = 4;
            openBuffers(irTaps ? 4 : 5, irRawFFT, &irFFTSize);
            autoTuneArithmetic();
            checkCooperative();
            configureChunks();
            autoTune();
            checkExperimentalPrecision();
            if (precisionCheck == 2) autoTune(); // retune the actual conventional fallback
        }
        recordForward(); recordBackward(); recordBackward(true);
        if (mseCommand >= 0) { autoTuneIR(); recordMse(); }
        if (acousticWaveformCommand >= 0) recordMse(true);
        if (peer && dataSamples) retuneGather();
    }
};


// A device can also run a share of a larger batch (T windows over several devices). The spectral convergence norms
// span the whole batch, so the gradient takes two submissions: `partials` runs this device's windows up to their
// partial sums; the host gathers every device's sums in window order. Compact mode locally sums each window
// before exchange, changing floating-point reduction order but not the batch objective. Legacy mode keeps
// the original exact per-frame order. Finish reduces globally, then backpropagates its own windows.
struct Mrstft : Base {
    uint32_t N, T;  // T: windows of the whole batch (B of them on this device)
    Region pred, tgt, grad;
    uint64_t sPred, sTgt, sGrad, sConst, sPart = 0, sAll = 0;
    bool split() const { return T != uint32_t(B); }
    uint64_t partialFloats() const { uint64_t n = 0; for (auto& r : res) n += partialSize(r); return n; }  // per window

    void recordSplit() {
        begin(0);
        copy(sPred, pred.base, uint64_t(B) * N, true);
        copy(sTgt, tgt.base, uint64_t(B) * N, true);
        copyTargetIndices();
        barrier(); stamp("upload");
        spectralForward(pred, tgt);
        downloadPartials(sPart);
        end();
        begin(2);
        uploadPartials(sAll, T);
        spectralBackward(grad, N, T);
        copy(grad.base, sGrad, uint64_t(B) * N, false);
        end();
    }

    void record() {
        if (split()) { recordSplit(); return; }
        begin(0);
        copy(sPred, pred.base, uint64_t(B) * N, true);
        copy(sTgt, tgt.base, uint64_t(B) * N, true);
        copyTargetIndices();
        barrier(); stamp("upload");
        spectralPasses(pred, tgt, grad);
        copy(grad.base, sGrad, uint64_t(B) * N, false);
        end();
    }

    Mrstft(int samples, int batch, int total = 0, int device = -1, float floorDbfs = -300.f) : N(samples), T(total > 0 ? total : batch) {
        if (samples <= 1024 || batch < 1 || batch > 4096) throw std::runtime_error("MRSTFT requires NY greater than 1024 samples");
        if (!std::isfinite(floorDbfs) || floorDbfs < -300.f || floorDbfs > 0.f) throw std::runtime_error("invalid MRSTFT soft floor");
        if (T < uint32_t(batch) || T > 4096) throw std::runtime_error("MRSTFT share larger than its whole batch");
        B = batch; deviceIndex = device;
        openDevice("vk_mrstft");
        alloc(N, pred); alloc(N, tgt); alloc(N, grad);
        spectralLayout(N, T, floorDbfs);
        sPred = 0; sTgt = sPred + uint64_t(B) * N; sGrad = sTgt + uint64_t(B) * N; sConst = sGrad + uint64_t(B) * N;
        stagingFloats = sConst + constants.size();
        if (split()) {
            sPart = stagingFloats; stagingFloats += uint64_t(B) * partialFloats();
            sAll = stagingFloats; stagingFloats += uint64_t(T) * partialFloats();
        }
        openBuffers(3);
        // Upload the windows and twiddles once.
        std::memcpy(mapped + sConst, constants.data(), constants.size() * 4);
        begin(1);
        copy(sConst, constBase, constants.size(), true);
        end();
        run(1, "constants");
        autoTuneMRSTFT(pred,tgt,grad,sPred,sTgt,sGrad);
        record();
    }
};
// The conditioner alone on its own device, to compare it with the NumPy one.
struct Hyper : Base {
    HyperPart h;
    Region W, G;
    uint64_t sP, sW, sG, sGP, sCtl, sState=0, sHp=0, sSums=0;
    bool film;

    Hyper(int device, const HyperSpec& spec, bool isFilm = false) : film(isFilm) {
        deviceIndex = device; B = 1;
        openDevice("vk_hyper");
        h.allocate(*this, spec);
        alloc(h.count, W); alloc(h.count, G);
        sP = 0; sW = sP + h.nParams + h.count; sG = sW + h.count; sGP = sG + h.count; sCtl = sGP + h.nParams;
        const uint64_t sConst = sCtl + h.size[0];
        stagingFloats = sConst + h.constants.size();
        if (film) {
            sState = stagingFloats; sHp = sState + h.stateFloats();
            sSums = sHp + HyperPart::kSettings; stagingFloats = sSums + h.normFloats();
        }
        openBuffers(film ? 8 : 4);
        std::memcpy(mapped + sConst, h.constants.data(), h.constants.size() * 4);
        begin(2);
        h.copyConstants(*this, sConst);
        end();
        run(2, "constants");
        begin(3);
        copy(sP, h.P.base, h.nParams, true);
        copy(sP + h.nParams, h.base.base, h.count, true);
        end();
        begin(0);
        copy(sCtl, h.h[0].base, h.size[0], true);
        barrier(); stamp("upload");
        h.forward(*this, W.base);
        copy(W.base, sW, h.count, false);
        end();
        begin(1);
        copy(sG, G.base, h.count, true);
        barrier(); stamp("upload");
        h.backward(*this, G.base, film);
        if (film) {
            h.pass(*this, 10, G.base, 0, h.h.back().base, W.base, h.fwdT.base, h.count, 0, h.count);
            copy(W.base, sG, h.count, false);
        }
        copy(h.gP.base, sGP, h.nParams, false);
        end();
        if (film) {
            begin(4);
            h.copyState(*this,sState,true);
            end();
            // The one shared gradient already includes all active widths.
            begin(5);
            copy(sG,G.base,h.count,true);
            barrier();
            h.backward(*this,G.base,true);
            // mode 10 is pointwise; replacing the raw gradient in place
            // keeps the modulated acoustic base gradient for Adam.
            h.pass(*this,10,G.base,0,h.h.back().base,G.base,h.fwdT.base,h.count,0,h.count);
            h.squares(*this,G.base);
            copy(h.sums.base,sSums,h.normFloats(),false);
            end();
            begin(6);
            copy(sHp,h.hp.base,HyperPart::kSettings,true);
            copy(sCtl,h.h[0].base,h.size[0],true);
            barrier();
            h.adam(*this,G.base);
            h.forward(*this,W.base);
            copy(W.base,sW,h.count,false);
            end();
            begin(7);
            copy(sHp,h.hp.base,HyperPart::kSettings,true);
            barrier();
            h.adam(*this,G.base);
            h.copyState(*this,sState,false);
            end();
        }
    }
    // Upload the trained tensors (parameter block and base weights)
    void set(const float* params, const float* baseWeights) {
        std::memcpy(mapped + sP, params, size_t(h.nParams) * 4);
        std::memcpy(mapped + sP + h.nParams, baseWeights, size_t(h.count) * 4);
        run(3, "parameters");
    }
};
}

// Why the last failing call on this thread failed, or the empty string.
PUBLIC const char* vk_a2_error() { return lastError.c_str(); }

PUBLIC Engine* vk_a2_create(int channels, int frames, int batch, float scale) noexcept {
    try { lastError.clear(); return new Engine(channels, frames, batch, scale); }
    catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
// As vk_a2_create on Vulkan device `device` (index in the instance's device list; -1 as vk_a2_create)
PUBLIC Engine* vk_a2_create_on(int device, int channels, int frames, int batch, float scale) noexcept {
    try { lastError.clear(); return new Engine(channels, frames, batch, scale, device); }
    catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
PUBLIC Engine* vk_a2_create_activation(int device, int channels, int frames, int batch, float scale, int fastTanh) noexcept {
    try { lastError.clear(); return new Engine(channels, frames, batch, scale, device, fastTanh != 0); }
    catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
PUBLIC const char* vk_a2_device_name(Engine* e) { return e->deviceName.c_str(); }
PUBLIC const char* vk_a2_device_driver(Engine* e) { return e->driver.c_str(); }
// Report what the created engine actually uses, not the requested environment flags.
// Bits: device supports 16-bit storage / FP16 arithmetic; active storage / active packed arithmetic.
PUBLIC int vk_a2_physical_gpu(Engine* e) { return e->physicalGPU ? 1 : 0; }
PUBLIC uint32_t vk_a2_precision_flags(Engine* e) {
    return (e->half16 ? 1u : 0u) | (e->float16 ? 2u : 0u) |
           (e->h16 ? 4u : 0u) | (e->packed ? 8u : 0u) | (e->h16 && e->cooperative && e->C >= 8 ? 16u : 0u) | (e->packed && e->packedAcc32 ? 32u : 0u);
}
// Caller provides 27 int32s: split, tiled, actual layout, 23 layer sample counts, fixed head chunk size.
PUBLIC void vk_a2_kernel_config(Engine* e, int32_t* out) {
    out[0] = e->wgSplit; out[1] = e->wgTile;
    out[2] = !e->packed && !(e->h16 && e->cooperative && e->C >= 8) ? e->weightLayout : 0;
    for (int i = 0; i < 23; ++i) out[3+i] = e->layerSamples[i];
    out[26] = e->S;
}
PUBLIC uint32_t vk_a2_ir_fft_size(Engine* e) { return e->irFFTSize; }
PUBLIC int vk_a2_hierarchical_reduce(Engine* e) { return e->hierarchicalReduce; }
PUBLIC uint32_t vk_a2_device_group_size(Engine* e) { return e->deviceGroupSize; }
PUBLIC int vk_a2_precision_check(Engine* e) { return e->precisionCheck; }
PUBLIC double vk_a2_precision_output_error(Engine* e) { return e->precisionOutputError; }
PUBLIC double vk_a2_precision_gradient_error(Engine* e) { return e->precisionGradientError; }
PUBLIC int vk_a2_wgrad_shared(Engine* e) { return e->wgShared; }
PUBLIC int vk_a2_adaptive_chunks(Engine* e) { return e->adaptiveChunks; }
PUBLIC int vk_a2_forward_wg(Engine* e) { return e->forwardWG; }
PUBLIC int vk_a2_dx_wg(Engine* e) { return e->h16 && e->cooperative && e->C>=8 ? 32 : e->dxWG; }
PUBLIC int vk_a2_dpre_wg(Engine* e) { return e->dpreWG; }
PUBLIC int vk_a2_wgrad_tree(Engine* e) { return (e->wgShared || e->wgTile) ? e->wgradTree : 0; }
PUBLIC int vk_a2_tile_rows(Engine* e) { return e->wgTile ? e->tileRows : 0; }
PUBLIC int vk_a2_tap_group(Engine* e) { return e->wgTile && !(e->h16 && e->cooperative && e->C>=8) ? e->tapGroup : 1; }
PUBLIC int vk_a2_coop_dx_cache(Engine* e) { return e->cooperative && e->h16 && e->C>=8 ? e->coopDXCache : 0; }
PUBLIC int vk_a2_coop_direct(Engine* e) { return e->cooperative && e->h16 && e->C>=8 ? e->coopDirect : 0; }
PUBLIC int vk_a2_scoped_forward(Engine* e) { return e->scopedForward; }
PUBLIC int vk_a2_scoped_backward(Engine* e) { return e->scopedBackward; }
PUBLIC int vk_a2_dx_slide(Engine* e) { return !e->packed && e->C <= 8 ? e->dxSlide : 1; }
PUBLIC int vk_a2_defer_wgrad(Engine* e) { return e->deferWgrad; }
PUBLIC int vk_a2_compact_partials(Engine* e) { return e->compactPartials; }
PUBLIC int vk_a2_fused_gather(Engine* e) { return e->dataSamples ? e->fusedGather : 0; }
PUBLIC int vk_a2_lazy_timing(Engine* e) { return e->dataSamples && e->hyper && !e->profile && !e->splitStep() ? e->lazyTiming : 0; }
PUBLIC int vk_a2_target_index(Engine* e) { return e->residualEnabled() && e->dataSamples ? e->targetIndexPolicy : 0; }
PUBLIC int vk_a2_weight_vec4(Engine* e) { return !e->packed && !(e->h16 && e->cooperative && e->C>=8) ? e->weightVec4 : 0; }
PUBLIC int vk_a2_uniform_weights(Engine* e) { return !e->packed && !(e->h16 && e->cooperative && e->C>=8) ? e->uniformWeights : 0; }
PUBLIC int vk_a2_activation_vec(Engine* e) { return !e->packed && !(e->h16 && e->cooperative && e->C>=8) ? e->activationVec : 0; }
PUBLIC int vk_a2_gradient_vec(Engine* e) { return !e->packed && !(e->h16 && e->cooperative && e->C>=8) ? e->gradientVec : 0; }
PUBLIC int vk_a2_mrstft_wg(Engine* e) { return e->mrWG; }
PUBLIC int vk_a2_mrstft_wg_2048(Engine* e) { return e->mrResolutionWG[1]; }
PUBLIC int vk_a2_mrstft_wg_512(Engine* e) { return e->mrResolutionWG[2]; }
PUBLIC int vk_a2_ola_wg(Engine* e) { return e->olaWG; }
PUBLIC int vk_a2_fused_ola(Engine* e) { return e->fusedOLA; }
PUBLIC int vk_mrstft_wg(Mrstft* e) { return e->mrWG; }
PUBLIC void vk_a2_destroy(Engine* e) { delete e; }
PUBLIC size_t vk_a2_count(Engine* e) { return e->count; }
PUBLIC size_t vk_a2_input_length(Engine* e) { return e->L0; }

// weights: batch x count, input: batch x (frames + 6346), output: batch x frames
PUBLIC int vk_a2_forward(Engine* e, const float* weights, const float* input, float* output) noexcept {
    try {
        std::memcpy(e->mapped + e->sW, weights, size_t(e->B) * e->count * 4);
        std::memcpy(e->mapped + e->sIn, input, size_t(e->B) * e->L0 * 4);
        e->run(0, "forward", VK_NULL_HANDLE, e->lazyStepTiming);
        std::memcpy(output, e->mapped + e->sOut, size_t(e->B) * e->N * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}

// error: batch x frames (dLoss/dOutput), result: batch x count gradients, after vk_a2_forward on the same batch
static int backward(Engine* e, const float* error, float* result, bool summed) noexcept {
    try {
        float* dst = e->mapped + e->sE;
        for (size_t i = 0, n = size_t(e->B) * e->N; i < n; i++) dst[i] = error[i] * e->scale;
        for (int b = 0; e->packed && b < e->B; b++) {  // a power of two, so scaling and back are exact
            float peak = 0;
            for (uint32_t i = 0; i < e->N; i++) peak = std::max(peak, std::fabs(error[size_t(b) * e->N + i] * e->scale));
            int exponent = peak > 0 && std::isfinite(peak) ? std::max(-100, std::min(100, e->dxTarget - std::ilogb(peak) - 1)) : 0;
            e->mapped[e->sSc + b] = std::ldexp(1.f, exponent);
        }
        e->run(summed ? 2 : 1, summed ? "backward-sum" : "backward", VK_NULL_HANDLE, e->lazyStepTiming);
        if (summed) {
            if (e->lazyStepTiming && !e->profile) { e->timingPending[1]=1; e->timingAlias[1]=2; }
            else e->lastMs[1] = e->lastMs[2];
        }
        std::memcpy(result, e->mapped + e->sG, size_t(summed ? 1 : e->B) * e->count * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}

// weights: one vector for the capture. factor includes the GLOBAL batch
// mean, so summing local results across unequal shares is correct.
PUBLIC int vk_a2_mse_masked(Engine* e, const float* weights, const float* inputs, const float* targets,
                      float factor, int active, float* gradient) noexcept {
    try {
        if (e->mseCommand < 0 || e->selectedUpload >= 0) throw std::runtime_error("MSE engine unavailable");
        if (active < 1 || active > e->B) throw std::runtime_error("invalid active MSE batch");
        std::memcpy(e->mapped + e->sW, weights, size_t(e->count) * 4);
        std::memcpy(e->mapped + e->sIn, inputs, size_t(e->B) * e->L0 * 4);
        std::memcpy(e->mapped + e->sTgt, targets, size_t(e->B) * e->mseFrames() * 4);
        if (e->irTaps > 1) std::memcpy(e->mapped + e->sIR, weights + e->count, size_t(e->irTaps-1)*4);
        float* co = e->mapped + e->sCo;
        std::fill(co, co + size_t(e->B) * Engine::kCoeffs, 0.f);
        for (int b = 0; b < e->B; b++) {
            co[size_t(b) * Engine::kCoeffs] = b < active ? factor : 0.f;
            co[size_t(b) * Engine::kCoeffs + 6] = e->scale;
        }
        e->run(e->mseCommand, "MSE", VK_NULL_HANDLE, e->lazyStepTiming);
        std::memcpy(gradient, e->mapped + e->sG, size_t(e->count) * 4);
        if (e->irTaps > 1) std::memcpy(gradient + e->count, e->mapped + e->sIRGrad, size_t(e->irTaps-1)*4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
// Whole waveform loss (ESR, level or MSE) with precomputed batch-global
// coefficients; no spectral work or CPU waveform gradient.
PUBLIC int vk_a2_waveform(Engine* e, const float* weights, const float* inputs,
                         const float* targets, const float* coeffs, float* gradient) noexcept {
    try {
        if (e->acousticWaveformCommand < 0 || e->selectedUpload >= 0)
            throw std::runtime_error("acoustic waveform engine unavailable");
        for (int b=0;b<e->B;++b)
            if (coeffs[size_t(b)*Engine::kCoeffs+3] != 0.f)
                throw std::runtime_error("waveform-only step requires zero spectral weight");
        std::memcpy(e->mapped+e->sW,weights,size_t(e->count)*4);
        std::memcpy(e->mapped+e->sIn,inputs,size_t(e->B)*e->L0*4);
        std::memcpy(e->mapped+e->sTgt,targets,size_t(e->B)*e->N*4);
        float* co=e->mapped+e->sCo;
        std::memcpy(co,coeffs,size_t(e->B)*Engine::kCoeffs*4);
        for (int b=0;b<e->B;++b) co[size_t(b)*Engine::kCoeffs+6]*=e->scale;
        e->run(e->acousticWaveformCommand,"acoustic waveform",VK_NULL_HANDLE,e->lazyStepTiming);
        std::memcpy(gradient,e->mapped+e->sG,size_t(e->count)*4);
        return 0;
    } catch (const std::exception& ex) { lastError=ex.what(); return -1; }
}
PUBLIC int vk_a2_mse(Engine* e, const float* weights, const float* inputs, const float* targets,
                      float factor, float* gradient) noexcept {
    return vk_a2_mse_masked(e, weights, inputs, targets, factor, e->B, gradient);
}
PUBLIC Engine* vk_a2_create_mse_ir(int device, int channels, int frames, int batch, float scale, int fastTanh, int taps) noexcept {
    try { lastError.clear(); return new Engine(channels, frames, batch, scale, device, fastTanh != 0,
                                               false, -300.f, 0, nullptr, 0, nullptr, taps); }
    catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
PUBLIC double vk_a2_mse_ms(Engine* e) noexcept { return e->timing(e->mseCommand); }

PUBLIC int vk_a2_backward(Engine* e, const float* error, float* result) noexcept {
    return backward(e, error, result, false);
}
// All windows have the same weight vector; return only their summed gradient.
PUBLIC int vk_a2_backward_sum(Engine* e, const float* error, float* result) noexcept {
    return backward(e, error, result, true);
}

// As vk_a2_create_on, for an engine that also runs whole training steps (vk_a2_step); NY must exceed 1024
PUBLIC Engine* vk_a2_create_step(int device, int channels, int frames, int batch, float scale, int fastTanh,
                                 float floorDbfs) noexcept {
    try { lastError.clear(); return new Engine(channels, frames, batch, scale, device, fastTanh != 0, true, floorDbfs); }
    catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}

// Opt-in: use only for complete streamed batches. The producer owns one slot,
 // the consumer the other; the normal compute fence makes each consumed slot reusable.
PUBLIC int vk_a2_disable_prefetch(Engine* e) noexcept {
    try {
        std::lock_guard<std::mutex> lock(e->context->queueMutex);
        CHECK(vkDeviceWaitIdle(e->dev));
        e->selectedUpload=-1;
        e->destroyUploads();
        return 0;
    } catch (const std::exception& ex) { lastError=ex.what(); return -1; }
}
PUBLIC int vk_a2_enable_prefetch(Engine* e) noexcept {
    try { return e->enablePrefetch() ? 1 : 0; }
    catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC int vk_a2_prefetch(Engine* e, int slot, const float* input, const float* target) noexcept {
    try { return e->enqueueUpload(slot, input, e->inputBytes(), target, e->targetBytes()) ? 1 : 0; }
    catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC int vk_a2_select_prefetch(Engine* e, int slot) noexcept {
    if (!e->uploadEnabled || slot < 0 || slot > 1 || !e->uploads[slot].pending || e->selectedUpload >= 0) return -1;
    e->selectedUpload = slot;
    return 0;
}

// vk_a2_forward, the loss gradient and vk_a2_backward_sum (one weight vector for all windows) in one submission. target: batch x frames. coeffs: batch x 8,
// per window: waveform error factor, pre-emphasised error factor, pre-emphasis, MRSTFT factor, RMS level factor
// (0: none), target level in dB, factor of the whole gradient, unused. result: count, the summed gradient.
static int stepImpl(Engine* e, const float* weights, const float* input, const float* target, const float* coeffs,
                    float* result, bool shared) noexcept {
    try {
        if (!e->hasStep || e->splitStep()) throw std::runtime_error("vk_a2_step needs a whole-batch step engine");
        if (shared && e->sharedStepCommand < 0) throw std::runtime_error("shared-weight step unavailable");
        std::memcpy(e->mapped + e->sW, weights, size_t(shared ? 1 : e->B) * e->count * 4);
        if (e->selectedUpload < 0) {
            std::memcpy(e->mapped + e->sIn, input, size_t(e->B) * e->L0 * 4);
            std::memcpy(e->mapped + e->sTgt, target, size_t(e->B) * e->N * 4);
        }
        e->prepareSpectra(target);
        float* co = e->mapped + e->sCo;
        std::memcpy(co, coeffs, size_t(e->B) * Engine::kCoeffs * 4);
        for (int b = 0; b < e->B; b++) co[size_t(b) * Engine::kCoeffs + 6] *= e->scale;  // head scale, as vk_a2_backward
        e->runStreamed(3, "step", e->lazyStepTiming, shared, shared ? e->sharedStepCommand : -1);
        std::memcpy(result, e->mapped + e->sG, size_t(e->count) * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC int vk_a2_step(Engine* e, const float* weights, const float* input, const float* target, const float* coeffs,
                      float* result) noexcept {
    return stepImpl(e, weights, input, target, coeffs, result, false);
}
// As vk_a2_step, but weights is ONE vector (count) shared by every window:
// uploaded once, read with W.stride=0. Numerically identical to replicating it.
PUBLIC int vk_a2_step_shared(Engine* e, const float* weights, const float* input, const float* target,
                             const float* coeffs, float* result) noexcept {
    return stepImpl(e, weights, input, target, coeffs, result, true);
}
PUBLIC int vk_a2_shared_weights(Engine* e) { return e->sharedStepCommand >= 0 ? 1 : 0; }
PUBLIC int vk_a2_dual_queue(Engine* e) { return e->dualQueue ? 1 : 0; }
// Two submissions for one share of a multi-device batch, with globally normalized MRSTFT.
PUBLIC Engine* vk_a2_create_split_step(int device, int channels, int frames, int batch, int total, float scale,
                                       int fastTanh, float floorDbfs) noexcept {
    try {
        lastError.clear();
        if (total <= batch) throw std::runtime_error("split step requires a larger whole batch");
        return new Engine(channels, frames, batch, scale, device, fastTanh != 0, true, floorDbfs, total);
    } catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
PUBLIC void vk_a2_step_partial_sizes(Engine* e, size_t* out) {
    for (int i = 0; i < 3; i++) out[i] = e->partialSize(e->res[i]);
}
static int stepPartialsImpl(Engine* e, const float* weights, const float* input, const float* target,
                            const float* coeffs, float* partials, bool shared) noexcept {
    try {
        if (!e->splitStep()) throw std::runtime_error("split step engine required");
        if (shared && e->sharedStepCommand < 0) throw std::runtime_error("shared-weight step unavailable");
        std::memcpy(e->mapped + e->sW, weights, size_t(shared ? 1 : e->B) * e->count * 4);
        if (e->selectedUpload < 0) {
            std::memcpy(e->mapped + e->sIn, input, size_t(e->B) * e->L0 * 4);
            std::memcpy(e->mapped + e->sTgt, target, size_t(e->B) * e->N * 4);
        }
        e->prepareSpectra(target);
        float* co = e->mapped + e->sCo;
        std::memcpy(co, coeffs, size_t(e->B) * Engine::kCoeffs * 4);
        for (int b = 0; b < e->B; b++) co[size_t(b) * Engine::kCoeffs + 6] *= e->scale;
        e->runStreamed(3, "step partials", e->lazyStepTiming, shared, shared ? e->sharedStepCommand : -1);
        std::memcpy(partials, e->mapped + e->sPart, size_t(e->B) * e->partialFloats() * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC int vk_a2_step_partials(Engine* e, const float* weights, const float* input, const float* target,
                              const float* coeffs, float* partials) noexcept {
    return stepPartialsImpl(e, weights, input, target, coeffs, partials, false);
}
PUBLIC int vk_a2_step_partials_shared(Engine* e, const float* weights, const float* input, const float* target,
                                     const float* coeffs, float* partials) noexcept {
    return stepPartialsImpl(e, weights, input, target, coeffs, partials, true);
}
static int stepFinishImpl(Engine* e, const float* whole, float* result, bool shared) noexcept {
    try {
        if (!e->splitStep()) throw std::runtime_error("split step engine required");
        if (shared && e->sharedSplitFinishCommand < 0) throw std::runtime_error("shared-weight step unavailable");
        std::memcpy(e->mapped + e->sAll, whole, size_t(e->total) * e->partialFloats() * 4);
        const int cmd = shared ? e->sharedSplitFinishCommand : 5;
        e->run(cmd, "step finish", VK_NULL_HANDLE, e->lazyStepTiming);
        if (shared) {
            if (e->lazyStepTiming && !e->profile) { e->timingPending[5]=1; e->timingAlias[5]=cmd; }
            else e->lastMs[5] = e->lastMs[cmd];
        }
        std::memcpy(result, e->mapped + e->sG, size_t(e->count) * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC int vk_a2_step_finish(Engine* e, const float* whole, float* result) noexcept {
    return stepFinishImpl(e, whole, result, false);
}
// Finish for a partials pass recorded with shared weights (backward reads W.stride=0).
PUBLIC int vk_a2_step_finish_shared(Engine* e, const float* whole, float* result) noexcept {
    return stepFinishImpl(e, whole, result, true);
}
PUBLIC double vk_a2_step_ms(Engine* e) {
    return e->hasStep ? e->timing(3) + (e->splitStep() ? e->timing(5) : 0.) : 0.;
}

// GPU time of the last forward and backward submissions, in ms
PUBLIC void vk_a2_gpu_ms(Engine* e, double* out) { out[0] = e->timing(0); out[1] = e->timing(1); }

PUBLIC Mrstft* vk_mrstft_create(int samples, int batch) noexcept {
    try { lastError.clear(); return new Mrstft(samples, batch); }
    catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
// A share of `batch` windows of a `total`-window batch on Vulkan device `device` (-1 as vk_mrstft_create);
// total == batch is the whole batch, as vk_mrstft_create.
PUBLIC Mrstft* vk_mrstft_create_on(int device, int samples, int batch, int total) noexcept {
    try { lastError.clear(); return new Mrstft(samples, batch, total, device); }
    catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
PUBLIC Mrstft* vk_mrstft_create_floor(int device, int samples, int batch, int total, float floorDbfs) noexcept {
    try { lastError.clear(); return new Mrstft(samples, batch, total, device, floorDbfs); }
    catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
// Partial sums per window and resolution: out[3] = floats per window of each resolution (layout of the partials below)
PUBLIC void vk_mrstft_partial_sizes(Mrstft* m, size_t* out) { for (int i = 0; i < 3; i++) out[i] = m->partialSize(m->res[i]); }
PUBLIC void vk_mrstft_destroy(Mrstft* m) { delete m; }

// pred, target, grad: batch x samples. grad = gradient of the mean MRSTFT loss of the batch.
PUBLIC int vk_mrstft_gradient(Mrstft* m, const float* pred, const float* target, float* grad) noexcept {
    try {
        std::memcpy(m->mapped + m->sPred, pred, size_t(m->B) * m->N * 4);
        std::memcpy(m->mapped + m->sTgt, target, size_t(m->B) * m->N * 4);
        m->prepareSpectra(target);
        m->run(0, "gradient");
        std::memcpy(grad, m->mapped + m->sGrad, size_t(m->B) * m->N * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC double vk_mrstft_gpu_ms(Mrstft* m) { return m->timing(0) + (m->split() ? m->timing(2) : 0); }

// Share of a split batch, step 1. pred, target: batch x samples. partials: per resolution, this device's windows in
// order (batch x vk_mrstft_partial_sizes[r] floats), resolutions one after the other.
PUBLIC int vk_mrstft_partials(Mrstft* m, const float* pred, const float* target, float* partials) noexcept {
    try {
        if (!m->split()) throw std::runtime_error("vk_mrstft_partials needs a share of a larger batch (vk_mrstft_create_on)");
        std::memcpy(m->mapped + m->sPred, pred, size_t(m->B) * m->N * 4);
        std::memcpy(m->mapped + m->sTgt, target, size_t(m->B) * m->N * 4);
        m->prepareSpectra(target);
        m->run(0, "partials");
        std::memcpy(partials, m->mapped + m->sPart, size_t(m->B) * m->partialFloats() * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}

// Step 2. all: the partials of every window of the whole batch, per resolution in window order (total x sizes[r]
// floats each), resolutions one after the other. grad: batch x samples, this device's windows of the gradient of
// the mean MRSTFT loss of the whole batch.
PUBLIC int vk_mrstft_finish(Mrstft* m, const float* all, float* grad) noexcept {
    try {
        if (!m->split()) throw std::runtime_error("vk_mrstft_finish needs a share of a larger batch (vk_mrstft_create_on)");
        std::memcpy(m->mapped + m->sAll, all, size_t(m->T) * m->partialFloats() * 4);
        m->run(2, "finish");
        std::memcpy(grad, m->mapped + m->sGrad, size_t(m->B) * m->N * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}

PUBLIC Hyper* vk_hyper_create(int device, int weights, int layers, const int* sizes, float slope,
                              const uint32_t* fwdTable, const uint32_t* bwdTable, const float* anchor) noexcept {
    try { lastError.clear(); return new Hyper(device, {weights, layers, sizes, slope, fwdTable, bwdTable, anchor}); }
    catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
PUBLIC Hyper* vk_film_create(int device, int weights, int layers, const int* sizes, float slope,
                             const uint32_t* fwdTable, const uint32_t* bwdTable, const float* anchor) noexcept {
    try { lastError.clear(); return new Hyper(device, {weights, layers, sizes, slope, fwdTable, bwdTable, anchor}, true); }
    catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
PUBLIC int vk_film_backward(Hyper* h, const float* gradient, float* base, float* params) noexcept {
    try {
        if (!h->film) throw std::runtime_error("FiLM conditioner required");
        std::memcpy(h->mapped + h->sG, gradient, size_t(h->h.count)*4);
        h->run(1, "FiLM backward");
        std::memcpy(base, h->mapped + h->sG, size_t(h->h.count)*4);
        std::memcpy(params, h->mapped + h->sGP, size_t(h->h.nParams)*4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
// One shared FiLM parameter/moment state, independent of how many
// acoustic widths or physical devices contributed to the gradient.
PUBLIC size_t vk_film_state_size(Hyper* h) noexcept {
    return h && h->film ? size_t(h->h.stateFloats()) : 0;
}
PUBLIC int vk_film_upload(Hyper* h,const float* state) noexcept {
    try {
        if (!h->film) throw std::runtime_error("FiLM required");
        std::memcpy(h->mapped+h->sState,state,size_t(h->h.stateFloats())*4);
        h->run(4,"FiLM optimizer upload");
        return 0;
    } catch (const std::exception& ex) { lastError=ex.what(); return -1; }
}
PUBLIC int vk_film_resident_forward(Hyper* h,const float* settings,const float* controls,float* weights) noexcept {
    try {
        if (!h->film) throw std::runtime_error("FiLM required");
        std::memcpy(h->mapped+h->sHp,settings,HyperPart::kSettings*4);
        std::memcpy(h->mapped+h->sCtl,controls,size_t(h->h.size[0])*4);
        h->run(6,"FiLM Adam and forward");
        std::memcpy(weights,h->mapped+h->sW,size_t(h->h.count)*4);
        return 0;
    } catch (const std::exception& ex) { lastError=ex.what(); return -1; }
}
PUBLIC int vk_film_resident_backward(Hyper* h,const float* gradient,double* squares) noexcept {
    try {
        if (!h->film) throw std::runtime_error("FiLM required");
        std::memcpy(h->mapped+h->sG,gradient,size_t(h->h.count)*4);
        h->run(5,"FiLM backward and norm");
        double sum=0;
        for(uint32_t i=0;i<h->h.normFloats();++i) sum+=h->mapped[h->sSums+i];
        *squares=sum;
        return 0;
    } catch (const std::exception& ex) { lastError=ex.what(); return -1; }
}
PUBLIC int vk_film_flush(Hyper* h,const float* settings,float* state) noexcept {
    try {
        if (!h->film) throw std::runtime_error("FiLM required");
        std::memcpy(h->mapped+h->sHp,settings,HyperPart::kSettings*4);
        h->run(7,"FiLM optimizer flush");
        std::memcpy(state,h->mapped+h->sState,size_t(h->h.stateFloats())*4);
        return 0;
    } catch (const std::exception& ex) { lastError=ex.what(); return -1; }
}
PUBLIC int vk_hyper_dense_physical(Hyper* h) { return h->physicalGPU; }
PUBLIC int vk_hyper_dense_mode(Hyper* h) { return h->h.denseMode.size()==1 ? h->h.denseMode[0] : -1; }
PUBLIC void vk_hyper_save_dense(Hyper* h) {
    if (h->physicalGPU && h->h.denseMode.size()==1)
        saveTune("dense-v1",h->h.denseKey(*h,0),std::array<int,1>{h->h.denseMode[0]});
}
PUBLIC void vk_hyper_destroy(Hyper* h) { delete h; }
PUBLIC int vk_hyper_set(Hyper* h, const float* params, const float* base) noexcept {
    try { h->set(params, base); return 0; }
    catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC int vk_hyper_forward(Hyper* h, const float* controls, float* weights) noexcept {
    try {
        std::memcpy(h->mapped + h->sCtl, controls, size_t(h->h.size[0]) * 4);
        h->run(0, "forward");
        std::memcpy(weights, h->mapped + h->sW, size_t(h->h.count) * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
// gradient: d loss / d weights; params: gradient of the parameter block (the base gradient is `gradient` itself)
PUBLIC int vk_hyper_backward(Hyper* h, const float* gradient, float* params) noexcept {
    try {
        std::memcpy(h->mapped + h->sG, gradient, size_t(h->h.count) * 4);
        h->run(1, "backward");
        std::memcpy(params, h->mapped + h->sGP, size_t(h->h.nParams) * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC void vk_hyper_gpu_ms(Hyper* h, double* out) { out[0] = h->lastMs[0]; out[1] = h->lastMs[1]; }

// A training-step engine with its conditioner (and the conditioner's Adam) on the device
PUBLIC Engine* vk_a2_create_hyper(int device, int channels, int frames, int batch, float scale, int fastTanh,
                                  float floorDbfs, int weights, int layers, const int* sizes, float slope,
                                  const uint32_t* fwdTable, const uint32_t* bwdTable, const float* anchor,
                                  uint64_t dataSamples) noexcept {
    try {
        lastError.clear();
        const HyperSpec spec{weights, layers, sizes, slope, fwdTable, bwdTable, anchor};
        return new Engine(channels, frames, batch, scale, device, fastTanh != 0, true, floorDbfs, 0, &spec, dataSamples);
    } catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
PUBLIC Engine* vk_a2_create_split_hyper(int device, int channels, int frames, int batch, int total, float scale,
                                        int fastTanh, float floorDbfs, int weights, int layers, const int* sizes,
                                        float slope, const uint32_t* fwdTable, const uint32_t* bwdTable,
                                        const float* anchor, uint64_t dataSamples) noexcept {
    try {
        lastError.clear();
        if (total <= batch) throw std::runtime_error("split conditioner needs larger whole batch");
        const HyperSpec spec{weights, layers, sizes, slope, fwdTable, bwdTable, anchor};
        return new Engine(channels, frames, batch, scale, device, fastTanh != 0, true, floorDbfs, total, &spec, dataSamples);
    } catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
// state: base, parameters, base moments m and v, parameter moments m and v (vk_a2_hyper_state_size floats)
PUBLIC size_t vk_a2_hyper_state_size(Engine* e) { return e->hyper ? size_t(e->hyper->stateFloats()) : 0; }
PUBLIC int vk_a2_hyper_upload(Engine* e, const float* state) noexcept {
    try {
        e->waitPending();
        if (!e->hyper) throw std::runtime_error("engine without a conditioner");
        std::memcpy(e->mapped + e->sState, state, size_t(e->hyper->stateFloats()) * 4);
        e->run(5, "upload-state");
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
// The pending Adam update (settings[0] != 0), then the state back to the host
PUBLIC int vk_a2_hyper_flush(Engine* e, const float* settings, float* state) noexcept {
    try {
        e->waitPending();
        if (!e->hyper) throw std::runtime_error("engine without a conditioner");
        std::memcpy(e->mapped + e->sHp, settings, HyperPart::kSettings * 4);
        e->run(7, "flush");
        std::memcpy(state, e->mapped + e->sState, size_t(e->hyper->stateFloats()) * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
// As vk_a2_step, with the knob positions in place of the weights. squares: the squared gradient norm of this width.
PUBLIC int vk_a2_hyper_step(Engine* e, const float* settings, const float* controls, const float* input,
                            const float* target, const float* coeffs, double* squares) noexcept {
    try {
        e->waitPending();
        if (!e->hyper) throw std::runtime_error("engine without a conditioner");
        std::memcpy(e->mapped + e->sHp, settings, HyperPart::kSettings * 4);
        std::memcpy(e->mapped + e->sCtl, controls, size_t(e->hyper->size[0]) * 4);
        if (e->selectedUpload < 0) {
            std::memcpy(e->mapped + e->sIn, input, size_t(e->B) * e->L0 * 4);
            std::memcpy(e->mapped + e->sTgt, target, size_t(e->B) * e->N * 4);
        }
        e->prepareLossSpectra(target);
        float* co = e->mapped + e->sCo;
        std::memcpy(co, coeffs, size_t(e->lossBatch()) * Engine::kCoeffs * 4);
        for (int b = 0; b < e->lossBatch(); b++) co[size_t(b) * Engine::kCoeffs + 6] *= e->scale;
        e->runStreamed(6, "hyper-step");
        double sum = 0;
        for (uint32_t i = 0; i < e->hyper->normFloats(); i++) sum += e->mapped[e->sSums + i];
        *squares = sum;
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}

PUBLIC int vk_a2_residual_enabled(Engine* e) noexcept { return e->residualEnabled(); }
PUBLIC int vk_mrstft_residual_enabled(Mrstft* e) noexcept { return e->residualEnabled(); }
PUBLIC void vk_mrstft_cache_counters(Mrstft* e, uint64_t* out) noexcept {
    out[0] = e->targetGpuHits; out[1] = e->targetGpuMisses;
    out[2] = e->targetHostHits.load(); out[3] = e->targetHostMisses.load();
}
// A resident target is passed as float32 after the same fp16 rounding as gather.comp.
PUBLIC int vk_a2_prepare_resident_spectra(Engine* e, const float* target) noexcept {
    try {
        e->waitPending();
        e->residentSpectraPrepared = false;
        e->prepareLossSpectra(target);
        e->residentSpectraPrepared = true;
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
// starts contains one target offset per original loss row (also for joined windows).
PUBLIC int vk_a2_prepare_resident_spectra_cached(Engine* e,const uint32_t* starts,uint32_t count) noexcept {
    try {
        e->waitPending();
        if(!e->audioStorage || count!=e->lossBatch()) throw std::runtime_error("invalid target offsets");
        for(uint32_t i=0;i<count;i++) if(uint64_t(starts[i])+e->lossFrames()>e->audioStorage->uploaded)
            throw std::runtime_error("target offset outside uploaded audio");
        Engine::LossBatchScope scope(*e);
        e->residentSpectraPrepared=e->prepareCachedResident(starts);
        return e->residentSpectraPrepared ? 1 : 0;
    } catch(const std::exception& ex) { lastError=ex.what();return -1; }
}
PUBLIC int vk_a2_prepare_resident_spectra_indexed(Engine* e,const float* target,const uint32_t* starts,uint32_t count) noexcept {
    try {
        e->waitPending();
        if(!e->audioStorage || count!=e->lossBatch()) throw std::runtime_error("invalid target offsets");
        for(uint32_t i=0;i<count;i++) if(uint64_t(starts[i])+e->lossFrames()>e->audioStorage->uploaded)
            throw std::runtime_error("target offset outside uploaded audio");
        Engine::LossBatchScope scope(*e);
        e->residentSpectraPrepared=false;
        e->prepareSpectra(target,starts);
        e->residentSpectraPrepared=true;
        return 0;
    } catch(const std::exception& ex) { lastError=ex.what();return -1; }
}
PUBLIC int vk_a2_set_data(Engine* e, const uint16_t* values, uint64_t samples) noexcept {
    try { e->setData(values, samples); return 0; }
    catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC int vk_a2_set_data_f32(Engine* e, const float* values, uint64_t samples) noexcept {
    try { e->setData(values, samples, true); return 0; }
    catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC uint64_t vk_a2_audio_budget(Engine* e) noexcept {
    try { return e->audioBudget(); }
    catch (const std::exception&) { return 0; }
}
PUBLIC uint64_t vk_a2_audio_range(Engine* e) noexcept { return e->limits.maxStorageBufferRange; }
PUBLIC uint64_t vk_a2_engine_bytes(Engine* e) noexcept {
    return (e->arenaFloats + e->stagingFloats)*4;
}
// As vk_a2_hyper_step with the windows taken from the data on the device. offsets: batch x 2, the first sample of
// each window's input and of its target.
PUBLIC int vk_a2_hyper_step_data(Engine* e, const float* settings, const float* controls, const uint32_t* offsets,
                                 const float* coeffs, double* squares) noexcept {
    try {
        e->waitPending();
        if (!e->hyper || !e->dataSamples) throw std::runtime_error("engine without training data");
        for (int b = 0; b < e->B; b++)
            if (uint64_t(offsets[2 * b]) + e->L0 > e->dataSamples || uint64_t(offsets[2 * b + 1]) + e->N > e->dataSamples)
                throw std::runtime_error("window outside the training data");
        std::memcpy(e->mapped + e->sHp, settings, HyperPart::kSettings * 4);
        std::memcpy(e->mapped + e->sCtl, controls, size_t(e->hyper->size[0]) * 4);
        std::memcpy(e->mapped + e->sOffs, offsets, size_t(e->B) * 8);
        e->prepareResidentLossSpectra();
        float* co = e->mapped + e->sCo;
        std::memcpy(co, coeffs, size_t(e->lossBatch()) * Engine::kCoeffs * 4);
        for (int b = 0; b < e->lossBatch(); b++) co[size_t(b) * Engine::kCoeffs + 6] *= e->scale;
        if (!squares && (e->profile || e->splitStep())) throw std::runtime_error("async resident step requires an unprofiled whole batch");
        e->run(8, "hyper-step",VK_NULL_HANDLE,e->lazyTiming && !e->splitStep(),!squares);
        if (!squares) return 0;
        double sum = 0;
        for (uint32_t i = 0; i < e->hyper->normFloats(); i++) sum += e->mapped[e->sSums + i];
        *squares = sum;
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}

// Split hyper: first submission gathers local spectral partials; second uses the whole batch's normalization.
// Third receives the sum of all local A2 gradients, computes the conditioner gradient and its norm.
PUBLIC int vk_a2_hyper_partials(Engine* e, const float* settings, const float* controls, const float* input,
                                const float* target, const uint32_t* offsets, const float* coeffs,
                                float* partials) noexcept {
    try {
        e->waitPending();
        if (!e->hyper || !e->splitStep()) throw std::runtime_error("split conditioner required");
        std::memcpy(e->mapped + e->sHp, settings, HyperPart::kSettings * 4);
        std::memcpy(e->mapped + e->sCtl, controls, size_t(e->hyper->size[0]) * 4);
        if (offsets) {
            if (!e->dataSamples) throw std::runtime_error("no resident audio");
            for (int b = 0; b < e->B; b++)
                if (uint64_t(offsets[2 * b]) + e->L0 > e->dataSamples ||
                    uint64_t(offsets[2 * b + 1]) + e->N > e->dataSamples)
                    throw std::runtime_error("window outside the training data");
            std::memcpy(e->mapped + e->sOffs, offsets, size_t(e->B) * 8);
            e->prepareResidentLossSpectra();
        } else {
            if (!input || !target) throw std::runtime_error("missing batch audio");
            if (e->selectedUpload < 0) {
                std::memcpy(e->mapped + e->sIn, input, size_t(e->B) * e->L0 * 4);
                std::memcpy(e->mapped + e->sTgt, target, size_t(e->B) * e->N * 4);
            }
            e->prepareLossSpectra(target);
        }
        float* co = e->mapped + e->sCo;
        std::memcpy(co, coeffs, size_t(e->lossBatch()) * Engine::kCoeffs * 4);
        for (int b = 0; b < e->lossBatch(); b++) co[size_t(b) * Engine::kCoeffs + 6] *= e->scale;
        if (offsets) e->run(8, "hyper partials");
        else e->runStreamed(6, "hyper partials");
        std::memcpy(partials, e->mapped + e->sPart, size_t(e->lossBatch()) * e->partialFloats() * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
// A waveform-only HyperA2 step. No FFT, target spectrum cache, or spectral
// synchronization, including on split batches. The split path uses hyper_global
// after the host sums the local weight gradients.
PUBLIC int vk_a2_hyper_waveform(Engine* e, const float* settings, const float* controls,
                                const float* input, const float* target, const uint32_t* offsets,
                                const float* coeffs, float* gradient, double* squares) noexcept {
    try {
        e->waitPending();
        if (!e->hyper || e->selectedUpload >= 0) throw std::runtime_error("invalid waveform-only hyper step");
        for (int b = 0; b < e->lossBatch(); b++) {
            if (coeffs[size_t(b) * Engine::kCoeffs + 3] != 0.f)
                throw std::runtime_error("waveform-only step requires zero spectral weight");
        }
        std::memcpy(e->mapped + e->sHp, settings, HyperPart::kSettings * 4);
        std::memcpy(e->mapped + e->sCtl, controls, size_t(e->hyper->size[0]) * 4);
        if (offsets) {
            if (!e->dataSamples) throw std::runtime_error("no resident audio");
            for (int b = 0; b < e->B; b++)
                if (uint64_t(offsets[2 * b]) + e->L0 > e->dataSamples ||
                    uint64_t(offsets[2 * b + 1]) + e->N > e->dataSamples)
                    throw std::runtime_error("window outside the training data");
            std::memcpy(e->mapped + e->sOffs, offsets, size_t(e->B) * 8);
        } else {
            if (!input || !target) throw std::runtime_error("missing batch audio");
            std::memcpy(e->mapped + e->sIn, input, size_t(e->B) * e->L0 * 4);
            std::memcpy(e->mapped + e->sTgt, target, size_t(e->B) * e->N * 4);
        }
        float* co = e->mapped + e->sCo;
        std::memcpy(co, coeffs, size_t(e->lossBatch()) * Engine::kCoeffs * 4);
        for (int b = 0; b < e->lossBatch(); b++) co[size_t(b) * Engine::kCoeffs + 6] *= e->scale;
        if (!squares && (e->profile || e->splitStep() || !offsets)) throw std::runtime_error("async waveform step requires an unprofiled resident whole batch");
        e->run(offsets ? e->waveformDataCommand : e->waveformCommand, "hyper waveform",VK_NULL_HANDLE,offsets && e->lazyTiming && !e->splitStep(),!squares);
        if (!squares) return 0;
        if (e->splitStep()) {
            std::memcpy(gradient, e->mapped + e->sG, size_t(e->count) * 4);
        } else {
            double sum = 0;
            for (uint32_t i = 0; i < e->hyper->normFloats(); i++) sum += e->mapped[e->sSums + i];
            *squares = sum;
        }
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC double vk_a2_hyper_waveform_ms(Engine* e, int fromData) noexcept {
    return e->timing(fromData ? e->waveformDataCommand : e->waveformCommand) +
           (e->splitStep() ? e->lastMs[11] : 0.);
}
PUBLIC int vk_a2_hyper_finish(Engine* e, const float* whole, float* gradient) noexcept {
    try {
        e->waitPending();
        if (!e->hyper || !e->splitStep()) throw std::runtime_error("split conditioner required");
        std::memcpy(e->mapped + e->sAll, whole, size_t(e->lossTotal()) * e->partialFloats() * 4);
        e->run(10, "hyper finish");
        std::memcpy(gradient, e->mapped + e->sG, size_t(e->count) * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC int vk_a2_hyper_global(Engine* e, const float* gradient, double* squares) noexcept {
    try {
        e->waitPending();
        if (!e->hyper || !e->splitStep()) throw std::runtime_error("split conditioner required");
        std::memcpy(e->mapped + e->sG, gradient, size_t(e->count) * 4);
        e->run(11, "hyper global");
        double sum = 0;
        for (uint32_t i = 0; i < e->hyper->normFloats(); i++) sum += e->mapped[e->sSums + i];
        *squares = sum;
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}

PUBLIC Engine* vk_a2_create_resident_step(int device, int channels, int frames, int batch, int total,
                                          float scale, int fastTanh, float floorDbfs, uint64_t samples) noexcept {
    try {
        lastError.clear();
        if (!samples) throw std::runtime_error("missing training audio");
        return new Engine(channels, frames, batch, scale, device, fastTanh != 0, true, floorDbfs, total, nullptr, samples);
    } catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
// For a whole batch return a summed gradient; for a share return MRSTFT partials.
static int residentStepImpl(Engine* e, const float* weights, const uint32_t* offsets,
                            const float* coeffs, float* result, bool shared) noexcept {
    try {
        if (!e->dataSamples || e->hyper) throw std::runtime_error("resident audio step engine required");
        if (shared && e->sharedResidentCommand < 0) throw std::runtime_error("shared-weight step unavailable");
        for (int b = 0; b < e->B; b++)
            if (uint64_t(offsets[2 * b]) + e->L0 > e->dataSamples ||
                uint64_t(offsets[2 * b + 1]) + e->N > e->dataSamples)
                throw std::runtime_error("window outside the training data");
        std::memcpy(e->mapped + e->sW, weights, size_t(shared ? 1 : e->B) * e->count * 4);
        std::memcpy(e->mapped + e->sOffs, offsets, size_t(e->B) * 8);
        e->prepareResidentSpectra();
        float* co = e->mapped + e->sCo;
        std::memcpy(co, coeffs, size_t(e->B) * Engine::kCoeffs * 4);
        for (int b = 0; b < e->B; b++) co[size_t(b) * Engine::kCoeffs + 6] *= e->scale;
        const int cmd = shared ? e->sharedResidentCommand : 6;
        e->run(cmd, "resident audio step", VK_NULL_HANDLE, e->lazyStepTiming);
        if (e->lazyStepTiming && !e->profile) { e->timingPending[3]=1; e->timingAlias[3]=cmd; }
        else e->lastMs[3] = e->lastMs[cmd];
        if (e->splitStep()) {
            std::memcpy(result, e->mapped + e->sPart, size_t(e->B) * e->partialFloats() * 4);
        } else {
            std::memcpy(result, e->mapped + e->sG, size_t(e->count) * 4);
        }
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC int vk_a2_resident_step(Engine* e, const float* weights, const uint32_t* offsets,
                               const float* coeffs, float* result) noexcept {
    return residentStepImpl(e, weights, offsets, coeffs, result, false);
}
// As vk_a2_resident_step, but weights is ONE vector (count) shared by every window.
PUBLIC int vk_a2_resident_step_shared(Engine* e, const float* weights, const uint32_t* offsets,
                                      const float* coeffs, float* result) noexcept {
    return residentStepImpl(e, weights, offsets, coeffs, result, true);
}

PUBLIC double vk_a2_hyper_training_ms(Engine* e, int fromData) noexcept {
    if (!e->hyper) return 0.;
    return e->timing(fromData ? 8 : 6) +
           (e->splitStep() ? e->lastMs[10] + e->lastMs[11] : 0.);
}

PUBLIC Engine* vk_a2_create_shared_resident_step(Engine* peer, int device, int channels, int frames, int batch,
                                                 int total, float scale, int fastTanh, float floorDbfs,
                                                 uint64_t samples) noexcept {
    try {
        lastError.clear();
        if (!peer || !samples) throw std::runtime_error("shared resident audio owner required");
        return new Engine(channels, frames, batch, scale, device, fastTanh != 0, true, floorDbfs, total, nullptr, samples, peer);
    } catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
PUBLIC Engine* vk_a2_create_shared_hyper(Engine* peer, int device, int channels, int frames, int batch, int total,
                                         float scale, int fastTanh, float floorDbfs, int weights, int layers,
                                         const int* sizes, float slope, const uint32_t* fwdTable,
                                         const uint32_t* bwdTable, const float* anchor, uint64_t samples) noexcept {
    try {
        lastError.clear();
        if (!peer || !samples) throw std::runtime_error("shared resident audio owner required");
        const HyperSpec spec{weights, layers, sizes, slope, fwdTable, bwdTable, anchor};
        return new Engine(channels, frames, batch, scale, device, fastTanh != 0, true, floorDbfs, total, &spec, samples, peer);
    } catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
PUBLIC Engine* vk_a2_create_joined_hyper(Engine* peer, int device, int channels, int frames, int batch, int total,
                                         float scale, int fastTanh, float floorDbfs, int weights, int layers,
                                         const int* sizes, float slope, const uint32_t* fwdTable,
                                         const uint32_t* bwdTable, const float* anchor, uint64_t samples) noexcept {
    try {
        lastError.clear();
        if (!peer || !samples) throw std::runtime_error("shared resident audio owner required");
        const HyperSpec spec{weights, layers, sizes, slope, fwdTable, bwdTable, anchor};
        if (peer->lossSegments != 1 || frames <= 0 || frames % peer->N)
            throw std::runtime_error("invalid joined arena shape");
        const int segments=frames/peer->N;
        if (segments<2 || segments>4 || batch*segments != peer->B || total*segments != peer->total)
            throw std::runtime_error("invalid joined batch shape");
        return new Engine(channels, frames, batch, scale, device, fastTanh != 0, true, floorDbfs, total, &spec, samples, peer, 0, segments);
    } catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
// A mixed batch uses separate acoustic rectangles for groups of 1–4 windows.
 // All replicas normalize over the original whole loss batch, not padded rows.
PUBLIC Engine* vk_a2_create_grouped_hyper(Engine* peer, int device, int channels, int frames, int batch, int wholeRows,
                                         float scale, int fastTanh, float floorDbfs, int weights, int layers,
                                         const int* sizes, float slope, const uint32_t* fwdTable,
                                         const uint32_t* bwdTable, const float* anchor, uint64_t samples) noexcept {
    try {
        lastError.clear();
        if (!peer || !samples || peer->lossSegments!=1 || frames<=0 || frames%peer->N ||
            wholeRows<=0 || uint32_t(wholeRows)!=peer->lossTotal())
            throw std::runtime_error("invalid mixed resident owner");
        int segments=frames/peer->N;
        if (segments<1 || segments>4 || batch<1 || uint64_t(batch)*segments>=uint32_t(wholeRows))
            throw std::runtime_error("invalid mixed resident shape");
        const HyperSpec spec{weights, layers, sizes, slope, fwdTable, bwdTable, anchor};
        return new Engine(channels,frames,batch,scale,device,fastTanh!=0,true,floorDbfs,
                          (wholeRows+segments-1)/segments,&spec,samples,peer,0,segments,wholeRows);
    } catch (const std::exception& ex) { lastError=ex.what(); return nullptr; }
}
PUBLIC int vk_a2_hyper_wait(Engine* e) noexcept {
    try { e->waitPending(); return 0; }
    catch (const std::exception& ex) { lastError=ex.what(); return -1; }
}
// Diagnostic only: read the actual reduced base and conditioner gradients.
PUBLIC int vk_a2_hyper_read_gradient(Engine* e,float* out) noexcept {
    try {
        e->waitPending();
        if(!e->hyper) throw std::runtime_error("conditioner required");
        auto& h=*e->hyper;
        e->begin(e->stateCopyCommand);
        e->barrier();
        e->copy(e->G.base,e->sState,h.count,false);
        e->copy(h.gP.base,e->sState+h.count,h.nParams,false);
        e->end();
        e->run(e->stateCopyCommand,"calibration gradient read");
        std::memcpy(out,e->mapped+e->sState,size_t(h.count+h.nParams)*4);
        return 0;
    } catch (const std::exception& ex) { lastError=ex.what(); return -1; }
}
PUBLIC int vk_a2_hyper_copy_state(Engine* dst, Engine* src) noexcept {
    try { dst->copyHyperStateFrom(*src); return 0; }
    catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}
PUBLIC int vk_a2_shares_audio(Engine* a, Engine* b) noexcept {
    return a && b && a->audioStorage && a->audioStorage == b->audioStorage;
}



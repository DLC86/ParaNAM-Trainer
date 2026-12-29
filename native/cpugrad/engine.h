// SPDX-License-Identifier: GPL-3.0-only
// ParaNAM cpugrad/gpugrad backend: C ABI.
//
// One library covering static and parametric (HyperA2 / FiLM) A2 training on
// the CPU (cpugrad graph) and on a Vulkan GPU (gpugrad graph), for every
// advanced training option family ParaNAM exposes. Where gpugrad has no
// kernel for an option (per-window weights/coefficients, RMS level loss,
// trainable IR), the engine composes the missing piece from gpugrad's split
// MR-STFT norms, elementwise kernels and host code instead of refusing it;
// see engine.cpp for the exact paths and their costs.
//
// Conventions used throughout:
//  - Weights are flat float32 in .nam order, excluding head_scale (Lite
//    C=3: 1870, Full C=8: 12145). With a trainable IR of T taps the IR tail
//    (T-1 values, first tap fixed at 1) is appended after the A2 weights.
//  - A window's input is frames + PNAM_RECEPTIVE_FIELD (+ T-1 with IR)
//    samples; its output/target is frames samples.
//  - Loss coefficients are (batch, 8) float32, the vk_a2_step layout:
//      [0] waveform error factor      dOut += c0 * (pred - target)
//      [1] pre-emphasised error factor (dual-file ESR)
//      [2] pre-emphasis coefficient
//      [3] MR-STFT weight (spectral convergence + log magnitude, mean over
//          the batch and the 3 resolutions; 0 disables the spectral term)
//      [4] RMS level factor (dual_file_esr_level; 0 disables)
//      [5] target level in dB (10*log10(mean(target^2) + 1e-14))
//      [6] factor of the whole gradient (multiplies [0], [1], [3], [4])
//      [7] unused, must be finite
//    pnam_waveform_coefficients() builds [0,1,2,4,5] from the loss settings
//    exactly as paranam/fast_cpu_loss.py does; the caller fills [3] and [6].
//  - Status returns: 0 ok, PNAM_ERR (-1) failure (see pnam_last_error()),
//    PNAM_ERR_NONFINITE (-2) gradient/output was non-finite while the
//    non-finite check was enabled (the gradient is still written),
//    PNAM_ERR_INVALID (-3) invalid argument. Nothing fails silently.
//  - Handles are not thread-safe; use one handle per thread (the legacy CPU
//    kernels and spectral states are built for that, as in fast_cpu).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define PNAM_PUBLIC __declspec(dllexport)
#else
#define PNAM_PUBLIC __attribute__((visibility("default")))
#endif

#define PNAM_RECEPTIVE_FIELD 6346
#define PNAM_COEFFS 8
#define PNAM_OK 0
#define PNAM_ERR (-1)
#define PNAM_ERR_NONFINITE (-2)
#define PNAM_ERR_INVALID (-3)

// Activation of the A2 layers.
enum { PNAM_ACT_LEAKY_RELU = 0, PNAM_ACT_FAST_TANH = 1 };
// Waveform loss modes (paranam/fast_cpu_loss.py waveform_loss).
enum {
    PNAM_LOSS_MSE = 0,
    PNAM_LOSS_SEGMENT_ESR = 1,
    PNAM_LOSS_DUAL_FILE_ESR = 2,
    PNAM_LOSS_DUAL_FILE_ESR_LEVEL = 3
};

// "paranam-cpugrad 1" plus the backend build flavour. Never NULL.
PNAM_PUBLIC const char* pnam_cpugrad_version(void);
// Thread-local message for the last failing call on this thread ("" if none).
PNAM_PUBLIC const char* pnam_last_error(void);
// Bitmask of compiled-in capabilities: 1 CPU graph, 2 GPU (gpugrad),
// 4 per-window GPU path, 8 conditioner, 16 trainable IR, 32 direct GPU MR-STFT,
// 64 residual GPU MR-STFT.
PNAM_PUBLIC uint32_t pnam_capabilities(void);
// 1 when this build links gpugrad (Vulkan GPU backend), 0 for a CPU-only
// build (PNAM_CPUGRAD_NO_GPU). The Kaggle/Colab cloud probe uses it to
// refuse a CPU-only DSO for a GPU job; equivalent to capabilities bit 2.
PNAM_PUBLIC int pnam_cpugrad_has_gpu(void);

// ---------------------------------------------------------------------------
// Legacy CPU ABI: same symbols and semantics as native/fast_cpu/engine.cpp
// (plus adam.cpp), but the A2 runs on the cpugrad pnam graph. Existing
// Python (fast_cpu_model.Kernel / Spectral / SpectralCache) can load this
// library unchanged.
// ---------------------------------------------------------------------------
typedef struct PnamA2Kernel PnamA2Kernel;
typedef struct PnamSpectral PnamSpectral;
typedef struct PnamSpectralCache PnamSpectralCache;

// channels 3 (Lite), 8 (Full) or 16 (experimental forward/backward only).
PNAM_PUBLIC PnamA2Kernel* a2_create(int channels, int frames, float scale);
PNAM_PUBLIC PnamA2Kernel* a2_create_activation(int channels, int frames, float scale, int fastTanh);
// Extended: activation PNAM_ACT_*, trainable IR taps (0 or 2..8192; frames is
// then the post-IR output length and the weight vector gains taps-1 tail
// values), deterministic (fixed summation order; the CPU graph already is,
// this also disables any future parallel path inside the handle).
PNAM_PUBLIC PnamA2Kernel* pnam_a2_create_ex(int channels, int frames, float scale,
                                            int activation, int ir_taps, int deterministic);
PNAM_PUBLIC void a2_destroy(PnamA2Kernel* k);
// Weight count including the IR tail when present.
PNAM_PUBLIC size_t a2_count(PnamA2Kernel* k);
PNAM_PUBLIC int a2_forward(PnamA2Kernel* k, const float* weights, const float* input, float* output);
PNAM_PUBLIC int a2_backward(PnamA2Kernel* k, const float* error, float* result);
// factor multiplies (pred - target) into the output gradient.
PNAM_PUBLIC int a2_mse(PnamA2Kernel* k, const float* weights, const float* input,
                       const float* target, float factor, float* gradient);

// Whole-batch CPU step with the full loss (waveform + level + MR-STFT):
// weights is (batch, count) per-window (parametric) or, when shared != 0, one
// (count) vector. inputs (batch, frames+6346+ir_tail), targets (batch,
// frames), coeffs (batch, 8). gradient_summed (count) and/or
// gradient_per_window (batch, count); either may be NULL, not both.
// mrstft_floor_dbfs -300 disables the floor; mrstft_residual selects the
// residual-FFT formulation; mrstft_spectral_convergence=0 drops the
// spectral-convergence term (log-magnitude MR-STFT only).
// check_nonfinite returns PNAM_ERR_NONFINITE.
// stats (nullable, 4 doubles): waveform MSE mean, MR-STFT loss mean
// (SC + log magnitude, unweighted), gradient squared norm (summed vector),
// non-finite count in the summed gradient.
PNAM_PUBLIC int pnam_a2_step_batch(PnamA2Kernel* k, const float* weights, int shared,
                                   const float* inputs, const float* targets,
                                   const float* coeffs, int batch,
                                   float mrstft_floor_dbfs, int mrstft_residual,
                                   int mrstft_spectral_convergence,
                                   int check_nonfinite,
                                   float* gradient_summed, float* gradient_per_window,
                                   double* stats);

// One window's MR-STFT state (batch norms are combined by the caller, as in
// fast_cpu). fast selects the float32 FFT path instead of double precision.
PNAM_PUBLIC PnamSpectral* mrstft_create(int samples, int fast);
PNAM_PUBLIC PnamSpectral* mrstft_create_floor(int samples, int fast, float floorDbfs);
PNAM_PUBLIC void mrstft_destroy(PnamSpectral* s);
PNAM_PUBLIC int mrstft_enable_residual(PnamSpectral* s);
PNAM_PUBLIC PnamSpectralCache* mrstft_cache_create(size_t budget);
PNAM_PUBLIC void mrstft_cache_destroy(PnamSpectralCache* cache);
PNAM_PUBLIC void mrstft_set_cache(PnamSpectral* s, PnamSpectralCache* cache);
PNAM_PUBLIC void mrstft_cache_stats(PnamSpectralCache* cache, size_t* out /*[4]*/);
// sums: error and target energy per resolution (6 doubles), resolutions in
// fast_cpu order (1024/120/600, 2048/240/1200, 512/50/240).
PNAM_PUBLIC int mrstft_forward(PnamSpectral* s, const float* pred, const float* target, double* sums);
// norms: batch error/target norms per resolution (6 doubles); sizes: batch
// element count per resolution (3 doubles). Adds the unaveraged (over
// resolutions) gradient into grad.
PNAM_PUBLIC int mrstft_backward(PnamSpectral* s, const double* norms, const double* sizes, float* grad);
PNAM_PUBLIC int mrstft_count(PnamSpectral* s, int resolution);

// Adam/AdamW update, bit-identical to native/fast_cpu/adam.cpp.
PNAM_PUBLIC int pnam_adam_eigen(float* const* weights, const float* const* grads,
        float* const* moments, float* const* variances, const size_t* sizes,
        const double* rates, size_t groups, size_t step, double decay, double clip);
PNAM_PUBLIC void adam_update(float* w, const float* g, float* m, float* v, size_t n,
                             double scale, int wide, int mode, float decay, float shrink,
                             float step_size, float bias2);
// Gradient clipping + non-finite check helpers: squared norm (double,
// fixed order) and the clip scale min(1, clip / (norm + 1e-6)) style factor
// the caller passes to adam_update; nonfinite_count may be NULL.
PNAM_PUBLIC double pnam_grad_norm_sq(const float* g, size_t n, size_t* nonfinite_count);
PNAM_PUBLIC double pnam_clip_scale(double norm_sq, double clip_val);

// ---------------------------------------------------------------------------
// Loss coefficients and capture scales (paranam/fast_cpu_loss.py semantics).
// ---------------------------------------------------------------------------
typedef struct {
    int mode;                    // PNAM_LOSS_*
    double dual_raw_weight;      // dual modes
    double dual_pre_emphasis;    // dual modes
    double segment_esr_min_rms_db;
    double rms_level_weight;     // level mode
    double waveform_scale;       // capture_loss_scales()[0] * reduction etc.
    double dual_waveform_scale;  // waveform_loss_scale setting (dual modes; 1 = default)
    double rms_level_min_rms_dbfs;  // level eligibility floor (e.g. -58)
} PnamLossSettings;

// Fills coeffs (batch, 8): [0,1,2,4,5] from the settings, [3]=0, [6]=1,
// [7]=0. energies (nullable, batch*2 doubles: raw and pre-emphasised target
// mean power per window, already file-floored) is required for dual modes;
// synthetic (nullable, batch bytes) forces plain MSE for those windows.
PNAM_PUBLIC int pnam_waveform_coefficients(const float* targets, int batch, int frames,
                                           const PnamLossSettings* settings,
                                           const double* energies,
                                           const uint8_t* synthetic, float* coeffs);
// capture_loss_scales(): RMS normalisation + SNR reliability weighting.
// noise_power < 0 means unavailable. out[0] waveform scale, out[1] spectral.
PNAM_PUBLIC int pnam_capture_loss_scales(const float* target, int frames,
                                         int rms_normalization, double rms_exponent,
                                         int snr_weighted, double noise_power,
                                         int synthetic, int synthetic_mute_reference_rms,
                                         double* out /*[2]*/);

// ---------------------------------------------------------------------------
// Conditioners (parametric): HyperA2 branches and FiLM, on the CPU.
// Parameters are one flat vector the caller owns (Adam state stays outside):
//   Hyper: [base (count), W0, b0, W1, b1, ...] with W row-major (out, in).
//   FiLM:  [base_full (12145), W0, b0, ...] likewise.
// The anchor (Hyper) is fixed and passed at creation. Forward caches its
// activations inside the handle for the matching backward; batch variants
// cache per row. One handle per thread.
// ---------------------------------------------------------------------------
typedef struct PnamHyper PnamHyper;
typedef struct PnamFilm PnamFilm;

// One delta target: full (mode 0: count values at offset) or low-rank
// (mode 1: delta = u (out x rank) @ v (rank x rest) added at offset,
// count == out*rest). Targets are consumed in order from the MLP output.
typedef struct {
    int mode;
    int offset;
    int count;
    int out;
    int rank;
    int rest;
} PnamHyperTarget;

// widths: num_widths entries [controls, hidden..., mlp_outputs]; a static
// branch is num_widths == 0 (base only). slope: hidden LeakyReLU slope
// (0 = ReLU). anchor: mlp_outputs values (nullable when static).
PNAM_PUBLIC PnamHyper* pnam_hyper_create(int count, const int* widths, int num_widths,
                                         float slope, const float* anchor,
                                         const PnamHyperTarget* targets, int num_targets);
PNAM_PUBLIC int pnam_hyper_enable_eigen(PnamHyper* h);
PNAM_PUBLIC void pnam_hyper_destroy(PnamHyper* h);
PNAM_PUBLIC size_t pnam_hyper_param_count(PnamHyper* h);
PNAM_PUBLIC size_t pnam_hyper_output_count(PnamHyper* h);  // MLP outputs
// params -> weights (count). Batch: controls (batch, widths[0]),
// weights (batch, count).
PNAM_PUBLIC int pnam_hyper_forward(PnamHyper* h, const float* params,
                                   const float* controls, float* weights);
PNAM_PUBLIC int pnam_hyper_forward_batch(PnamHyper* h, const float* params,
                                         const float* controls, int batch, float* weights);
// Gradient of the weights (count, or batch*count summed over rows) ->
// gradient of params (param_count). After the matching forward.
PNAM_PUBLIC int pnam_hyper_backward(PnamHyper* h, const float* grad_weights, float* grad_params);
PNAM_PUBLIC int pnam_hyper_backward_batch(PnamHyper* h, const float* grad_weights, int batch,
                                          float* grad_params);

// FiLM: one conditioner producing gamma/beta coefficients for the Full
// weights; Lite weights are a subset (lite_index) of the modulated Full
// vector. gamma_index/gamma_slot: weight w[i] *= 1 + coeff[slot];
// beta_index/beta_slot: w[i] += coeff[slot]. A single-layer widths
// ([controls, coeffs]) is linear FiLM; hidden layers make it neural.
// slope is the hidden activation slope (0 = ReLU, as ParaNAM's FiLM).
PNAM_PUBLIC PnamFilm* pnam_film_create(int full_count, int lite_count, const int* lite_index,
                                       const int* widths, int num_widths, float slope,
                                       const int* gamma_index, const int* gamma_slot, int num_gamma,
                                       const int* beta_index, const int* beta_slot, int num_beta);
PNAM_PUBLIC void pnam_film_destroy(PnamFilm* f);
PNAM_PUBLIC size_t pnam_film_param_count(PnamFilm* f);
PNAM_PUBLIC int pnam_film_forward(PnamFilm* f, const float* params, const float* controls,
                                  float* lite_weights /*nullable*/, float* full_weights /*nullable*/);
PNAM_PUBLIC int pnam_film_forward_batch(PnamFilm* f, const float* params, const float* controls,
                                        int batch, float* lite_weights, float* full_weights);
// Either gradient may be NULL (single-flavor training).
PNAM_PUBLIC int pnam_film_backward(PnamFilm* f, const float* grad_lite, const float* grad_full,
                                   float* grad_params);
PNAM_PUBLIC int pnam_film_backward_batch(PnamFilm* f, const float* grad_lite,
                                         const float* grad_full, int batch, float* grad_params);

// ---------------------------------------------------------------------------
// GPU engine (gpugrad). One engine = one Vulkan device, a fixed batch and
// frame count, and one or two sides (Lite/Full, or a single flavor). Sides
// are added before first use; each side has its own shared weight vector.
// Multi-GPU: create one engine per device_index and use the split
// begin/finish step, exchanging the 6 MR-STFT norms between devices.
// ---------------------------------------------------------------------------
typedef struct PnamGpuEngine PnamGpuEngine;

typedef struct {
    uint32_t struct_size;   // sizeof(PnamGpuOptions), for versioning
    int batch;
    int frames;
    int half;               // 16-bit activations/gradients (fp16/bf16)
    int device_index;       // -1 = gpugrad's default pick
    int deterministic;      // fixed reduction order; forces half off
    int check_nonfinite;    // PNAM_ERR_NONFINITE on non-finite gradient
    float mrstft_floor_dbfs;  // -300 = no floor
    int mrstft_residual;    // select residual FFT for the spectral loss
    int mrstft_spectral_convergence;  // 0 = log-magnitude only; older
                            // struct_size without this field means 1
                            // (the historical loss).
    int transfer_queue;     // request a separate transfer queue when available
    int disable_recording_reuse;
} PnamGpuOptions;

PNAM_PUBLIC PnamGpuEngine* pnam_gpu_create(int batch, int frames, int half, int device_index);
PNAM_PUBLIC PnamGpuEngine* pnam_gpu_create_ex(const PnamGpuOptions* options);
PNAM_PUBLIC void pnam_gpu_destroy(PnamGpuEngine* e);
PNAM_PUBLIC const char* pnam_gpu_device_name(PnamGpuEngine* e);
PNAM_PUBLIC const char* pnam_gpu_driver_name(PnamGpuEngine* e);
// Conservative per-side ceiling for an additional persistent training-data buffer.
PNAM_PUBLIC size_t pnam_gpu_data_budget(PnamGpuEngine* e, int side);
// Enable returns 1 when supported, 0 when an independent upload queue or
// memory is unavailable. The producer queues one batch per slot; the
// consumer selects it for the matching streamed step and then releases it.
PNAM_PUBLIC int pnam_gpu_enable_prefetch(PnamGpuEngine* e, int side);
PNAM_PUBLIC int pnam_gpu_prefetch(PnamGpuEngine* e, int side, int slot,
                                  const float* inputs, const float* targets);
PNAM_PUBLIC int pnam_gpu_select_prefetch(PnamGpuEngine* e, int side, int slot);
PNAM_PUBLIC int pnam_gpu_release_prefetch(PnamGpuEngine* e, int side, int slot);

// Optional device-side Adam for arbitrary parameter blocks. The ordinary
// cpugrad step and host optimizer remain available; callers create this only
// for compatible training jobs. State is block-major [m, v] and can be copied
// to/from the host at checkpoint boundaries.
PNAM_PUBLIC int pnam_gpu_adam_create(PnamGpuEngine* e, size_t block_count,
                                     const size_t* block_sizes,
                                     const float* learning_rate_scales);
PNAM_PUBLIC int pnam_gpu_adam_update(PnamGpuEngine* e, const float* weights,
                                     const float* gradients,
                                     const float* learning_rate_scales,
                                     size_t timestep, float learning_rate,
                                     float gradient_scale, float weight_decay,
                                     float* updated_weights);
PNAM_PUBLIC int pnam_gpu_adam_set_state(PnamGpuEngine* e, const float* state);
PNAM_PUBLIC int pnam_gpu_adam_get_state(PnamGpuEngine* e, float* state);
// Optional asynchronous update. Finish it before using the same device
// handle for another computation or reading the optimizer state.
PNAM_PUBLIC int pnam_gpu_adam_start(PnamGpuEngine* e, const float* weights,
                                    const float* gradients, const float* learning_rate_scales,
                                    size_t timestep, float learning_rate,
                                    float gradient_scale, float weight_decay);
PNAM_PUBLIC int pnam_gpu_adam_finish(PnamGpuEngine* e, float* updated_weights);
// Explicit optimizer mode: 0 = coupled Adam, 1 = decoupled AdamW.
PNAM_PUBLIC int pnam_gpu_adam_update_mode(PnamGpuEngine* e, const float* weights,
                                         const float* gradients, const float* learning_rate_scales,
                                         size_t timestep, float learning_rate,
                                         float gradient_scale, float weight_decay, int adamw,
                                         float* updated_weights);
PNAM_PUBLIC int pnam_gpu_adam_start_mode(PnamGpuEngine* e, const float* weights,
                                        const float* gradients, const float* learning_rate_scales,
                                        size_t timestep, float learning_rate,
                                        float gradient_scale, float weight_decay, int adamw);

// Optional GPU conditioner beside the ordinary cpugrad A2 path. One
// conditioner can be attached to each engine handle; it uses the same
// selected Vulkan device and leaves CPU conditioner/optimizer paths intact.
// Select the independent conditioner session on a packed acoustic handle.
PNAM_PUBLIC int pnam_gpu_select_conditioner(PnamGpuEngine* e, int side);
PNAM_PUBLIC int pnam_gpu_hyper_create(PnamGpuEngine* e, int count,
                                      const int* widths, int num_widths, float slope,
                                      const float* anchor, const PnamHyperTarget* targets,
                                      int num_targets);
PNAM_PUBLIC int pnam_gpu_film_create(PnamGpuEngine* e, int count,
                                     const int* widths, int num_widths, float slope,
                                     const int* gamma_index, const int* gamma_slot, int num_gamma,
                                     const int* beta_index, const int* beta_slot, int num_beta);
PNAM_PUBLIC int pnam_gpu_conditioner_forward(PnamGpuEngine* e, const float* base,
                                             const float* conditioner_params,
                                             const float* controls, float* weights);
PNAM_PUBLIC int pnam_gpu_conditioner_backward(PnamGpuEngine* e,
                                              const float* gradient_weights,
                                              float* gradient_base,
                                              float* gradient_params);

// Set before the next step. Zero selects the device's default gradient limit.
PNAM_PUBLIC int pnam_gpu_resident_shared_supported();
PNAM_PUBLIC int pnam_gpu_resident_init(PnamGpuEngine* e, int side, int liteSide,
    const uint32_t* liteMap, const float* base, const float* net,
    const float* baseMoments, const float* netMoments);
PNAM_PUBLIC int pnam_gpu_resident_prepare(PnamGpuEngine* e, const float* controls,
    const float* inputs, const float* targets, const float* coeffs,
    const uint32_t* offsets, double* normSq);
PNAM_PUBLIC int pnam_gpu_resident_update(PnamGpuEngine* e, size_t step,
    float learningRate, float netRate, float decay, float gradientScale, int adamw);
PNAM_PUBLIC int pnam_gpu_resident_sync(PnamGpuEngine* e, float* base, float* net,
    float* baseMoments, float* netMoments);

PNAM_PUBLIC int pnam_gpu_arithmetic_modes(PnamGpuEngine* e, int side);
PNAM_PUBLIC int pnam_gpu_arithmetic(PnamGpuEngine* e, int side, unsigned mode);
PNAM_PUBLIC int pnam_gpu_ir_mode(PnamGpuEngine* e, int side, int enabled);
PNAM_PUBLIC int pnam_gpu_step_options(PnamGpuEngine* e, int side, int level, int reuse);
PNAM_PUBLIC int pnam_gpu_tuning(PnamGpuEngine* e, int side, int uniform, uint32_t max_sums);
// Optional timestamp profiling. A negative time means timestamps are unavailable.
PNAM_PUBLIC int pnam_gpu_profile(PnamGpuEngine* e, int side, int enabled);
PNAM_PUBLIC double pnam_gpu_weight_grad_us(PnamGpuEngine* e, int side);
// Name remains valid until kernel times are cleared. NULL marks the end.
PNAM_PUBLIC const char* pnam_gpu_kernel_time(PnamGpuEngine* e, int side, size_t index,
                                             double* us, size_t* count);
PNAM_PUBLIC int pnam_gpu_clear_kernel_times(PnamGpuEngine* e, int side);

// Adds a side; returns its index (>= 0) or PNAM_ERR. channels 3 or 8
// (16 is CPU-only). ir_taps 0 or 2..8192.
PNAM_PUBLIC int pnam_gpu_add_side(PnamGpuEngine* e, int channels, float head_scale,
                                  int activation, int ir_taps);
// Packed Lite+Full on a single shared Vulkan training context.
PNAM_PUBLIC int pnam_gpu_add_packed(PnamGpuEngine* e, float lite_scale, float full_scale, int activation);
// Evaluation-only prediction: separate offsets/recording, no training forward state.
PNAM_PUBLIC int pnam_gpu_predict(PnamGpuEngine* e, int side, const float* weights,
        const float* inputs, const uint32_t* starts, float* outputs);
PNAM_PUBLIC int pnam_gpu_set_packed_cache_limit(PnamGpuEngine* e, size_t count);
PNAM_PUBLIC size_t pnam_gpu_packed_recording_count(PnamGpuEngine* e);
// [step count, write ms, record ms, submit/wait ms, GPU timestamp ms, read ms, reused count].
PNAM_PUBLIC int pnam_gpu_step_times(PnamGpuEngine* e, int side, double* totals, int reset);
PNAM_PUBLIC int pnam_gpu_packed_step(PnamGpuEngine* e, const float* lite_weights,
        const float* full_weights, const float* inputs, const float* targets,
        const uint32_t* offsets, const float* coeffs, float* lite_gradient, float* full_gradient);
PNAM_PUBLIC size_t pnam_gpu_side_count(PnamGpuEngine* e, int side);  // incl. IR tail
PNAM_PUBLIC int pnam_gpu_side_channels(PnamGpuEngine* e, int side);

// Shared 1-D weights for a side (count values, .nam order + IR tail).
// The step/forward calls below take weights explicitly, or NULL to use the
// vector stored here.
PNAM_PUBLIC int pnam_gpu_set_weights(PnamGpuEngine* e, int side, const float* weights);

// Forward for validation / checkpoint selection: shared weights, inputs
// (batch, frames+6346+ir_tail) -> outputs (batch, frames). errors
// (nullable, batch*2 doubles): per-window MSE and target mean power, the
// inputs of ESR / checkpoint selection. Per-window weights variant below.
PNAM_PUBLIC int pnam_gpu_forward(PnamGpuEngine* e, int side, const float* weights,
                                 const float* inputs, const float* targets /*nullable*/,
                                 float* outputs, double* errors);
PNAM_PUBLIC int pnam_gpu_forward_per_window(PnamGpuEngine* e, int side, const float* weights_batch,
                                            const float* inputs, const float* targets,
                                            float* outputs, double* errors);
// Backward of the last shared forward: error (batch, frames) -> summed
// gradient (count). Per-window: gradient (batch, count).
PNAM_PUBLIC int pnam_gpu_backward(PnamGpuEngine* e, int side, const float* error, float* gradient);
PNAM_PUBLIC int pnam_gpu_backward_per_window(PnamGpuEngine* e, int side, const float* error,
                                             float* gradient_batch);

// Fused step, shared weights, homogeneous coefficients (all rows equal in
// [0,1,2,3,4,6]; [5] may differ per window for the level loss). One GPU
// submission when neither level loss nor IR is active. stats as in
// pnam_a2_step_batch (nullable).
PNAM_PUBLIC int pnam_gpu_step(PnamGpuEngine* e, int side, const float* weights,
                              const float* inputs, const float* targets, const float* coeffs,
                              float* gradient, double* stats);
// Upload one packed resident audio array, then train from offsets[batch,2]
// (input base, target base) without copying windows on each step.
PNAM_PUBLIC int pnam_gpu_set_training_data(PnamGpuEngine* e, int side,
                                           const float* data, size_t count);
// Optional target spectra cache. Returns the number of cached windows, or
// a negative error. Cache usage can be switched without reuploading audio.
PNAM_PUBLIC int pnam_gpu_set_training_data_cached(PnamGpuEngine* e, int side,
                                                   const float* data, size_t count,
                                                   const uint32_t* target_offsets, size_t num_offsets);
// FP16 samples occupy two per data word; rounded FP32 samples are used only for CPU target FFTs.
PNAM_PUBLIC int pnam_gpu_set_training_data_fp16(PnamGpuEngine* e, int side, const float* rounded,
    const uint16_t* data, size_t count, const uint32_t* target_offsets, size_t num_offsets);
PNAM_PUBLIC int pnam_gpu_use_target_spectra(PnamGpuEngine* e, int side, int enabled);
PNAM_PUBLIC int pnam_gpu_step_resident(PnamGpuEngine* e, int side, const float* weights,
                                       const uint32_t* offsets, const float* coeffs,
                                       float* gradient);
// Fused step, per-window weights (batch, count) and arbitrary per-window
// coefficients (parametric / FiLM / mixed captures): correct for every
// option combination via gpugrad's split MR-STFT norms over batch-1
// sub-engines; identical rows collapse to the shared fast path.
// gradient_summed and/or gradient_per_window, as in pnam_a2_step_batch.
PNAM_PUBLIC int pnam_gpu_step_per_window(PnamGpuEngine* e, int side, const float* weights_batch,
                                         const float* inputs, const float* targets,
                                         const float* coeffs, float* gradient_summed,
                                         float* gradient_per_window, double* stats);

// Split step for multi-GPU (and for callers combining norms themselves):
// begin runs forward + waveform/level + MR-STFT spectra/norms for this
// engine's share of total_batch windows and writes its 6 local norms
// (error/target per resolution, gpugrad order 2048, 1024, 512);
// finish takes the global norms (sqrt of summed squares across shares)
// and runs the spectral gradient + backward. Coefficients must already be
// scaled for total_batch. Shared weights, homogeneous coefficients.
PNAM_PUBLIC int pnam_gpu_step_begin(PnamGpuEngine* e, int side, const float* weights,
                                    const float* inputs, const float* targets,
                                    const float* coeffs, int total_batch, float* norms /*[6]*/);
PNAM_PUBLIC int pnam_gpu_step_begin_resident(PnamGpuEngine* e, int side, const float* weights,
                                             const uint32_t* offsets, const float* coeffs,
                                             int total_batch, float* norms /*[6]*/);
PNAM_PUBLIC int pnam_gpu_step_finish(PnamGpuEngine* e, int side, const float* global_norms /*[6]*/,
                                     float* gradient, double* stats);


/* Fully native host conditioner + GPU acoustic gradient + host Adam update.
 * The bound parameter and moment arrays must outlive the session. Capture
 * offsets refer to the attached resident audio (before receptive-field shift).
 * No changes to the linked arrays occur on a rejected/nonfinite gradient. */
typedef struct PnamHostParametric PnamHostParametric;
PNAM_PUBLIC PnamHostParametric* pnam_host_parametric_create(PnamGpuEngine* engine,
    const PnamHyper* lite, const PnamHyper* full, const PnamFilm* film, unsigned mask);
PNAM_PUBLIC void pnam_host_parametric_destroy(PnamHostParametric* session);
PNAM_PUBLIC int pnam_host_parametric_bind(PnamHostParametric* session, int group,
    float* const* params, float* const* moments, float* const* variances, const size_t* sizes, size_t count);
PNAM_PUBLIC int pnam_host_parametric_capture(PnamHostParametric* session, size_t index,
    uint32_t input, uint32_t target, uint32_t max_start, const float* controls, size_t control_count, const float* coeffs);
PNAM_PUBLIC int pnam_host_parametric_step(PnamHostParametric* session, size_t capture,
    const uint32_t* positions, size_t count, size_t step, double audio_rate, double hyper_rate,
    double decay, double clip, int adamw);
PNAM_PUBLIC int pnam_host_parametric_times(PnamHostParametric* session, double* totals, int reset);

#ifdef __cplusplus
}
#endif

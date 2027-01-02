# ParaNAM Trainer — native migration roadmap

Target branch: `dev/0.12.0` (created from `dev/0.11.0` on 2027-01-01).
Pinned baseline: [8be6e19](https://github.com/DLC86/ParaNAM-Trainer/commit/8be6e1975ffd6ff2c4c706929123eb9e6278214e). See the [0.11.0 release notes](docs/release-0.11.0.md) and [changes since the previous roadmap](https://github.com/DLC86/ParaNAM-Trainer/compare/87100a449cf6beaed6716fcb6f1d1983ebc6d9e5...8be6e1975ffd6ff2c4c706929123eb9e6278214e).

## Goal and constraints

Deliver a standalone, entirely native ParaNAM Trainer: **C++ + JUCE + CMake**; no Python interpreter, Python packages, PyTorch, Lightning, PySide6, Qt or PyInstaller in the final desktop distribution. Keep the existing desktop operational until the native training worker and application core are validated. Redesign the GUI rather than reproducing the current layout. Do not remove functionality simply to drop a dependency. Do not modify the other development branches or delete shared backend repositories.

**PNAM-Engine is the native application core, not a component to replace.** Extend it incrementally into the reusable core library and standalone CLI. Keep cpugrad-PNAM (cpugrad CPU and gpugrad Vulkan) as its compute backend. Do not rewrite or duplicate existing kernels, conditioners, optimizer math, native sessions or inference engines. ParaNAM Trainer becomes the JUCE desktop frontend and installer; it must not contain a second implementation of project/job/training logic. PNAM-Engine remains independent of JUCE, Python and the desktop UI. Keep the existing capture/playback path and PNAM-Player/NeuralAudio inference implementations unless a measured improvement warrants a change. Other Trainer branches and users of the existing `paranam_cpugrad` C ABI must continue to work.

### Architecture and ownership

| Repository | Responsibility |
|---|---|
| ParaNAM-Trainer (`dev/0.12.0`) | JUCE desktop frontend, ViewModels/UI adapters, OS integration and installers; transitional Python frontend until parity |
| PNAM-Engine | GPL-3.0-only native core: existing training C ABI, high-level training/session orchestration, dataset and model I/O, native export/checkpoint/baking, DSP and capture/playback adapters, hardware profiles, projects/jobs/queue, cloud service adapters, independent headless CLI |
| cpugrad-PNAM (`pnam`) | MIT compute kernels, CPU/GPU graph execution and reusable math primitives; retain shared optimized CPU/Vulkan implementations |
| PNAM-Player / NeuralAudio PNAM | Existing NAM/PNAM loader and inference/playback paths; reuse rather than duplicate |

Suggested (not yet implemented) CMake targets within PNAM-Engine: existing `paranam_cpugrad` ABI library, core/training, model I/O, dataset/DSP, project/job services, optional audio/device and cloud adapters, and `pnam` CLI. Separate internal modules/targets, not a separate application-core repository. Keep CLI/headless targets independent of desktop audio device modules and GUI; compile only needed services. Preserve the old library name, symbols, and compatible struct contracts; version any new ABI explicitly. Use existing dependency pins and coordinate changes on migration-specific branches/commits before advancing Trainer gitlinks and build pins together. No modification of unrelated branches or removal of shared repositories.

Model/project/checkpoint formats and command/progress protocols must be versioned and documented. Run local training in a separate worker process with structured progress and safe pause/resume/cancel; use the same CLI on cloud Linux. GUI never blocks training or audio threads. A separate optional converter for historical Python-pickled checkpoints may be needed; it must not be required for new jobs or included in the native desktop.

### Verified 0.11.0 baseline: reuse, do not redo

Exact gitlinks and build pins at the baseline:
- [PNAM-Engine `1324e81`](https://github.com/DLC86/PNAM-Engine/tree/1324e81ecc7d55256c5c8499ba3f8e2b70914957), `native/cpugrad`.
- [cpugrad-PNAM `cb2a06f`](https://github.com/DLC86/cpugrad-PNAM/tree/cb2a06fc8dcb7ee63357d7c85c3c2d91303007d7), `external/cpugrad`.
- [PNAM-Player `0990ed3`](https://github.com/DLC86/PNAM-Player/tree/0990ed3aa77c2106e9b4ce9d502cfd95d2acffdf), `external/playback-runtime` (including recursively pinned inference dependencies).
- Source references: [native build pins](packaging/build_cpugrad.py), [engine API](https://github.com/DLC86/PNAM-Engine/blob/1324e81ecc7d55256c5c8499ba3f8e2b70914957/engine.h), [engine CMake targets](https://github.com/DLC86/PNAM-Engine/blob/1324e81ecc7d55256c5c8499ba3f8e2b70914957/CMakeLists.txt).

Already implemented in the baseline (not claims that all 0.12.0 migration tasks have passed):
- Single native training backend for CPU, GPU and cloud, with native-owned parameter/Adam storage, native window selection and epoch dispatch, CPU worker pool, native session steps and block dispatch. Reuse these APIs; port only remaining Python model/data preparation, orchestration, evaluation, checkpoint/export and application logic. See `fast_cpu_training.py`, `gpugrad_model.py` and the engine's Native training sessions documentation.
- Shared Full+Lite GPU context/joint acoustic step, GPU/CPU conditioner paths, native CPU/GPU losses and optimizer paths, streamed/resident/partial batches, multi-GPU and benchmark-tuned optimization. Keep effective compatibility/fallback rules and profiling; do not reintroduce the retired Fast CPU or Vulkan A2 engine.
- Static A2, HyperA2, FiLMA2 Linear/Neural, single-width and Full+Lite training, trainable FIR, independent MRSTFT spectral convergence and residual FFT, synthetic mute weighting and current loss/optimizer/scheduler behavior.
- New HyperNetwork activations: LeakyReLU, ReLU, SiLU, Softplus, GELU, Tanh, Fasttanh, Mish, ELU, Sine; learned LearnablePReLU, ParametricSwish, ParametricSoftplus, AdaptiveTanh, Rational, Spline. Preserve the current coefficient layout after each hidden bias, initialization, gradients, linear output layers, exported metadata, aliases, and legacy defaults (sources: `nam/_hyper_activations.py`, `tests/paranam/test_hyper_activations.py`, engine API). New HyperA2 and FiLMA2 Neural recipes use LeakyReLU by default.
- Fixed-seed and random-seed new native jobs use the same optimized execution settings; the seed is frozen/logged. Preserve historical checkpoints' native execution policy and all RNG streams/member/batch offsets. Do not promise bitwise equality across hardware, driver, worker count or arithmetic changes.
- Portable worker pool replaces the Apple-incompatible `std::jthread` dependency. The integrated 0.11.0 commit also pins portable loss-spec formatting and removes the ambiguous std::format compatibility overload; the latest 0.11.0 draft passed on Intel and the other three platforms.
- Upstream-default tuning, hardware profile compatibility, manual editing, Reset optimization, explicit warmed benchmark, validation resident audio and native diagnostics; retain all current applicable choices and reference workloads.
- Current capture alignment, job recovery/transfer, training log behavior and all user-visible 0.11.0 features are the minimum parity target.

## Phase 0 — migration branch and baseline gates

- [x] Create `dev/0.12.0` at the exact reviewed `dev/0.11.0` commit; keep the 0.11.0 release branch unchanged.
- [x] Merge the latest 0.11.0 commit (`8be6e19`) with the existing migration roadmap, preserving both histories.
- [x] Enable tests and full four-target native installer validation on pushes to `dev/0.12.0`; prevent direct release-draft uploads from this branch. Set the application's development version to 0.12.0. The first test run passed; both macOS installers exposed a missing SDK setup step, corrected in this branch.
- [x] Create [PNAM-Engine `dev/0.12.0`](https://github.com/DLC86/PNAM-Engine/tree/dev/0.12.0) from the exact merged engine pin; begin an opt-in headless CLI with `info`, `--version`, and `probe-cpu` (actual Lite/Full A2 forward/backward). [Engine commit](https://github.com/DLC86/PNAM-Engine/commit/f970b80f46f2621283a33c48d95ed19358446d2b). The legacy ABI build remains unchanged by default; CPU and Vulkan build/CTest validation passed.
- [x] Verify CPU/GPU engine CI and adopt the new engine pin: `f970b80f46f2621283a33c48d95ed19358446d2b` (matching gitlink, build pin and license notice). Trainer integration CI passed on all platforms.
- [ ] Baseline existing ABI and dependent branches before changing APIs. Only create/update cpugrad-PNAM branches if a reusable primitive is actually missing.
- [ ] Freeze representative 0.11.0 fixtures and performance baselines, including all new activations, legacy models/checkpoints, project schemas, optimization profiles and real audio data. Capture effective settings, seed, versions, throughput, RAM/VRAM, installed and compressed sizes.
- [ ] Keep changes small, update versioned pins together and verify each phase before removing the old functionality; track platform-specific failures explicitly.

## Phase 1 — clean up the current distribution

- [x] Remove the separate Fast CPU native build from current installers; preserve cpugrad's toolchain helpers and compatibility entry points.
- [x] Remove the provenance-only original inputTrunc WAV from the frozen app (keep the playable stimulus and its source/provenance in the repository).
- [x] Exclude unused Qt Quick/QML, WebEngine, PDF and virtual keyboard payloads from the current Qt Widgets app; retain Qt Core/Gui/Widgets, SVG, platform plugins and required graphics support.
- [x] Produce a raw frozen-payload size report and guard against retired native payloads.
- [x] Keep Torch 2.10's runtime-required `torch.testing._internal` modules intact pending phase 2; excluding them breaks runtime imports. Do not add a new Torch fallback.
- [x] Record exact produced installer sizes separately from the uncompressed payload; do not count old build outputs, symlink targets twice, or compare raw bytes directly to compressed release artifacts.
- [x] Exclude stale legacy Vulkan A2 shared libraries from frozen desktop payloads; do not remove the Vulkan loader or cpugrad.
- [x] Initial direct/optional dependency inventory below; defer removals that require porting runtime functionality.
- [x] Prior baseline regression, checkpoint migration, Vulkan and Windows frozen installer workflows passed at `0406d1a` (see status below).
- [x] Revalidate the newly merged `8be6e19` baseline: all four 0.11.0 draft installers passed.
- [x] Correct the omitted macOS Vulkan SDK setup in the 0.12.0 installer workflow using the proven 0.11.0 draft step; retain required-driver validation on ARM/Intel.
- [x] Verify all four 0.12.0 installers after the macOS SDK correction ([run 53099084188](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53099084188)): passed Windows/Linux/macOS Intel/ARM, including frozen smoke tests.
- [x] Confirm that the integrated portable formatting fix closes the baseline macOS Intel failure (previously ambiguous `format` in `cpugrad/LossSpec.h`).
- [ ] Verify 0.12.0 smoke/upgrade behavior.
- [ ] Compare verified final compressed artifacts against previous equivalent targets.
- [ ] Review the generated size report/SBOM for further demonstrably unused payloads. Do not strip required dependencies or historical source assets merely because they are large.

### Current dependency inventory and migration boundaries

Source evidence at the pinned baseline (paths are relative to the repository):

| Dependency | Current reason / evidence | Exit strategy |
|---|---|---|
| Torch, Lightning | `paranam/fast_cpu_prepare.py`, `training.py`, `safe_checkpoint.py`, `checkpoint_esr.py`, `export_metadata.py`, `nam/data.py` | Native initialization, data pipeline, checkpoints, training/export; phase 2 |
| NumPy, SciPy | `fast_cpu_loss.py`, `ir.py`, `preview.py`, `playback.py` | Native arrays, FFT/filter/resampling; phase 3 |
| Librosa, tqdm, Wavio | `nam/data.py` imports; runtime data path must be audited before removal | Native audio/data preparation and progress; phases 2–3 |
| SoundDevice, SoundFile (transitive) | `paranam/playback.py`, `ir.py`, `preview.py` | Reuse native capture/playback; evaluate JUCE audio only separately |
| Pydantic | Direct requirement in `pyproject.toml` | Versioned native validated structures/JSON |
| Safetensors | `paranam/safe_checkpoint.py` uses Torch bindings | Native format reader/writer preserving exact layout |
| Filelock | `training.py`, `legacy_gpu_cleanup.py` | Cross-platform file locking; preserve safe upgrade behavior |
| Cryptography, psutil | Direct requirements; audit release/update/security and process-management call sites before removal | Native verification and OS process APIs; preserve security |
| Matplotlib, PySide6 | Direct requirements and current GUI, e.g. `playback.py`, `cloud_accounts.py` | JUCE UI / native charts, phase 7 |
| Colab CLI, Kaggle, six | Optional cloud dependencies in `pyproject.toml`; clients in `cloud_accounts.py` | Native worker + validated provider adapter, phase 5 |
| NumPy/SciPy/Librosa transitives (e.g. Numba/llvmlite when present), cloud client transitives | Resolve from actual runtime build inventory, not from assumptions | Remove only when their parent feature has been ported |

The old `packaging/build_fast_cpu.py` is still imported by `packaging/build_cpugrad.py` for toolchain and dependency fetch helpers; keep it until native build tooling replaces it. `packaging/build_vulkan_a2.py` forwards CI builds to cpugrad. `paranam/legacy_gpu_cleanup.py` safely removes former managed GPU runtime directories on upgrade, so retain it until an equivalent native upgrade migration exists. Old historical workflows and source compatibility tests are not installer payload and must not be deleted indiscriminately.

## Phase 2 — eliminate Torch and Lightning (PNAM-Engine + transitional Trainer)

- [x] Add a dependency-free static import audit (`scripts/audit_python_dependencies.py`) with scope/line reporting, tests, and CI artifact `python-migration-dependencies`. Unit tests passed locally; full checkout report is generated by CI.
- [x] Generate and initially review the full static inventory (786 tracked import sites; runtime: 106 Torch, 19 Lightning, 2 safetensors; tests: 77 Torch, 4 Lightning; build: 1 Torch). These are import sites, not proof of actual execution.
- [x] Remove unreachable Torch checkpoint ESR dispatch for all supported and legacy device values; enforce native HyperA2/FiLM conditioners for on-demand ESR. Preserve legacy checkpoint migration. Trainer regression and installer CI passed.
- [ ] Review the complete report, classify active runtime vs legacy/test/build-only imports, and manually trace indirect/dynamic calls, subprocess and remote-worker entry points; static import inventory alone cannot prove runtime reachability.
- [x] Add native static packed A2 initialization (Lite 3 / Full 8) and canonical NAM config in PNAM-Engine, including optional zero-initialized trainable FIR tail, disconnected residual Adam spans and versioned fixed MT19937 mapping. Integrate the new API for fresh static templates when the library is present; existing frozen templates/checkpoints are not regenerated. [Engine commit](https://github.com/DLC86/PNAM-Engine/commit/ec08b1d0607636cb772a26574746a8a53c632ac4). Standalone C++ and isolated adapter smoke tests passed; linked Engine CPU/Vulkan CI and the static legacy Torch parity cases passed; unrelated legacy checkpoint selection regressions are fixed below. The temporary legacy constructor remains for FiLMA2 and cloud-only/no-library preparation; the Python frontend still imports Torch elsewhere.
- [x] Add native HyperA2 acoustic and conditioner initialization, both widths, full/low-rank and selectors, all 16 hidden activations, canonical named tensor offsets, fixed zero readout, immutable complementary low-rank anchors, and the same seed stream for both branches. [Engine commit](https://github.com/DLC86/PNAM-Engine/commit/f1e975b58c2a22ee2f261db2db6ab1e442dc0251). The new `hyper-a2-native-v1` recipe uses an explicit fixed local Box-Muller stream for the anchors rather than Torch's platform-specific normal kernel: initial conditioned weights still equal the bare base, but new anchors are not necessarily identical to old Torch anchors. Existing frozen templates and serialized checkpoint anchors are unchanged. C++ and 32 isolated adapter/conditioner cases passed; subsequent full Trainer tests (2340 passed, 461 skipped), Vulkan and Engine CPU/Vulkan CI passed. The v1 anchor recipe is retained only for ABI compatibility; v2 supersedes it for new jobs.
- [x] Fix paused/finished legacy Lightning export dispatch using the actual resume-checkpoint archive format instead of selecting the native exporter solely from the device preference. This prevents a stale native template's hidden dimensions from overriding the trained legacy model. The two existing checkpoint-selection regressions are retained and passed the full regression retest.
- [x] Restore the original PyTorch v2.10.0 CPU HyperA2 anchor random-consumption protocol (MT19937 double and float uniform mapping, cached scalar samples, strided U and contiguous V slices, 16-value vector blocks and tail regeneration). New templates use `hyper-a2-torch-cpu-v2`; v1 ABI and serialized anchors are untouched. Portable float-lane arithmetic matches the GCC AVX2/FMA reference without requiring AVX2 hardware or Torch at runtime. [Engine commit](https://github.com/DLC86/PNAM-Engine/commit/6bc1e1aa9d1bd74878c73c849cf2ef29fa3f08db). Independent source-reference harness: 367,200 bitwise-identical generated values; exact golden hash and 32 isolated adapter/conditioner cases passed. Live PyTorch AVX2 CI reports exact nonzero-anchor counts and maximum error; other builds may differ by float32 rounding, while the official PyTorch 2.10.0+cpu AVX2 wheel matched all 15 integration cases bit for bit in CI (maximum absolute error 0).
- [x] Integrate the latest 0.11.0 training strategies (mixed-capture batches, duration-based LR, EMA/SWA, adaptive gradient clipping), including native CPU/Vulkan policy APIs and updated compute dependency, without reverting the 0.12.0 native initialization, metadata, or checkpoint dispatch. The [merged PNAM-Engine revision](https://github.com/DLC86/PNAM-Engine/commit/12c42ef4dea95b53335c008221d9ae00fe5c982a) uses cpugrad-PNAM `37a5530e288c67c92190b7fd9fdf333f4757994c`. Existing defaults remain unchanged; full CI for the integration is pending.
- [ ] Include these new policy/scheduler/checkpoint features in the native CLI and state migration; preserve opt-in defaults, continuation semantics and averaged-weight export.
- [x] Add PNAM-Engine FiLMA2 Linear/Neural native initialization (`film-a2-native-v1`), preserving the Full base, exact Lite tensor prefixes, shared hidden weights, learned activation initial coefficients, zero readout/anchor and original RNG consumption (including throwaway Lite/readout initialization). [Engine commit](https://github.com/DLC86/PNAM-Engine/commit/d34c6ce2b95f65887b747be83fd2ffdda39b2a58); six isolated C++ initializer and 34 ctypes serialization cases passed; live PyTorch parity and linked CPU/Vulkan CI passed (see status table). Existing frozen templates remain unchanged.
- [x] Integrate the next 0.11.0 revisions through `594cc3e7670b3950e02cea357ca8c52a6a6f8d60`: capture-local mixed-batch gradient accumulation (one Adam update), synthetic mute compatibility, frozen spec reconciliation/retrain, nonfinite state rejection and the guarded 0.11.0 draft workflow. Keep native metadata/initializer and select native vs. legacy export using durable checkpoint format in both directions. Engine merge `cb9d167b2864701155f0f501e314ffb18ad81a4a`, compute pin `ae502e6121d5dae6b184d8b00280482553b6537d`. Local syntax checks passed; integrated CI pending.
- [ ] Port remaining static/parametric model construction, initialization, seed/metadata and dataset preparation into PNAM-Engine; reuse existing native sessions, scheduling/window APIs and parameter state. Do not port loops that are already native.
- [x] Move the native worker's whole-epoch learning-rate schedule (constant, epoch/update exponential, independent group, duration exponential/cosine, warmup and legacy epoch duration) into PNAM-Engine. Move float32 epoch EMA/SWA update and Adam/weight buffer validation to the same ABI; retain existing native step EMA and gradient clipping. Preserve separate attempted-update/Adam clocks and NPZ layout; exact tensor shapes and finite/nonnegative optimizer state checked before restore/save. [Engine revision](https://github.com/DLC86/PNAM-Engine/commit/537cdbc57f96e2e566d2dad8dc00c54ab3f3cc03). Standalone C++ ABI harness, 1,140 isolated historical scheduler comparisons, four bitwise NumPy average comparisons and invalid state rejection passed. [Linked Engine CPU/Vulkan CI](https://github.com/DLC86/PNAM-Engine/actions/runs/53276136243) passed; Trainer CI pending.
- [x] Move native checkpoint NPZ archive I/O into PNAM-Engine through the versioned `pnam_checkpoint_*_v1` ABI ([revision](https://github.com/DLC86/PNAM-Engine/commit/bf62545b4561ddb49968d763eb07d4b7bb136e04)). All training worker pause/save/resume, normalization, intermediate export and final history rewrites now use native ZIP STORE + NPY; the Trainer marshals typed buffers and atomically replaces the old file only after successful native close. Preserve scalars, dtype, exact tensor shape/order, raw and averaged weights, moments, attempted/Adam/averaging clocks, UTF-32 history/frontier and legacy NumPy `savez` local ZIP64 headers. No extra library dependency. Reject duplicate/unsafe keys, invalid shape/size, unsupported objects/compression and CRC/truncation errors instead of guessing. ZIP32 (<4 GiB) only; ordinary historical training checkpoints use this format. Isolated native ABI C++ smoke and 21 typed-field bidirectional round trips with NumPy, corrupt/truncated input and atomic failure tests passed. [Linked Engine CPU/Vulkan CI](https://github.com/DLC86/PNAM-Engine/actions/runs/53277441936) and Trainer Vulkan/real resume tests passed; remaining installer and full regression CI pending.
- [x] Move training checkpoint schema ownership for weight/moment/averaged tensors, scalar epoch/Adam/schedule/averaging clocks, initial zero moments, inactive Adam clocks and gradient guard restoration into PNAM-Engine ([revision](https://github.com/DLC86/PNAM-Engine/commit/5d878d72ed235a3603963ce6db71ceea2ed57030)). Restore all requested tensors transactionally into live engine buffers only after all shapes, CRCs and values are validated. Historical f32/f64/half/signed integer and Fortran-order tensors can be restored. Move atomic file replacement, temporary-directory lifecycle and final history field update into C++; preserve unknown archive fields and the NumPy-readable NPZ layout. The worker no longer constructs named optimizer tensor dictionaries or loads moments via Python. Isolated native C++ ABI test, bidirectional NumPy state restore, legacy dtype/order, initial zero moments and atomic rejection tests passed. Linked CI pending.
- [x] Move live training epoch/Adam/schedule clock transitions and modern checkpoint selection policy into PNAM-Engine ([revision](https://github.com/DLC86/PNAM-Engine/commit/94cf993a0d24a866dc3299779f6a54ca6a4b0b33)). Native session owns live counters and a separate immutable pending-epoch snapshot during asynchronous CPU validation; verifies ordered batch counts, rejection semantics, overflow, completion and matching checkpoint commit. Use native validation/combined/tolerance (Pareto) selection with the same tie rules and 5% band for frozen recipes; legacy selector/reference remains available for legacy/no-runtime callers. Standalone C++ ABI test, two resume/overlap scenarios and 1,488 reference selection updates passed locally; [Linked CPU/Vulkan Engine CI](https://github.com/DLC86/PNAM-Engine/actions/runs/53280781376) and [all three Trainer test jobs](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53280854540) passed. JSON history/frontier, frequency/ETA, export-file orchestration and full session control are still host-side; do not mark high-level CLI/session migration complete.
- [x] Merge the four upstream `main` commits through `fe2d552de15518af961661a26a553769975e6b76` into `dev/0.12.0`: retain 0.12.0 version, migration link and native engine/compute pins, add PNAM format specification, GPL attribution and original MIT provenance, packaging notices and release workflow guards restricted to their intended branches. No 0.11.0 draft publication from 0.12.0. CI pending.
- [x] Move cumulative timing, throughput, ETA, validation durations, evaluation cadence and typed ESR history into PNAM-Engine ([revision](https://github.com/DLC86/PNAM-Engine/commit/980bfae905905af134aaea2247e56064d2ef2286)). Native aggregation consumes a completed block once rather than recording every batch on the Python side; durable timing snapshots still follow the last committed epoch. History append/replay, late per-width Train ESR and best Train ESR are native, with original JSON fields preserved by a temporary transport adapter. C++ ABI test, 100 timing blocks against the old BatchTiming reference, 153 cadence cases and history replay/late-score/restore checks passed locally. Full linked CI pending. File orchestration, phase profiling, wall-clock sampling, JSON serialization and pause/resume commands remain host-side.
- [x] Move worker training file transactions into PNAM-Engine ([revision](https://github.com/DLC86/PNAM-Engine/commit/4f7ad3f6db095a0adf80ad19db56fc8d48b6052b)): share the atomic replacement primitive for NPZ and JSON, write candidate snapshots and resume/export JSON natively, reassemble selected independent Full/Lite widths (static submodel or flat-weight boundary), share one snapshot for FiLM, update missing Train ESR in candidates, and prune only canonical obsolete epoch files after durable checkpoint/model publication (also on resume). Reuse pinned NeuralAudio nlohmann/json; no new dependency. Original fields and float32 weights are preserved; JSON formatting/key order may differ. Standalone native file and NPZ regression tests and three adapter layout/Unicode/failure/pruning cases passed. [Linked Engine CPU/Vulkan](https://github.com/DLC86/PNAM-Engine/actions/runs/53284343276), [Trainer regression/Vulkan/checkpoint migration](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53284432091) and [all four installers/cloud runtime](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53284432098) passed. Model construction/finalization, general JSON marshaling, legacy helper and request/progress orchestration remain host-side.
- [x] Move worker safe-point control policy and intermediate export request/result protocol into PNAM-Engine ([revision](https://github.com/DLC86/PNAM-Engine/commit/9ca6de39b9734d532e2f905cd3f2fc4fd03d836e)). Native session waiting/epoch clocks determine whether pause/stop or device-switch must drain a pending validation or continue to the next safe point; terminal requests remain latched during the drain. Read dynamic epoch target and command/export JSON natively, resolve static member/global precedence with recovery-validated document overrides, and acknowledge captured export IDs even if a newer request arrives. Pause/stop progress uses the durable NPZ epoch rather than stale progress or a prior member. Standalone linked ABI test plus three isolated adapter control/precedence/recovery/export scenarios passed; full linked CI pending. Python still drives actual future completion/checkpoint callbacks, initial template/metadata generation, intermediate model construction, progress heartbeat and static document recovery/job scheduling.
- [ ] Move remaining training state ownership (live session memory/layout binding, scheduler/averaging counters and capture RNG/selection/history orchestration) and deterministic state progression into PNAM-Engine high-level APIs. JSON metadata/selection and timing orchestration still use Python; keep legacy checkpoints and native CLI round-trip/resume tests. The NumPy adapter only marshals the current live buffers and metadata until the headless worker is complete.
- [x] Port the NAM seven-burst K-weighted loudness/compression calculation and the static A2/FIR export metadata inference to PNAM-Engine. The native API uses existing A2/FIR kernels and the original stimulus, no new model loader. Engine CPU/Vulkan CTest passed; Trainer parity verification continues (one test used a different probe for each backend; corrected without relaxing the assertion).
- [x] Measure parametric HyperA2/FiLMA2 export metadata via existing native conditioners and A2 metrics, using the frozen member template and the actual serialized nominal controls. Replace intermediate native train ESR completion with the shared native checkpoint evaluator; preserve existing scores and single-width metadata. Added parity regressions; checkpoint migration passed, full regression/Vulkan still running when last checked.
- [ ] Port remaining checkpoint/model I/O, calibration, NAM/PNAM export orchestration and static baking into PNAM-Engine; reuse the current native inference libraries rather than implementing a new loader.
- [ ] Verify all supported architectures, Full-only/Lite-only/Full+Lite, HyperA2, FiLMA2 Linear/Neural, all 16 fixed/learned conditioner activations and their exact serialized coefficients, acoustic activations, knobs/switches, Linear Volume, trainable IR, legacy defaults and model-loader parity.
- [ ] Remove Torch and Lightning dependencies and frozen imports from desktop and native worker; run tests in an environment without either installed. Maintain compatibility via a separate legacy converter only if necessary.

## Phase 3 — migrate remaining compute and audio dependencies (PNAM-Engine)

- [ ] Inventory and reuse native DSP: audio decoding/encoding, resampling, alignment, calibration, signal generation/verification, IR, gain, FFT, ESR/MRSTFT and metrics.
- [ ] Port sampling of knob/switch combinations and dataset preparation; preserve sampling semantics and timing.
- [ ] Replace NumPy/SciPy/Librosa and dependent packages; migrate progress, native buffer ownership and safely validate formats.
- [ ] Keep audio functionality (ASIO, CoreAudio, WASAPI and supported Linux APIs, routing, multichannel, reamp/playback) and offline assets. Assess JUCE audio modules separately against existing implementation before replacing anything.
- [ ] Demonstrate numeric parity on real captures and synthetic fixtures.

## Phase 4 — PNAM-Engine high-level CLI and native headless worker

- [x] Introduce the opt-in PNAM-Engine CLI target and initial capability/CPU probe commands as phase 0 groundwork; CPU and Vulkan linked tests passed.
- [ ] Extend PNAM-Engine with high-level C++ APIs and CLI/worker commands (e.g. train, resume, export, validate, bake, benchmark, devices; exact interface to be specified). Preserve existing C ABI and avoid duplicating its native epoch/batch dispatch. No Python or JUCE dependency.
- [ ] Version command/job/progress/error/checkpoint protocols; keep previous project formats readable.
- [ ] Wrap and preserve existing CPU/GPU selection, shared Full+Lite joint step, optimizer/loss/session APIs; implement remaining high-level scheduling, early stopping, validation, trainable IR, seed, pause/resume/cancel and export without duplicating native steps. Preserve the fixed/random seed execution policy and legacy resume semantics.
- [ ] Port remaining hardware detection, benchmark and profile orchestration; retain already native rounds, upstream defaults, warm-up, one variable per test, profile compatibility and comparable workloads.
- [ ] Bridge temporary Python GUI to native worker via subprocess IPC with logs and recoverable state, never reintroducing Python into the worker.
- [ ] Test standalone worker on clean headless Linux and desktop platforms; match current backend performance with repeatable warmed baselines.

## Phase 5 — cloud training (PNAM-Engine optional services + Trainer integration)

- [ ] Package pinned native Linux worker; retain dataset/checkpoint transfer, authentication, logs, remote monitoring, pause/resume/cancel and export.
- [ ] Port Kaggle and Colab adapters, secure credentials and browser-based authentication. Validate provider-supported APIs; avoid depending on undocumented endpoints without review.
- [ ] Perform real training, pause, recovery/resume and export on both providers; verify multi-GPU and disconnect behavior where supported.
- [ ] A notebook-platform bootstrap may need a small provider-side Python script; distinguish it from the worker or a bundled desktop runtime. Document any remaining platform requirements.

## Phase 6 — complete PNAM-Engine application core: projects and jobs

- [ ] Add high-level modules within PNAM-Engine, independent of GUI: projects, plan/dataset schema, preferences, training queue, job lifecycle, retrain, recovery, history, file cleanup, updates, cloud services and hardware profiles. GUI/OS-specific presentation remains in Trainer; no additional application-core repository.
- [ ] Preserve relative/absolute paths, data, existing project/job versions, atomic writes and locks. Never overwrite original project files during conversion; test backups and recovery.
- [ ] Implement stable asynchronous commands/events in PNAM-Engine and thin observable ViewModels/adapters in the Trainer frontend.
- [ ] Verify all transitions, concurrency, error reporting, cancelled jobs and interrupted writes before replacing the UI.

## Phase 7 — redesign with JUCE (ParaNAM-Trainer)

- [ ] Select and pin a JUCE release supporting the target platforms/toolchains (including Intel macOS deployment floor). Use the open-source AGPLv3 option and only required modules; confirm exact release and all third-party terms before distribution. GPLv3 section 13 permits combination with AGPLv3; retain existing GPLv3/MIT component licenses and notices, provide corresponding source/build scripts for each binary, satisfy applicable AGPL remote-interaction requirements, and keep PNAM-Engine/CLI independent of JUCE. Obtain legal review if needed; do not automatically relicense the other repositories.
- [ ] Design modern, compact technical UI and navigation; prototypes with training dashboard, large dataset editor, project/queue management, capture/device routing and model comparison.
- [ ] Establish a design system: colors, typography, spacing, controls, focus/keyboard, accessibility, light/dark themes and reusable `LookAndFeel` components.
- [ ] Build layouts with JUCE FlexBox/Grid, viewport scrolling, split/resizable panels, intrinsic text measurement, explicit minimum sizes and responsive breakpoints. Avoid fixed pixel positions for normal controls. Use the supported HiDPI scale without truncation; no hidden critical actions, overflow or clipped labels.
- [ ] Keep GUI state and rendering separate from application core; marshal events to the message thread, run long tasks asynchronously, use bounded/decimated chart and waveform updates. Do not block audio or training threads.
- [ ] Port all current screens and functionality: projects, datasets, knob/switch and sampling editor, capture/reamping, calibration, training setup/status/logs, ESR/loss plots, queue, checkpoint/resume/retrain, cloud, benchmark/profile editor, model player/compare/editor, settings.
- [ ] Test layouts at 1280×720 through 4K, 100/125/150/175/200% scaling, long labels, large tables, minimum window size, mixed-DPI monitor changes and repeated resize. Use automated component bounds, clipping, screenshot regression tests plus real OS checks.
- [ ] Validate keyboard accessibility, asynchronous behavior, feature parity and performance. Active learning remains hidden unless explicitly approved for release.

## Phase 8 — remove desktop Python and rebuild distribution (ParaNAM-Trainer)

- [ ] Remove Python, Torch, Lightning, PySide6/Qt, PyInstaller and unused Python dependencies/entry points from the native desktop and build packaging; keep legacy conversion tooling separate.
- [ ] CMake-based Windows, macOS Intel/ARM and Linux builds, current platform signing/notarization and update policy. Ship only necessary PNAM-Engine, cpugrad-PNAM, existing inference/audio and JUCE artifacts, assets and licenses; update THIRD_PARTY_NOTICES.md and provide exact corresponding source.
- [ ] Native SBOM and raw/final packaged size reports; no interpreter or Python archives. Preserve offline capture/playback/training.
- [ ] Verify install, upgrade, uninstall and operation on clean machines with no Python on PATH; no use of externally installed Python/PyTorch for native features.

## Phase 9 — release validation

- [ ] Full CI matrix and clean installer smoke tests; no weakening of existing test gates.
- [ ] Golden fixtures and tolerances for training outputs, ESR, gradients, exported weight order, calibration, inference and static baking. Use bitwise parity where deterministic backend behavior promises it; otherwise record justified numerical tolerances.
- [ ] Verify compatibility with PNAM-Player and NeuralAudio PNAM, historical models/projects and current Full/Lite/FiLM/hyper controls, all learned/fixed activations and PNAM-Engine ABI clients on other branches.
- [ ] Repeat comparable benchmarks on CPU and Vulkan GPUs; record throughput, RAM, VRAM, startup, executable and actual compressed installer sizes. No claimed numerical speed/size improvement without measurement.
- [ ] Release documentation and supported platforms; mark each checklist item only with test/build or manual evidence.

## Status tracking (2027-01-01)

| Check | Result when checked |
|---|---|
| [Previous regression baseline](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53091128890) at `0406d1a` | Passed: regression, checkpoint migration, Vulkan engine |
| [Previous native installers](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53091128911) | Passed: Windows and cloud-runtime build |
| [Previous 0.11.0 draft](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53091128883) | Linux and macOS Apple Silicon passed; Intel failed due to ambiguous formatting; fixed and verified by later draft |
| [New baseline tests](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53094394385) at `8be6e19` | Checkpoint migration passed; other jobs running |
| [New baseline installers](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53094394414) | Running |
| [New 0.11.0 draft](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53094394371) | All four native build jobs passed |
| [PNAM-Engine native CLI CI](https://github.com/DLC86/PNAM-Engine/actions/runs/53095390975) | Passed CPU/GPU build and CTest matrix |
| Static Python import audit unit tests | 2/2 passed locally; full inventory generated by CI; active-path review pending |

| [First 0.12.0 tests](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53095554534) | Passed all three jobs |
| [First 0.12.0 installers](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53095554519) | Windows/Linux passed; macOS ARM/Intel failed in PyInstaller because VULKAN_SDK was missing. Workflow corrected using the successful 0.11.0 draft; rerun passed. |

| [Corrected 0.12.0 tests](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53099084207) | All three jobs passed |
| [Corrected 0.12.0 installers](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53099084188) | All four native installers and frozen smoke tests passed |
| New PNAM-Engine metadata API | `2ae8785c5a23caba69f21f8c367b21728e2b2dce`; standalone DSP parity against SciPy: 48 cases, max difference 1.43e-14 dB; 50 gain cases. Linked CPU and Vulkan CI: [53133976993](https://github.com/DLC86/PNAM-Engine/actions/runs/53133976993), 7/7 CTests on both. |

| [Trainer metadata tests](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53134235950) | Checkpoint migration passed; regression: 2283 passed, 461 skipped, 1 failed; Vulkan: 377 passed, 35 skipped, 1 failed. Both failures were the same test using different probe signals; all nine static metadata parity cases passed. Fixed the probe mismatch without changing tolerances; retest pending. |

| [Parametric export / corrected stimulus tests](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53136450085) | Checkpoint migration and Vulkan passed; full regression: 2295 passed, 461 skipped, 2 failed (legacy checkpoint selection; stale native template). |
| [Parametric export installer matrix](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53136449994) | Cloud-runtime passed; the subsequent static initialization installer run passed all four desktop targets. |
| Native static initialization | `ec08b1d0607636cb772a26574746a8a53c632ac4`; standalone C++ smoke and JSON/receptive-field validation passed (actual initializer, isolated ABI wrapper); 12 isolated Python ctypes adapter cases passed. Full linked Engine CPU/Vulkan CI and static initialization parity passed. |

| [Static initializer Trainer tests](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53137647280) | Checkpoint migration and Vulkan passed; regression: 2304 passed, 460 skipped, 2 failed (same legacy checkpoint selection failures as previous run); fixed by actual checkpoint-format routing. |
| [Static initializer Engine tests](https://github.com/DLC86/PNAM-Engine/actions/runs/53137519840) | CPU and Vulkan linked builds/CTest passed. |
| [Static initializer installers](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53137647510) | All four desktop installers and cloud-runtime passed. |
| HyperA2 native initialization | `f1e975b58c2a22ee2f261db2db6ab1e442dc0251`; standalone C++ smoke, exact named-weight count/offset verification, 32 isolated adapter/conditioner cases passed. Full Engine and Trainer CI subsequently passed. |

| [HyperA2 initializer Trainer tests](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53154726594) | All three jobs passed; full regression 2340 passed, 461 skipped. The two failed checkpoint-selection tests are resolved. |
| [HyperA2 initializer Engine tests](https://github.com/DLC86/PNAM-Engine/actions/runs/53154648681) | CPU and Vulkan passed. |
| [HyperA2 initializer installers](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53154726666) | Cloud-runtime and Windows/Linux/macOS ARM passed; Intel still running when checked. |
| PyTorch CPU-compatible HyperA2 anchors | `6bc1e1aa9d1bd74878c73c849cf2ef29fa3f08db`; 367,200 exact source-reference values, native ABI golden test and 32 isolated adapter/conditioner cases passed. Official PyTorch 2.10.0+cpu AVX2 wheel: 15/15 exact cases; [Trainer CI](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53158818967) passed all three jobs. |

| [FiLMA2 initializer tests](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53182998546) | All three jobs passed. |
| [FiLMA2 initializer Engine](https://github.com/DLC86/PNAM-Engine/actions/runs/53182942803) | CPU and Vulkan passed. |
| [FiLMA2 initializer installers](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/53182998474) | All four native installer targets and cloud-runtime passed. |

Do not mark the full installer matrix or package-size review complete without evidence. The 0.11.0 release workflow stays on its own branch. The current 0.12.0 work establishes CI, the development version, the first headless native commands and the dependency-audit groundwork; the redundant Torch ESR path has been removed, but the Python and Torch runtime packages are still required by other paths.


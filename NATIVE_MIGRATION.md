# ParaNAM Trainer — native migration roadmap

Target branch: `dev/0.11.0`. Baseline reviewed: [6368b75](https://github.com/DLC86/ParaNAM-Trainer/commit/6368b75f31186ad8cd3465cb3f0739aaba77b6bc).

## Goal and constraints

Deliver a standalone, entirely native ParaNAM Trainer: **C++ + JUCE + CMake**; no Python interpreter, Python packages, PyTorch, Lightning, PySide6, Qt or PyInstaller in the final desktop distribution. Keep the existing desktop operational until the native training worker and application core are validated. Redesign the GUI rather than reproducing the current layout. Do not remove functionality simply to drop a dependency. Do not modify the other development branches or delete shared backend repositories.

Use the current pinned native backend(s) for training; do not introduce a second engine or change the shared Full+Lite execution model during packaging cleanup. Any backend replacement or Bolt integration must preserve the same behavior and be coordinated with its own migration. Keep the current native capture/playback path unless an alternative is demonstrably better. Keep legacy project/model support; a separate, optional one-time converter for historical Python-pickled checkpoints may be necessary. It must not be required for new jobs or shipped inside the native desktop.

The native core and CLI must be independent of JUCE GUI/audio modules and run on headless Linux. Use versioned, documented JSON and checkpoint contracts across process boundaries. Use a separate worker process so cancellation, failure and recovery cannot take down the desktop.

## Phase 1 — clean up the current distribution

- [x] Remove the separate Fast CPU native build from current installers; preserve cpugrad's toolchain helpers and compatibility entry points.
- [x] Remove the provenance-only original inputTrunc WAV from the frozen app (keep the playable stimulus and its source/provenance in the repository).
- [x] Exclude unused Qt Quick/QML, WebEngine, PDF and virtual keyboard payloads from the current Qt Widgets app; retain Qt Core/Gui/Widgets, SVG, platform plugins and required graphics support.
- [x] Produce a raw frozen-payload size report and guard against retired native payloads.
- [x] Keep Torch 2.10's runtime-required `torch.testing._internal` modules intact pending phase 2; excluding them breaks runtime imports. Do not add a new Torch fallback.
- [x] Record exact produced installer sizes separately from the uncompressed payload; do not count old build outputs, symlink targets twice, or compare raw bytes directly to compressed release artifacts.
- [x] Exclude stale legacy Vulkan A2 shared libraries from frozen desktop payloads; do not remove the Vulkan loader or cpugrad.
- [x] Initial direct/optional dependency inventory below; defer removals that require porting runtime functionality.
- [ ] Verify regression tests and the frozen application on the new commit. Record the Actions run links/results before closing phase 1.
- [ ] Verify all supported installer targets (Windows, Linux, macOS Intel/ARM); verify runtime smoke tests, training and upgrade cleanup. Compare final compressed artifacts against the previous equivalent targets.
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

## Phase 2 — eliminate Torch and Lightning

- [ ] Inventory every active and compatibility-only import, including subprocess/remote workers and tests.
- [ ] Port static/parametric model construction, initialization, seeds and data windows to native APIs.
- [ ] Port checkpoint read/write, weight ordering, optimizer/scheduler and RNG state; define migration rules for legacy checkpoints.
- [ ] Port checkpoint ESR, native inference, calibration metadata and export for NAM/PNAM, and static baking.
- [ ] Verify all supported architectures, Full-only/Lite-only/Full+Lite, hypernetwork, FiLMA2 Linear/Neural, FastTanh, controls, switches, linear volume and trainable IR.
- [ ] Remove Torch and Lightning dependencies and frozen imports from desktop and native worker; run tests in an environment without either installed. Maintain compatibility via a separate legacy converter only if necessary.

## Phase 3 — migrate remaining compute and audio dependencies

- [ ] Inventory and reuse native DSP: audio decoding/encoding, resampling, alignment, calibration, signal generation/verification, IR, gain, FFT, ESR/MRSTFT and metrics.
- [ ] Port sampling of knob/switch combinations and dataset preparation; preserve sampling semantics and timing.
- [ ] Replace NumPy/SciPy/Librosa and dependent packages; migrate progress, native buffer ownership and safely validate formats.
- [ ] Keep audio functionality (ASIO, CoreAudio, WASAPI and supported Linux APIs, routing, multichannel, reamp/playback) and offline assets. Assess JUCE audio modules separately against existing implementation before replacing anything.
- [ ] Demonstrate numeric parity on real captures and synthetic fixtures.

## Phase 4 — native headless worker

- [ ] Add independent native C++ trainer CLI and library, built via CMake; no Python or JUCE GUI dependency.
- [ ] Version command/job/progress/error/checkpoint protocols; keep previous project formats readable.
- [ ] Match CPU/GPU selection, shared Full+Lite joint step, optimizers/schedulers, early stopping, validation, trainable IR, seed, pause/resume/cancel and export.
- [ ] Port hardware detection, benchmark and profile settings; use same upstream defaults, warm-up, one variable per test and comparable workloads.
- [ ] Bridge temporary Python GUI to native worker via subprocess IPC with logs and recoverable state, never reintroducing Python into the worker.
- [ ] Test standalone worker on clean headless Linux and desktop platforms; match current backend performance with repeatable warmed baselines.

## Phase 5 — cloud training

- [ ] Package pinned native Linux worker; retain dataset/checkpoint transfer, authentication, logs, remote monitoring, pause/resume/cancel and export.
- [ ] Port Kaggle and Colab adapters, secure credentials and browser-based authentication. Validate provider-supported APIs; avoid depending on undocumented endpoints without review.
- [ ] Perform real training, pause, recovery/resume and export on both providers; verify multi-GPU and disconnect behavior where supported.
- [ ] A notebook-platform bootstrap may need a small provider-side Python script; distinguish it from the worker or a bundled desktop runtime. Document any remaining platform requirements.

## Phase 6 — native application core, projects and jobs

- [ ] Implement a C++ application core independent of GUI: projects, plan/dataset schema, preferences, training queue, job lifecycle, retrain, recovery, history, file cleanup, updates, cloud services and hardware profiles.
- [ ] Preserve relative/absolute paths, data, existing project/job versions, atomic writes and locks. Never overwrite original project files during conversion; test backups and recovery.
- [ ] Implement observable view models and stable async commands/events for the GUI.
- [ ] Verify all transitions, concurrency, error reporting, cancelled jobs and interrupted writes before replacing the UI.

## Phase 7 — redesign with JUCE

- [ ] Select and pin the JUCE release compatible with the supported platforms/toolchains; review licensing against all distributed components and the repository's license before bundling. Use only needed JUCE modules.
- [ ] Design modern, compact technical UI and navigation; prototypes with training dashboard, large dataset editor, project/queue management, capture/device routing and model comparison.
- [ ] Establish a design system: colors, typography, spacing, controls, focus/keyboard, accessibility, light/dark themes and reusable `LookAndFeel` components.
- [ ] Build layouts with JUCE FlexBox/Grid, viewport scrolling, split/resizable panels, intrinsic text measurement, explicit minimum sizes and responsive breakpoints. Avoid fixed pixel positions for normal controls. Use the supported HiDPI scale without truncation; no hidden critical actions, overflow or clipped labels.
- [ ] Keep GUI state and rendering separate from application core; marshal events to the message thread, run long tasks asynchronously, use bounded/decimated chart and waveform updates. Do not block audio or training threads.
- [ ] Port all current screens and functionality: projects, datasets, knob/switch and sampling editor, capture/reamping, calibration, training setup/status/logs, ESR/loss plots, queue, checkpoint/resume/retrain, cloud, benchmark/profile editor, model player/compare/editor, settings.
- [ ] Test layouts at 1280×720 through 4K, 100/125/150/175/200% scaling, long labels, large tables, minimum window size, mixed-DPI monitor changes and repeated resize. Use automated component bounds, clipping, screenshot regression tests plus real OS checks.
- [ ] Validate keyboard accessibility, asynchronous behavior, feature parity and performance. Active learning remains hidden unless explicitly approved for release.

## Phase 8 — remove desktop Python and rebuild distribution

- [ ] Remove Python, Torch, Lightning, PySide6/Qt, PyInstaller and unused Python dependencies/entry points from the native desktop and build packaging; keep legacy conversion tooling separate.
- [ ] CMake-based Windows, macOS Intel/ARM and Linux builds, current platform signing/notarization and update policy. Ship only necessary native/JUCE libs, assets and licenses.
- [ ] Native SBOM and raw/final packaged size reports; no interpreter or Python archives. Preserve offline capture/playback/training.
- [ ] Verify install, upgrade, uninstall and operation on clean machines with no Python on PATH; no use of externally installed Python/PyTorch for native features.

## Phase 9 — release validation

- [ ] Full CI matrix and clean installer smoke tests; no weakening of existing test gates.
- [ ] Golden fixtures and tolerances for training outputs, ESR, gradients, exported weight order, calibration, inference and static baking. Use bitwise parity where deterministic backend behavior promises it; otherwise record justified numerical tolerances.
- [ ] Verify compatibility with PNAM-Player/PNAM-Engine and NeuralAudio PNAM, historical models/projects and current Full/Lite/FiLM/hyper controls.
- [ ] Repeat comparable benchmarks on CPU and Vulkan GPUs; record throughput, RAM, VRAM, startup, executable and actual compressed installer sizes. No claimed numerical speed/size improvement without measurement.
- [ ] Release documentation and supported platforms; mark each checklist item only with test/build or manual evidence.

## Status tracking

Baseline CI: [tests 52940638201](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/52940638201) (regression, Vulkan and checkpoint jobs passed when checked); [installers 52940638375](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/52940638375) (Windows build was still running when checked). These are not validation of subsequent commits.

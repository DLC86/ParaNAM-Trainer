# Replacing PNAM-Engine with Bolt: checklist

Temporary file. It is the shared state of this work for people and coding agents. The last task deletes it.

**Goal:** [Bolt](https://github.com/IllusionFpv/bolt-trainer) (C++/Vulkan, GPL-3.0 like this repository) trains everything that
PNAM-Engine trains today. Same device menu (Auto, GPU, CPU, Kaggle, Colab): no engine selector and no separate "Bolt" entry.
At the end Bolt is the **only** engine: PNAM-Engine and cpugrad leave this repository (L1). Until then they serve only what is still unticked
here. Do not add features to them.

## Rules

1. Read this file before starting. Pick an unticked task that nobody has taken and whose "Needs" are ticked.
2. Take it: write your name and branch after "Taken by", and push that change first, so two agents do not do the same work.
3. Tick it (`[x]`) only when its "Done when" is true and you have checked it. Add the commit and how you checked it. If only part
   is done, leave it unticked and write what is missing.
4. Tick it in the same commit or pull request as the work.
5. Found something new? Add a task. Do not widen the one you are doing.
6. If Bolt cannot do something, refuse it with a clear message (`unsupported()` in `paranam/bolt_training.py`). Never ignore a setting silently.
7. Work that belongs in Bolt goes to the Bolt repository, not here. IllusionFpv does the tasks of the Bolt side; for a fix or
   something small that you need, a pull request into its branch `modules` is welcome.

## Branches

- `dev/0.11.0-modular` is the shared branch. Only "Taken by" lines and notes in this file are pushed to it directly.
- Each task has its own branch, made from `dev/0.11.0-modular` and named after the task: `bolt-p1-cloud`, `bolt-p2-installers`...
- When the task is done, open a pull request into `dev/0.11.0-modular`. Merge it when the tests pass, then delete the task branch.
- Do not rebase or force-push `dev/0.11.0-modular`: others work on top of it.

## How it works now

- `paranam/bolt_training.py` is the whole adapter. Bolt is a separate program and shares only the job folder: it reads `spec.json`,
  `fast-cpu-template.json` and `command.json`; it writes `progress.json`, `pnam-resume.bin`, `resume-0.json` and the best model in `member-0`.
- The program is searched in this order: `PARANAM_BOLT` (full path), `paranam/bolt/bolt[.exe]`, `PATH`.
- `bolt check JOB --json` says whether a job can be trained, without a GPU.
- Programs to try: artifacts `bolt-windows-x64` and `bolt-linux-x64` of the Bolt CI, branch `modules`, commit `7b913d3` or later. An older one
  refuses, with a message, the options it does not have.
- Tests: `python -m pytest tests/paranam/test_bolt_training.py`. The ones that really train are skipped unless `PARANAM_TEST_BOLT` is
  the path of the program.

## Done

- [x] **GPU device on this computer.** Parametric and static, Full, Lite or both, queue, pause, resume, export. Commit `8534515`;
  29 tests, 15 of them with the real program (`809da83`) on an RX 7600 (Windows).

## Decisions

- [x] **D1. Missing options:** the goal is to bring all of those in B3 into Bolt, none is dropped (2026-12-29).
- [x] **D2. Trainings started with an earlier engine** are converted, so they go on with Bolt (2026-12-29). No published version has PNAM-Engine,
  but the published ones (0.10.x) leave unfinished trainings too. ParaNAM converts them (P9); Bolt documents its format (B7).
- [x] **D3. Bolt is a submodule** to begin with (`external/bolt`), built by the CI together with `bolt_modules/`. Reasons, as of 2026-12-29:
  - The modules of this repository are built into the program. One downloaded from a Bolt release cannot contain them.
  - Bolt changes every day. A fixed commit gives everybody the same version, and a change in Bolt reaches ParaNAM only when somebody moves it.
  - Bolt has no stable release yet (only pre-releases), and the artifacts of its CI expire: neither is a good base for installers.
  - The cost is a slower CI, and the Vulkan SDK (on Windows also LLVM) for whoever builds it. To work on ParaNAM without building,
    set `PARANAM_BOLT` to a ready program: it wins over the built one.
  - Move the submodule only to a commit that is on GitHub and whose CI passes, in a commit of its own that says what changes.
  - Look at this again when Bolt has stable releases, or if modules can one day be loaded without building them in.

## Who owns what

| | Repository | Who |
|---|---|---|
| Engine: training step, CPU, macOS, the interface of the modules | `bolt-trainer` | IllusionFpv |
| Modules: what they do, their options, their tests | this one, `bolt_modules/NAME/` | DLC86 |
| App: queue, cloud, installers, pages | this one | DLC86 |

Modules are built into the program: `cmake -DBOLT_MODULES_DIR=/path/to/bolt_modules`, or `build.cmd BUILD ..\path\to\bolt_modules` on Windows.
How to write one: `modules/AGENTS.md` in Bolt; example to copy: `modules/rms_level`. If a module needs something the interface does not have,
see `modules/HOOKS.md` in Bolt and open an issue there: the interface is changed there first.
A loss module needs both `Record()` for the GPU and `AddGradient()` for the CPU.

## Order

The two sides work at the same time. Inside a step, the tasks do not wait for each other.

| Step | ParaNAM side | Bolt side |
|---|---|---|
| 1 | P0; P1 can start at once with the Linux program of the Bolt CI | B1, B4, B5, B6 |
| 2 | P2, P5, P1 with the program built by P0 | B2, B3, B7 |
| 3 | P3, P4, P6, P7 (after B5), P8, P9 (after B7), P10 and P11 (after B3) | what P5-P8 find missing in the interface of the modules |
| 4 | L1, L2, L3 | a Bolt release with everything; the submodule moves to it |

## ParaNAM side (proposed: DLC86)

- [x] **P0. Bolt as a submodule, built by the CI.** Needs D3. `external/bolt` at a fixed commit of its branch `modules` (or `main`, once merged).
  - Where: `.gitmodules`, a new `packaging/build_bolt.py` that puts the program in `paranam/bolt/`, `.github/workflows/paranam-tests.yml`.
  - Note: clone with `--recursive`. Needs the Vulkan SDK; on Windows also LLVM. On Linux build with `-DBOLT_PORTABLE=ON`. See "Building" in Bolt's README.
  - Done when: the CI builds it on Windows and Linux, and `bolt check` accepts a job made by the tests.
  - Taken by: Codex (`bolt-p0-submodule`)
  - Verified: implementation `4f8037907a37c5f13dbe55da5958a4dbd6555ef3`, pinned Bolt `09f4380` (upstream CI `52576875353`). ParaNAM CI [52591057050](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/52591057050) passed all five jobs, including both Windows/Linux Bolt builds and real job checks.
- [ ] **P1. Kaggle and Colab.** Send the Linux program with the job and start it on the remote machine.
  - Where: `paranam/cloud_vulkan.py`, `remote_training.py`, `remote_worker.py`, `device_transfer.py`, `.github/workflows/build-cloud-vulkan.yml`.
  - Note: Bolt needs glibc 2.35 or later and `libvulkan.so.1`; `loudness_input.wav` must stay next to it. Two T4: `--gpus 2`.
  - Done when: a parametric job trains, pauses, resumes and comes back with its model on both Kaggle and Colab.
  - Taken by: Codex (`bolt-p1-cloud`)
  - Follow-up validation runtime packaging: Codex (`bolt-p1-cloud-validation-runtime`); real provider tests need a Linux Bolt artifact built from the integrated branch. PR #57 adds the integrated Linux Bolt artifact and checks cloud runtime presence/licensing in installer CI; tests 52723836454 and Windows/Linux installers 52723840672 passed; merged `34e98d5`. Real Kaggle/Colab authentication and runs pending.
  - Implemented: stage Bolt cloud runtime; select homogeneous GPU count, archive/restore opaque Bolt checkpoints. CI 52598094304 passed before the Fasttanh update. Merge current modular and retain CPU flags and Fasttanh support; test cloud/local CLI arguments. Pending real Kaggle and Colab training, pause, resume, export.
  - Integrated in [#42](https://github.com/DLC86/ParaNAM-Trainer/pull/42) (`17f1f14`); pre-integration CI 52655200490 passed. Final combined CI pending. Real Kaggle and Colab training, pause, resume and export still pending. **Not ticked until the Done when criteria are verified.**
- [x] **P2. Installers.** Needs P0. Ship the program of P0 with its licenses, on Windows and Linux (macOS after B2).
  - Where: `packaging/build.py`, `packaging/ParaNAM.spec`, `packaging/build_inventory.py`, `.github/workflows/paranam-installers.yml`, `THIRD_PARTY_NOTICES.md`.
  - Done when: an installed app trains on the GPU without `PARANAM_BOLT`.
  - Taken by: Codex (`bolt-p2-installers`)
  - Implemented: Windows/Linux staging, license and SBOM packaging, frozen-bundle check and Linux GPU worker smoke test. Linux CI found Clang 14 incompatible with GCC 13 headers, then clang-16 unavailable on Jammy; select installed GCC 11 headers only for Clang playback and add an early C++20 chrono smoke test. Pending installer CI and installed-app GPU validation.
  - Integrated in [#47](https://github.com/DLC86/ParaNAM-Trainer/pull/47) (`b8811fe`); pre-integration CI 52655193528 and installers 52655193477 passed. Final combined CI pending. Follow-up [#57](https://github.com/DLC86/ParaNAM-Trainer/pull/57) tests 52723836454 and Windows/Linux installers 52723840672 passed, merged as `34e98d5`. DLC86 installed the exact Windows artifact 18230233358 (ZIP SHA-256 verified); installed worker launched with `PARANAM_BOLT` explicitly absent, using its bundled executable on NVIDIA RTX 3070 Laptop GPU. Actual synthetic parametric job, batch 4 / NY 8192, FP16/bf16, Full+Lite, 2 epochs / 300 steps, exit 0, checkpoint and PNAM export. Final ESR 0.082645 Full / 0.224899 Lite; epoch 2 315.7 it/s (small packaging smoke, not a performance benchmark).
- [x] **P3. Hardware optimization page.** Measure Bolt (`bolt bench --json`) instead of PNAM-Engine, and use the result for Auto.
  - Where: `paranam/wizard.py`, `hardware_optimization.py`, `performance_benchmark.py`, `cpugrad_tuning.py`, `packed_tuning.py`.
  - Done when: the page shows Bolt's speeds. Auto needs B4.
  - Taken by: Codex (`bolt-p3-benchmark`)
  - Implemented: Bolt CPU and GPU JSON benchmark, all widths and supported precisions, report provenance and no-GPU handling; Auto uses a clearly faster CPU only for matching local HyperA2 geometry/precision/thread count and compatible host/executable/environment, otherwise GPU-first with B4 fallback. Existing legacy tuning stays for legacy jobs. Pending updated CI, real GPU speed measurement and Auto validation.
  - Integrated in [#43](https://github.com/DLC86/ParaNAM-Trainer/pull/43) (`622f674`); CI 52655388205 and combined CI 52713320045 passed. Verified 2026-12-30 with actual integrated Windows executable and `performance_benchmark.run()` (report isolated from user settings), i7-12700H 14 threads / RTX 3070 Laptop GPU driver 621.47, batch 16 and NY 8192. CPU Full+Lite/Full/Lite: 17.57/23.63/55.82 it/s; GPU FP32: 77.12/106.52/264.36; GPU FP16: 109.34/153.44/355.97. All nine result rows and device headers formatted for the hardware page; matching benchmark signature verified, actual Auto resolver chose GPU for all six width/precision combinations. CI covers CPU-faster and incompatible-report cases.
- [x] **P4. Active learning.** Refused for now. Rounds and ensemble members have to be driven from ParaNAM, one Bolt training per member.
  - Where: `paranam/bolt_training.py`, `training.py`, `fast_cpu_training.py` (what happens at the end of a round).
  - Done when: a two-round job with two members finishes, also after a pause in the middle.
  - UI decision (2026-12-29, DLC86): keep Active Learning hidden and Normal forced in the interface for now, even after the Bolt backend is validated. The outstanding UI/behavior corrections and re-enabling are deferred to a separate future task.
  - Taken by: Codex (`bolt-p4-active-learning`)
  - Implemented: independent frozen member jobs, parent pause/resume, best-member export and existing scoring. CI 52598128554 passed before Fasttanh. Updated base with Fasttanh, local CPU and cloud GPU arguments. Pending real two-round and two-member training; cloud ensembles refused. Keep Active Learning hidden in UI.
  - Integrated in [#44](https://github.com/DLC86/ParaNAM-Trainer/pull/44) (`ac8bfd6`); CI 52655185727 and combined CI 52713320045 passed. Verified 2026-12-30 on RTX 3070 Laptop GPU driver 621.47, real Bolt backend with synthetic one-knob capture fixture (3 train/1 validation, including a mute, then 4 train/1 validation), Full+Lite FP16, batch 4, NY 8192. Round 1 member 0 paused after epoch 1, resumed to epoch 2; member 1 completed 2 epochs, both independent checkpoints and exports retained. Actual uncertainty scorer proposed one new capture; recorded simulated response and froze round 2, both members finished 2 epochs with distinct exports. Set NUMBA_CACHE_DIR to a writable test directory to avoid sandbox cache permissions. Active Learning remains hidden in UI.
- [x] **P5. The folder `bolt_modules/`.** Needs P0. Create it, pass it to the build of P0, and run the `test.cpp` of every module there.
  - Do not put a second `rms_level` in it for now: Bolt has it, and turns it on by itself for the `dual_file_esr_level` loss. Modules that only
    ParaNAM needs belong here, so it will move to this folder later; from then on its job asks for it in `learning.bolt_modules`.
  - Done when: a small module kept only in this repository is listed by `bolt help modules` of the program built by the CI.
  - Taken by: Codex (`bolt-p5-modules`)
  - Implemented: external probe module and JSON registration; adapted to pinned Bolt `809da83` after B4, with both `Record()` and `AddGradient()` tested against finite differences. Verified at `ac418162ef9d294bfcf3a5d25e8b685ebdcdebd4`: [CI 52598259025](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/52598259025) passed on Windows and Linux; JSON catalog registration on both and CPU/Vulkan gradient tests on Linux.
- [x] **P6. Other cards.** Train a real project on NVIDIA and on Intel; write here card, driver, it/s and ESR.
  - Taken by: Codex (`bolt-p6-hardware-validation`)
  - Verified 2026-12-29 on Windows with Bolt 0.3.2 at `09f438091de3fb38ee79b5956e6386058f65eed9`, upstream CI artifact `52576875353` / `18169390879`, SHA-256 `e8420236e1c08b451dad896470fe9c94e9ae9121334fd3292e925dc3ab32e9b4` (verified before execution).
    - Real parametric pedal capture, 72 training captures, 15 non-mute validation captures (16 supplied), HyperA2 rank 4, Full + Lite, FP32, batch 16, window 8192, `dual_file_esr`, MRSTFT 0.0005. Identical frozen template and copied audio; fresh three-epoch jobs (936 steps/epoch); deterministic flags enabled, no explicit new training seed added. Vulkan ICD isolated per process; each GPU name verified in Bolt progress. No original project files modified.
    - NVIDIA GeForce RTX 3070 Laptop GPU, driver 621.47: epoch speeds 59.7 / 78.1 / 78.1 it/s; epoch 3 ESR Full 0.06492274, Lite 0.07755155, mean 0.07123714.
    - Intel Iris Xe Graphics, Vulkan driver 101.4502: epoch speeds 10.5 / 11.2 / 11.1 it/s; epoch 3 ESR Full 0.06911308, Lite 0.09306958, mean 0.08109133.
    - Both returned completed, exported a `.pnam` whose metadata matches the final ESRs, and wrote `pnam-resume.bin`. This is a real hardware smoke test, not a convergence comparison. No capture audio or personal paths are published.
- [x] **P7. Modules in the advanced options.** Needs B5. Ask the program which modules it has and build the fields from that.
  - Where: `paranam/wizard.py`; the choices go to `learning.bolt_modules` in `spec.json`, for example `{"rms_level": {"weight": 0.01}}`.
  - Done when: a new module shows up with its options without changing the page, and a job with it trains.
  - Taken by: Codex (`bolt-p7-module-options`)
  - Implemented and verified: versioned JSON catalog, dynamically generated opt-in widgets, per-project settings frozen in `learning.bolt_modules`, explicit refusal of legacy engine and duplicate RMS level settings. [CI 52599666305](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/52599666305) and [CI 52604799335](https://github.com/DLC86/ParaNAM-Trainer/actions/runs/52604799335) passed including real CPU Bolt module job. Updated to Fasttanh pin.
- [x] **P8. `segment_esr` as a module.** Needs P5. The hook is ready: a module can take the place of the waveform loss.
  - How: `modules/AGENTS.md` in Bolt, "In place of the waveform loss"; example: `tests/modules/window_mse`. The job must have `waveform_loss` = `mse`
    and ask for the module in `learning.bolt_modules`, so ParaNAM has to translate its own `segment_esr` setting.
  - Done when: its test passes and a real project trains with it.
  - Taken by: Codex (`bolt-p8-segment-esr`)
  - Implemented: external waveform-replacement module, original eligible-window ESR and synthetic-mute MSE, CPU and Vulkan gradients, frozen spec translation and logical resume checks. Previous CI gradient and CPU/Vulkan job tests passed; rerun against the updated pin and real capture validation pending.
  - Integrated in [#51](https://github.com/DLC86/ParaNAM-Trainer/pull/51) (`2a522d8`); pre-integration CI 52655390866 and combined CI 52713320045 passed. Verified 2026-12-30 using the staged Windows Bolt from CI artifact 18226258701 (SHA-256 `0c980578b331823512650f5e40ce845fe40b36f350d95d9b081a766953d92bef`) on NVIDIA RTX 3070 Laptop GPU, driver 621.47. Real P6 pedal capture copy: 72 training and 15 non-mute validation captures, HyperA2 Full + Lite FP32, batch 16, NY 8192, Segment ESR minimum -58 dBFS. Trained two epochs then resumed to epoch 3, 2808 total steps; epoch 3 Full ESR 0.089334, Lite 0.136229, 75.5 it/s. Retained all three history entries; exported model records `segment_esr`, checkpoint exists. No original project files were modified.
- [x] **P9. Go on with old trainings.** Needs the page of B7. Before Bolt starts, read the `resume-*.ckpt` of the job and write `pnam-resume.bin`, in
  Python, once, and keep the original.
  - Where: `trains()` and `run()` in `paranam/bolt_training.py`, `training.py` (`job_can_resume`), `training_queue.py`, `device_transfer.py`.
  - Note: `native_transfer.py` already turns the older PyTorch checkpoints into the native format, so one conversion to Bolt is enough for all.
  - Done when: a training paused with PNAM-Engine, parametric and static, goes on with Bolt from the next epoch (0.10.2: see P12); what cannot be
    converted is refused with a message that offers to start again.
  - Written: `paranam/bolt_convert.py`, the originals go to `before-bolt` in the job. Tried on copies of real trainings, on an RX 7600: PNAM-Engine
    Lite + Full parametric (100 epochs), static Lite + Full, only Full and only Lite; PyTorch parametric (20 epochs). `tolerance`, `combined`
    and static batches only on small generated jobs.
  - The trainable IR and FiLM go on with the engine that started them, until P10 and P11. After those, `only_old_engine()` goes away.
  - Taken by: IllusionFpv (`bolt-p9-old-trainings`)
- [x] **P10. Trainable IR as a module.** Its hook is ready (B3). Done when: its test passes, a real project trains with it and the exported model plays.
  - Resume: Bolt does not check the options of these modules in ParaNAM jobs, so ParaNAM has to refuse to resume when they change
    (`job_can_resume` in `training.py`). Then take this case out of `only_old_engine()` in `bolt_convert.py`: the old trainings need their
    conversion too (docs/checkpoint.md in Bolt).
  - Taken by: Codex (`bolt-p10-trainable-ir`)
  - Implemented: fixed-unity tap zero causal IR; CPU/GPU direct convolution and gradients; existing Sequential format; old checkpoint shape/weight mapping and tap-count resume guard. Pending gradient CI, real Bolt training/export/playback and physical capture/performance validation.
  - Integrated in [#55](https://github.com/DLC86/ParaNAM-Trainer/pull/55) (`af26aff`); CI 52655393988 and combined CI 52713320045 passed. Verified 2026-12-30 on RTX 3070 Laptop GPU driver 621.47 using P6 real hardware recording copy, independent non-overlapping training (10–25 s) and validation (27–35 s) windows of the same captured setting, static Full+Lite, 8 IR taps, batch 16/NY 8192, 2 epochs through the ParaNAM Bolt adapter. Epoch 2 Full ESR 0.702867, Lite 0.994283, 73.4 it/s (5 steps; functional smoke, not convergence/performance study). Checkpoint saved; exported both Sequential/NAM networks, verified 8 taps, exactly unity first tap, learned nonzero remaining taps, and loaded and processed actual input audio through both widths with finite nonzero output. Longer performance/convergence comparison remains optional follow-up.
- [x] **P11. FiLM as a module** (`FiLMA2 Neural`, `FiLMA2 Linear`). Its hook is ready (B3). Done when: as for P10.
  - Resume and old trainings: as for P10.
  - Taken by: Codex (`bolt-p11-film`)
  - Integrated in [#56](https://github.com/DLC86/ParaNAM-Trainer/pull/56) (`2fc242a`); CI 52655588575 and combined CI 52713320045 passed. Verified 2026-12-30 on RTX 3070 Laptop GPU driver 621.47 with real P6 capture subset (12 train, including 2 synthetic mutes; 4 validation), batch 16 / NY 8192, FP32 Full+Lite, identical seed 3, 2 epochs then resume to epoch 3 through the ParaNAM Bolt adapter. Linear: Full ESR 0.304169, Lite 0.347342, 77.4 it/s; Neural: Full ESR 0.237001, Lite 0.242135, 75.9 it/s. Both retained history and binary checkpoints; exported FiLMA2 models loaded and processed actual input audio at both widths with finite nonzero output. Functional smoke, not a quality comparison. Legacy layout regression tested in CI; full 0.10.2 migration remains P12. Pinned upstream filter workaround is temporary; the final integration fixes the implicit FiLM module in resume validation.
- [ ] **P12. Check P9 with a real 0.10.2.** Proposed: DLC86. Needs P9 and the program of P0. Use projects with real captures, and keep a copy of them:
  the conversion moves files inside the job.
  1. Install the published 0.10.2 and start a parametric training on the GPU. Pause it after 5 epochs or more and write down the last ESR of Full
     and Lite. Do the same with a static batch of two captures or more, paused at the second one.
  2. Close it, open the same projects with this branch and press Resume.
  3. Look at `worker.log` ("Old checkpoint converted for Bolt"), at the ESR of the next epochs and at the exported model.
  - Done when: both go on from the next epoch without a jump of the ESR, the chart keeps the old epochs, the files of 0.10.2 are in `before-bolt`, and
    the exported models load and play. Write card, epochs and ESR before and after here. If it fails, attach `worker.log` to the pull request.
  - Taken by: Codex (local physical validation; no other branch modified)
  - Prepared two independent real-capture project copies and frozen jobs with the exact published v0.10.2 source (`572e09d543ae03d3e6497ed0fbd8676fd09417ca`): one parametric and one two-member static batch. Official Windows release installer downloaded; verified SHA-256 `81f2fa82fdd870a7f7a3f37f56d8edd06a5330ead1db3e71cd06fd1b8a30e691` against release manifest. Automated installation rolled back because Windows denied RegCreateKeyEx (code 5); manual installation requested. DLC86 manually installed the release successfully.
  - Real Windows validation on RTX 3070 Laptop GPU, driver 621.47, 2026-12-30. This is the v0.10.2 legacy native engine (not PNAM-Engine from `dev/0.11.0`, which is the B6 comparison). Parametric: 72 real project captures, 15 non-mute validation captures, FP32 Full+Lite, batch 16 / NY 8192; paused at epoch 5, 4,680 steps. ESR Full/Lite 0.113283/0.079236 before conversion, 0.079453/0.164127 at first Bolt epoch 6. A separate continuation of the identical old checkpoint with the installed v0.10.2 gave 0.081887/0.068909 at epoch 6 (non-deterministic run); Lite returned to 0.058058 at Bolt epoch 7 (Full 0.062497) and 0.076069 at epoch 8 (Full 0.102367): the initial peak was transient and comparable to the old run's epoch 3 Lite 0.161481, not a sustained deterioration. The migration and chart/export checks are functionally positive; the single-epoch non-deterministic comparison is not proof of numerical parity.
  - Static: two real captures, first completed 6 epochs, second paused at epoch 2 (0.596986/0.990492); Bolt resumed the second at epoch 3 (0.315054/0.942507) and finished epoch 6 (0.098281/0.364177). First member remained completed. Both migrations logged `Old checkpoint converted for Bolt`, preserved the old chart data exactly, preserved original checkpoints byte-for-byte in `before-bolt`, and exported models processed real input audio with finite nonzero output at both widths. Tested via the official release worker and integrated branch adapter; GUI Resume with the integrated installer and final acceptance of the transient ESR variation pending. **P12 remains unchecked.**

## Bolt side (IllusionFpv)

- [x] **B1. CPU training.** In `modules` since `1c5ed35`: `--device cpu` for `bolt train` and `bolt bench`; exit code 4 = no usable graphics card.
  About 12 it/s on a Ryzen 5 5600X (default recipe, Lite + Full; measured on `30ed3a9`). Since `809da83` `progress.json` says
  `"device": "cpu"` there.
  Since `2f74fc6` Bolt waits up to 5 s when another program keeps a file of the job open on Windows.
  Checked with `809da83` from ParaNAM's worker on the TS808 project of B6, 10 epochs, one seed, with the export: 12 it/s on a Ryzen 5 5600X (466 s in all) and
  190 it/s on an RX 7600 (49 s). Mean ESR of the exported models, CPU and GPU: Full 0.132 and 0.144, Lite 0.119 and 0.096.
- [ ] **B2. macOS.** Not started. Done when: the CI builds it and a real project trains on a Mac.
- [ ] **B3. Missing options** (all wanted, see D1). `modules/HOOKS.md` in Bolt says what each one needs. Taken by: IllusionFpv. In this order:
  - [x] Fasttanh: in `2f74fc6`, also in ParaNAM. Checked on Windows, small jobs, parametric and static, on the card and on the processor. Slower than
    LeakyReLU: 150 it/s instead of 181 on an RX 7600 at 16 bit. Quality on real captures and the model on a pedal not checked.
  - [x] The other checkpoint methods, with the ESR on the training captures: in `798df62`, for parametric jobs. Checked on Windows with small jobs, on the
    card and on the processor: Bolt chooses the same epochs as `checkpoint_selection.py`. On the TS808 of B6 (Lite + Full, 16-bit, RX 7600) the steps keep
    their speed, 189 it/s, and measuring that ESR at every epoch makes an epoch about 10% longer (`train_esr_every`). Whether the other methods give
    better models on real captures is not known.
  - [x] The hook for the trainable IR: `modules/filter_module.h`, static models only. In the commit used here since `7b913d3`, the module is to be written (P10). Guide:
    `modules/AGENTS.md` in Bolt, "A filter after the network".
  - [x] The hook for FiLM: `modules/conditioner_module.h`. In the commit used here since `7b913d3`, the module is to be written (P11). Guide: `modules/AGENTS.md`, "Another conditioner".
  - [x] MRSTFT soft floor, MRSTFT without spectral convergence, deterministic training: in `09f4380`. The gradients were compared with ParaNAM's;
    quality on real captures not measured.
  - Additional real-capture verification (Codex, 2026-12-30): integrated Windows Bolt artifact 18226258701, RTX 3070 Laptop GPU driver 621.47, P6 hardware subset 12 train (2 synthetic mutes), 4 validation, HyperA2 Fasttanh Full+Lite FP32, batch 16/NY 8192, seed 3 deterministic, MRSTFT -80 dBFS floor without spectral convergence, combined checkpoint alpha .4. Four epochs completed; epoch 4 ESR 0.203827 Full / 0.197456 Lite at 56.5 it/s. Both selected epoch 4, matched ParaNAM's checkpoint selector, exported Fasttanh model loaded and processed actual input at both widths. Functional test only; no matched convergence comparison. The upstream conditioned-job AddFilterWeights guard is still outstanding; the temporary exact-pin workaround is retained.
- [x] **B4. "CPU" and "Auto" in ParaNAM.** Taken by: IllusionFpv (`bolt-b4-cpu-auto`). CPU trains with `--device cpu`. Auto tries the GPU, and when Bolt
  ends with code 4 the queue moves the job to the CPU; it does not use the saved benchmark, which measured PNAM-Engine (see P3). A training
  that Bolt started moves between GPU and CPU, not to the cloud (see P1). Needs Bolt `1c5ed35` or later: the submodule moved to `809da83` with it.
  Checked with `809da83` on Windows (RX 7600, Ryzen 5 5600X), small jobs, parametric and static: CPU, then GPU, then CPU again, and the change
  from the queue while it trains. Five tests of `test_queue.py` that really train now need `PARANAM_TEST_BOLT` too.
- [x] **B5. List of modules for programs:** `bolt help modules --json` since `809da83`: names, options, defaults and limits. Format in Bolt's
  `modules/README.md`.
- [ ] **B6. Quality against PNAM-Engine.** Same jobs, seeds and starting weights, real captures. Write the results here.
  - 2026-12-29, one project so far: TS808 (made with a circuit model, 41 captures of which 7 mute, 8 validations), default HyperA2 recipe with
    `dual_file_esr`, Lite + Full, 16-bit, 100 epochs, RX 7600 on Windows; PNAM-Engine at its autotuned settings. Mean ESR of the best epoch:

    | Seed | Full, PNAM-Engine | Full, Bolt | Lite, PNAM-Engine | Lite, Bolt |
    |---|---|---|---|---|
    | 1 | 0.0353 | 0.0679 | 0.0510 | 0.0321 |
    | 2 | 0.0662 | 0.0569 | 0.0765 | 0.0534 |
    | 3 | 0.0617 | 0.0479 | 0.0459 | 0.0423 |

    Speed: 176-178 it/s against 192. Full: no clear winner, the seed matters more than the engine. Three seeds are not proof.
  - Still to do: another real project, recorded from hardware.
- [x] **B7. Document `pnam-resume.bin`,** and check that a file written by another program resumes: `docs/checkpoint.md` in Bolt, with its test. ParaNAM does the conversion (P9). What it has to move:

  | | In `resume-*.ckpt` | In `pnam-resume.bin` | Conversion |
  |---|---|---|---|
  | Weights, Adam moments, epoch, step | yes | yes | copy, in the order below |
  | Best ESR of Lite and Full | yes | yes, with its epoch | copy; the epoch is in `history` |
  | Best model | no, it is in `member-0` | yes | read it from `member-0`, or the old best is lost |
  | History of the ESR | yes | no, it is in `progress.json` | move it there, or the chart starts from zero |
  | Candidates of the other checkpoint methods (`frontier`) | yes | yes, with their models | copy; needed with `tolerance` and `combined` |
  | Fingerprint of the network and of the validations | no | yes | write 0: not checked |

  The job itself (`spec.json`, `fast-cpu-template.json`) does not change.
  - Order of `w#`, `m#` and `v#`, checked on a real Lite + Full job of PNAM-Engine: first Lite (`w0`-`w4`), then Full (`w5`-`w9`); in each width the
    audio weights, then weights and bias of the first layer of the hypernetwork, then weights and bias of the output layer. Static jobs, a
    single width and FiLM not checked.
  - Done when: right after the conversion the validation ESR is that of the old checkpoint, up to rounding, and the training goes on without a jump.

## Last

- [ ] **L1. Remove PNAM-Engine.** Needs everything above. Submodules `native/cpugrad` and `external/cpugrad`, `packaging/build_cpugrad.py`,
  the code and tests that only serve it, and its notices.
- [ ] **L2. Full test suite and installers pass** on every system.
- [ ] **L3. Delete this file.**

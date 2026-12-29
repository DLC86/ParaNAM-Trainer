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
7. Work that belongs in Bolt goes to the Bolt repository, not here.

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
- Programs to try: artifacts `bolt-windows-x64` and `bolt-linux-x64` of the Bolt CI, branch `modules`, commit `09f4380` or later. An older one
  refuses, with a message, the options it does not have.
- Tests: `python -m pytest tests/paranam/test_bolt_training.py`. The ones that really train are skipped unless `PARANAM_TEST_BOLT` is
  the path of the program.

## Done

- [x] **GPU device on this computer.** Parametric and static, Full, Lite or both, queue, pause, resume, export. Commit `8534515`;
  29 tests, 15 of them with the real program (`09f4380`) on an RX 7600 (Windows).

## Decisions

- [x] **D1. Missing options:** the goal is to bring all of those in B3 into Bolt, none is dropped (2026-12-29).
- [x] **D2. Trainings started with an earlier engine** are converted, so they go on with Bolt (2026-12-29). No published version has PNAM-Engine,
  but the published ones (0.10.x) leave unfinished trainings too. See B7 and P9.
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

## Order

The two sides work at the same time. Inside a step, the tasks do not wait for each other.

| Step | ParaNAM side | Bolt side |
|---|---|---|
| 1 | P0; P1 can start at once with the Linux program of the Bolt CI | B1, B5, B6 |
| 2 | P2, P5, P1 with the program built by P0 | B2, B3, B4 (after B1), B7 |
| 3 | P3, P4, P6, P7 (after B5), P8, P9 (after B7) | what P5-P8 find missing in the interface of the modules |
| 4 | L1, L2, L3 | a Bolt release with everything; the submodule moves to it |

## ParaNAM side (proposed: DLC86)

- [ ] **P0. Bolt as a submodule, built by the CI.** Needs D3. `external/bolt` at a fixed commit of its branch `modules` (or `main`, once merged).
  - Where: `.gitmodules`, a new `packaging/build_bolt.py` that puts the program in `paranam/bolt/`, `.github/workflows/paranam-tests.yml`.
  - Note: clone with `--recursive`. Needs the Vulkan SDK; on Windows also LLVM. On Linux build with `-DBOLT_PORTABLE=ON`. See "Building" in Bolt's README.
  - Done when: the CI builds it on Windows and Linux, and `bolt check` accepts a job made by the tests.
  - Taken by: Codex (`bolt-p0-submodule`)
- [ ] **P1. Kaggle and Colab.** Send the Linux program with the job and start it on the remote machine.
  - Where: `paranam/cloud_vulkan.py`, `remote_training.py`, `remote_worker.py`, `device_transfer.py`, `.github/workflows/build-cloud-vulkan.yml`.
  - Note: Bolt needs glibc 2.35 or later and `libvulkan.so.1`; `loudness_input.wav` must stay next to it. Two T4: `--gpus 2`.
  - Done when: a parametric job trains, pauses, resumes and comes back with its model on both Kaggle and Colab.
  - Taken by: Codex (`bolt-p1-cloud`)
- [ ] **P2. Installers.** Needs P0. Ship the program of P0 with its licenses, on Windows and Linux (macOS after B2).
  - Where: `packaging/build.py`, `packaging/ParaNAM.spec`, `packaging/build_inventory.py`, `.github/workflows/paranam-installers.yml`, `THIRD_PARTY_NOTICES.md`.
  - Done when: an installed app trains on the GPU without `PARANAM_BOLT`.
  - Taken by:
- [ ] **P3. Hardware optimization page.** Measure Bolt (`bolt bench --json`) instead of PNAM-Engine, and use the result for Auto.
  - Where: `paranam/wizard.py`, `hardware_optimization.py`, `performance_benchmark.py`, `cpugrad_tuning.py`, `packed_tuning.py`.
  - Done when: the page shows Bolt's speeds. The CPU part and Auto need B1.
  - Taken by: Codex (`bolt-p3-benchmark`)
- [ ] **P4. Active learning.** Refused for now. Rounds and ensemble members have to be driven from ParaNAM, one Bolt training per member.
  - Where: `paranam/bolt_training.py`, `training.py`, `fast_cpu_training.py` (what happens at the end of a round).
  - Done when: a two-round job with two members finishes, also after a pause in the middle.
  - Taken by: Codex (`bolt-p4-active-learning`)
  - In progress: drive independent frozen Bolt member jobs with separate checkpoints, parent pause/resume, best-member export and existing uncertainty scoring. Added mock regression coverage. The GUI must continue forcing Normal and hiding the Active Learning controls even after the local worker is validated; UI/behavior corrections and re-enabling are deferred at DLC86's request. Pending: full two-round/two-member real training and pause/resume; cloud ensemble capture transfer is not enabled.
- [ ] **P5. The folder `bolt_modules/`.** Needs P0. Create it, pass it to the build of P0, and run the `test.cpp` of every module there.
  - Do not put a second `rms_level` in it for now: Bolt has it, and turns it on by itself for the `dual_file_esr_level` loss. Modules that only
    ParaNAM needs belong here, so it will move to this folder later; from then on its job asks for it in `learning.bolt_modules`.
  - Done when: a small module kept only in this repository is listed by `bolt help modules` of the program built by the CI.
  - Taken by:
- [ ] **P6. Other cards.** Train a real project on NVIDIA and on Intel; write here card, driver, it/s and ESR.
  - Taken by:
- [ ] **P7. Modules in the advanced options.** Needs B5. Ask the program which modules it has and build the fields from that.
  - Where: `paranam/wizard.py`; the choices go to `learning.bolt_modules` in `spec.json`, for example `{"rms_level": {"weight": 0.01}}`.
  - Done when: a new module shows up with its options without changing the page, and a job with it trains.
  - Taken by:
- [ ] **P8. `segment_esr` as a module.** Needs P5. The hook is ready: a module can take the place of the waveform loss.
  - How: `modules/AGENTS.md` in Bolt, "In place of the waveform loss"; example: `tests/modules/window_mse`. The job must have `waveform_loss` = `mse`
    and ask for the module in `learning.bolt_modules`, so ParaNAM has to translate its own `segment_esr` setting.
  - Done when: its test passes and a real project trains with it.
  - Taken by:
- [ ] **P9. Go on with old trainings.** Needs B7. Before Bolt starts, convert the `resume-*.ckpt` of the job, once, and keep the original.
  - Where: `trains()` and `run()` in `paranam/bolt_training.py`, `training.py` (`job_can_resume`), `training_queue.py`, `device_transfer.py`.
  - Note: `native_transfer.py` already turns the older PyTorch checkpoints into the native format, so one conversion to Bolt is enough for all.
  - Done when: a training paused in 0.10.2 and one paused with PNAM-Engine, parametric and static, go on with Bolt from the next epoch; what cannot be
    converted is refused with a message that offers to start again.
  - Taken by:

## Bolt side (IllusionFpv)

- [ ] **B1. CPU training.** Branch `cpu` of Bolt, commit `30ed3a9`: its CI passes and `bolt train --device cpu` works, but it does not have what
  `09f4380` added. About 12 it/s on a Ryzen 5 5600X (default recipe, Lite + Full). Missing: join it with `modules`; `progress.json` says
  `"device": "vulkan"` also on the CPU; a whole training of a real project.
- [ ] **B2. macOS.** Not started. Done when: the CI builds it and a real project trains on a Mac.
- [ ] **B3. Missing options** (see D1): Fasttanh; the other checkpoint methods, with the ESR on the training captures; the hooks for the trainable IR
  and for FiLM. `modules/HOOKS.md` in Bolt says what each one needs. Done in `09f4380`: MRSTFT soft floor, MRSTFT without spectral convergence,
  deterministic training (the gradients were compared with ParaNAM's; quality on real captures not measured).
- [ ] **B4. "CPU" and "Auto" in ParaNAM.** Needs B1. Same files as `8534515`: `__main__.py`, `device_transfer.py`, `training.py`,
  `training_queue.py`, `wizard.py`. Tell each other before changing these. Done when: a checkpoint also moves between GPU and CPU.
- [ ] **B5. List of modules for programs:** names, options, defaults and limits as JSON (today only the text of `bolt help modules`).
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
- [ ] **B7. Read the checkpoints of the earlier engines.** They are NumPy archives with everything Bolt needs: weights (`w#`), Adam moments
  (`m#`, `v#`), `epoch`, `step`, `schedule_step`, `best`, `history`. `pnam-resume.bin` can be written only by Bolt, so the program has to import them.

  | | In `resume-*.ckpt` | In `pnam-resume.bin` | Conversion |
  |---|---|---|---|
  | Weights, Adam moments, epoch, step | yes | yes | copy; check first that the order is the same |
  | Best ESR of Lite and Full | yes | yes, with its epoch | copy; the epoch is in `history` |
  | Best model | no, it is in `member-0` | yes | read it from `member-0`, or the old best is lost |
  | History of the ESR | yes | no, it is in `progress.json` | move it there, or the chart starts from zero |
  | Candidates of the other checkpoint methods (`frontier`) | yes | no | after those methods are in Bolt (B3) |
  | Fingerprint of the network and of the validations | not seen | yes | Bolt computes it from the job |

  The job itself (`spec.json`, `fast-cpu-template.json`) does not change.
  - Done when: right after the import the validation ESR is that of the old checkpoint, up to rounding, and the training goes on without a jump.

## Last

- [ ] **L1. Remove PNAM-Engine.** Needs everything above. Submodules `native/cpugrad` and `external/cpugrad`, `packaging/build_cpugrad.py`,
  the code and tests that only serve it, and its notices.
- [ ] **L2. Full test suite and installers pass** on every system.
- [ ] **L3. Delete this file.**

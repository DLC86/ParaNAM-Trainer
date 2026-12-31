# Training controls

## Log and ESR curves

Each epoch updates one live progress line. Once validation finishes, that line
contains Validation ESR (Lite, Full and their mean), followed by Train ESR
(Lite and Full). Both are evaluated with fixed end-of-epoch weights, without
gradient updates. Validation ESR uses only separate validation captures. Train
ESR uses only the final nine seconds in training captures, matching the official
NAM v3 validation interval. Each capture contributes
equally to its split's average, independently of its signal level. Train ESR is
not the error on the audio used to update weights during the epoch.

Train ESR calls NAM's `nam.models.losses.esr` directly on each complete held-out
recording (`ny=None`, batch size 1, `pad_start=False`). Dataset context and delay
alignment follow the same NAM code as official static validation. It then
averages the per-capture ESRs equally. Validation ESR retains the existing
separate seven-second validation recordings; the two metrics therefore use
different clip boundaries. Train ESR follows the official static trainer's
measurement, whereas Validation ESR also tests unseen control combinations.

Static and parametric jobs use the official NAM v3 training interval: start at
10 seconds and stop 9 seconds before the end. Neither copy of the validation
audio enters gradient training. This layout also applies to TTS input v11;
custom inputs must retain the same initial/final structure. Validation captures
continue to use their whole separate validation recording. Queue shows separate
**Best Validation ESR (Full)** and **Best Train ESR (Full)** cards; the minima
can occur at different epochs. By default, best checkpoint selection and
export use Validation ESR only. Optional parametric checkpoint selectors are
available in Advanced Training Settings.

Jobs made before this split change require a new run, since their weights have
already learned the reserved segments. Existing recordings can be reused.
The details viewer retains the entire log instead of only its last 18,000 bytes;
repeated progress updates replace the current line. Diagnostic messages remain.
Long lines scroll horizontally so an epoch does not wrap into multiple rows.

The chart below the log has **Full ESR chart** and **Lite ESR chart** tabs. Each
shows Validation ESR (solid blue) and Train ESR (dashed orange) for its own model
size at each completed epoch, on a labelled logarithmic axis. The horizontal axis
is fixed to the job's planned total epochs, including before the first epoch;
adding points does not change their horizontal spacing. The initial logarithmic
Y range is 0.005–0.5 for both charts. Values inside that range do not rescale it;
values outside expand the necessary side in logarithmic decades to include them. Lower values are better. Missing or
nonfinite values break a curve rather than becoming a misleading point. History
is saved with progress and checkpoints and survives pause/resume. Each static
capture or ensemble member has its own displayed history.

## Capture sampling and validation selection in Plan

ParaNAM offers **Standard**, **Maximin**, **Orthogonal** and **Near-orthogonal**
Latin-hypercube methods, plus **Sobol** (scrambled low-discrepancy points,
preferably in power-of-two counts) and **Optimized LHS** (centered-discrepancy
optimization using SciPy's `random-cd`). All methods are reproducible from the
saved seed, but default anchors, grid quantization, avoid rules, and switch
assignments can weaken their ideal geometric properties.

The Plan page keeps **Independent sampling** as the default validation method:
validation captures use the selected design with a different seeded stream.
**Farthest from train
(maximin)** is an opt-in alternative: generate training LHS first, then choose
validation points from a deterministic pool of quantized candidates, greedily
maximizing the nearest-point distance to training settings, reserved corners,
and previously selected validation settings. All knobs are normalized to their
ranges and categorical switch states have equal distance. Simple Switch states
are balanced and each Complex Switch combination is planned independently.
This is a stress test of interpolation, not an unbiased estimate of average
generalization across knob settings. Regenerating a saved plan replaces the
settings and archives the previous capture files.

## Retrain uses the original capture plan

The **Retrain** action restores the exact recorded capture plan and frozen
audio from the selected training job into an independent editable copy. The
current source project's capture plan is not regenerated, overwritten or used
to select retraining combinations. Changes made to the source project after
the job was queued therefore do not alter retraining inputs. Later pending
active-learning suggestions are not part of the original recorded dataset.

## Muted endpoint capture planning

**Mute at minimum** and **Mute at maximum** also exclude their respective
endpoints from *new* training, validation, and corner captures. Corner captures
move to the next usable grid value; the trainer learns exact silence at each
selected endpoint through Mute Anchor rather than a muted recording. Keep the
default knob setting away from excluded endpoints. Old Avoid min/max project
metadata stays effective without automatically creating a mute target; already
recorded captures are never silently removed or regenerated.

## Advanced training settings

For parametric HyperA2 training, **Checkpoint selection** can use:
- **Lowest Validation ESR** (the unchanged default): independently picks the
  minimum held-out-combination Validation ESR for Full and Lite.
- **Validation within 5%, then lowest Train ESR**: considers epochs whose
  Validation ESR is no more than 5% above the lowest completed Validation ESR
  for that size, then chooses the one with the lowest Train ESR on held-out
  training-combination audio. Only useful non-dominated checkpoints are retained.
- **Combined ESR**: minimizes `alpha × Validation ESR + (1-alpha) × Train ESR`
  for each size independently. **Checkpoint alpha** is configurable from 0 to 1
  (default 0.75) and is enabled only for this option.

All three methods leave optimizer gradients, LR schedules, and ESR computation
unchanged. Only checkpoint ranking/export changes. Selected Full/Lite epochs
may differ. These alternatives are not yet applied to static training jobs.
Changing the selection criterion creates a different training recipe and should
not be used to resume an incompatible saved job.

The base **Learning Rate** and **Hypernetwork Learning Rate** are independently
editable. Beside each respective **decay** field, select **per epoch** or **per 62 optimizer updates
(A2 cadence)** for its editable decay. These choices replace the former presets.
Changing a cadence leaves initial LR and decay values unchanged. The experimental
Cosine schedules from the draft 0.6.3 beta have been removed in 0.7.0; those beta
Cosine jobs require a new training. Ordinary cadence jobs remain resumable.

The 0.7.0 preview recommends `min(max(8, 4 × dimensions), 24)` held-out validation captures
per joint Complex Switch combination. Dimensions include neural knobs and Simple
Switches; clean volume is measured separately. New-project default validation count is 12; saved
plans are unchanged. ESR_worst is the maximum complete-setting validation ESR,
reported beside the mean for Full/Lite. It does not change best-checkpoint selection.

New HyperA2 projects use LR 0.004 and decay 0.994 per 62 optimizer updates for
both the audio model and hypernetwork, batch 16 and 100 epochs. Static models
default to 200 epochs and retain
per-epoch scheduling. Switching capture type preserves separate epoch budgets.

For legacy presets, the editor computes an equivalent average decay. If the old
reduction interval was I updates and its multiplier was gamma, the displayed
62-update multiplier is `gamma ** (62/I)`. Dataset-normalized linear decay maps
to per epoch with the same gamma. Sqrt normalization uses the complete optimizer
updates per training epoch after cropping and validation exclusion. Old control
cadences use their original control factor and A2 Slow's division by sqrt(2).
The equivalent rates match their average logarithmic slope; their discrete
reduction instants need not coincide. No decay schedule guarantees generalization.

Unchanged legacy editor settings retain their stored identity. Resume uses the
job's original frozen scheduler configuration, optimizer state and both saved
counters, including fractional cadence intervals. Retrain and newly queued jobs
use the two-choice representation and equivalent decay. Capture, architecture
and evaluation-protocol compatibility checks still apply. Follow is not a
selectable mode; editing either group's cadence/decay makes it independent.

In static capture mode, hypernetwork-specific fields and their labels are hidden,
including the parametric recipe selector, LR/preset/decay, weight mode/rank,
convolution conditioning and Full/Lite parametric loss reduction. Common static
training settings remain visible. Switching back restores the saved parametric
values.

**Hypernetwork weight mode** selects Full or Low rank independently of
**Condition dilated convolution kernels on knobs**. All four combinations are supported.
**Rank (low-rank mode)** is editable from 1 to 8 when Low rank is selected;
the effective rank also depends on each matrix's dimensions. When dilated
convolutions are not conditioned, their base weights remain trainable and shared
across settings; their biases may still be conditioned. **Full/Lite loss reduction** independently selects Sum or Mean
for training; it does not change the displayed validation ESR reduction.

**Gradient clipping** enables norm clipping; **Maximum gradient norm** specifies
its positive limit. **Check NaN/Inf gradients** skips an entire optimizer update
when any gradient is nonfinite, preserving weights and optimizer moments.
Disabling the latter skips the scan completely. The settings are independent:
neither a low LR nor clipping guarantees the absence of nonfinite gradients.

The current HyperA2 preset disables both protections (the stored clipping limit
remains 1.0). HyperWaveNet enables both, with clipping norm 1.0; static A2 keeps
its existing defaults. Older saved projects retain their own choices. Preferences are saved separately
for static and parametric modes and recorded in each job's spec. Changing a
recipe, an LR or gradient controls requires a new run. Jobs using the reserved
validation-audio protocol can resume with matching settings and optimizer state.

## Waveform loss

**Waveform loss** in parametric training selects **MSE** or **ESR per segment**.
New projects start with **ESR per segment**. Existing projects keep their saved
choice, and legacy projects without a saved choice use **MSE**.
With MSE, **RMS loss normalization** selects between plain MSE and weighting
by the target level of the whole capture. ESR per segment divides the
squared error of each real training window by its own target energy plus
`1e-12`, then averages the resulting ratios. Windows below **Minimum target
RMS for ESR** (−60 dBFS in new projects) are excluded from the ESR term. A batch with
no eligible windows has zero waveform loss. Synthetic mute windows use
unweighted MSE against zero. The capture RMS normalization, exponent, and
synthetic mute RMS reference controls are hidden in this mode. Optional MRSTFT
remains a separate loss.

Train and validation ESR keep the same reduction for all modes. Resume keeps
the waveform loss and threshold saved with the job. To compare objectives,
create separate jobs with the same captures, randomization and update budget.
The waveform terms have different scales, so an unchanged MRSTFT coefficient
does not imply the same relative spectral weight.

## Presets

Selecting a preset restores its advanced settings and batch size. Values can
then be customized and remain saved in the project.
All differences between the two presets are visible controls. A preset does not
activate additional hidden model behavior. Hidden-layer size, activation, audio
topologies, validation and compilation settings are common to both recipes.

| Setting | HyperA2 | HyperWaveNet (Phillip Self) |
| --- | --- | --- |
| Base LR | 0.004 | 0.002 |
| Hypernetwork LR | 0.001 | 0.002 |
| Optimizer | Adam | AdamW |
| Batch size | 16 | 32 |
| Generated deltas | Low rank, rank 2; dilated convolution kernels excluded | Low rank, rank 2; dilated convolution kernels excluded |
| Hypernetwork hidden layer / activation | 16 / LeakyReLU | 16 / LeakyReLU |
| Full/Lite branch loss reduction | Sum | Mean |
| Clipping / NaN/Inf protection | Disabled / disabled (limit stored as 1.0) | 1.0 / enabled |
| NY / MRSTFT weight | 8192 / 0.0005 | 8192 / 0.0005 |
| LR decay / weight decay | 0.994 / 3.17e-7 | 0.994 / 3.17e-7 |
| Audio LR schedule | Every 62 optimizer updates, decay 0.994 | Manual, per epoch |
| Hypernetwork LR schedule | Every 62 optimizer updates, decay 0.998496613 | Manual, per epoch |
| cuDNN benchmark / deterministic algorithms | Disabled / disabled | Disabled / disabled |

The table above describes historical 0.6.2 recipes. Starting with 0.9.3, cuDNN Benchmark defaults to enabled for both capture types and all current Submodel architecture recipes. Old jobs retain their saved settings on resume.

The HyperWaveNet settings were verified against Phillip Self's
[capture exporter](https://github.com/phillipmself/neural-amp-modeler-parametric/blob/a3684411076be69dab53505df14922487697f2cf/nam/capture/export.py)
and [hypernetwork defaults](https://github.com/phillipmself/neural-amp-modeler-parametric/blob/a3684411076be69dab53505df14922487697f2cf/nam/models/parametric/_hypernet.py).
This is a recipe adaptation to ParaNAM's independent Full/Lite branches, not a
claim that it reproduces the single-branch trainer. Both presets retain whole
validation recordings at batch 1, independent best-size checkpoints, unnormalized
capture levels, and compilation disabled for a self-contained installer. The
upstream exporter enables compilation and uses validation batches of 32.

## Export while training

**Export best PNAM** (parametric) or **Export best NAM** (static) becomes available after validated Full and Lite checkpoints
exist. Choose a destination; the training worker handles the request at a batch
boundary and automatically continues. Export takes some processing time, but
requires no pause/resume or restart. An export error is reported in the UI and
does not fail training.

The result is **one model file** combining Full from its
best Full checkpoint and Lite from its own best Lite checkpoint. They may come
from different epochs; each score and epoch is recorded in export metadata.
Parametric training exports a **`.pnam` HyperA2** retaining both branches'
hypernetworks, knob/switch definitions and live parameter controls. It is not
baked to fixed knob values. Static training exports a **`.nam` SlimmableContainer**
for the currently training named capture. The button label, file dialog and file
extension follow the training type automatically. Calibration and user metadata are
retained. The snapshot does not modify live weights, optimizer state or training
RNG, and writes atomically to the selected destination.


## Reproducible comparisons

**Deterministic training** (default off) freezes the seed, batch shuffle and
floating-point reduction order in the native trainer. Static jobs default to seed 0
and parametric jobs to 938; the seed is offset per ensemble member/round. With
Deterministic off, a new seed is generated for each training instance.

The native CPU window workers write independent buffers, then reduce gradients in
window order. Deterministic training therefore retains the configured worker count.
With a current PNAM-Engine it also retains the selected Vulkan FP16/FP32 storage,
shared Full+Lite context and ordinary dependency barriers; these do not change the
fixed reduction order. Timing-based profiles, adaptive partitioning, resident GPU
optimizer and alternate packed arithmetic modes remain disabled in deterministic mode.

Old engine versions can use a more conservative execution policy. The same seed
need not produce identical results across software versions or precision settings.
The saved model and optimizer state remain usable, but retrain with the same version
when exact comparisons with previous runs are required.

Use this mode to compare settings with the same recordings, split, seed, batch size
and training budget. Different architectures have different initial weights even
with the same seed. Verify promising configurations over several seeds and datasets;
repeatability does not itself improve generalization. Bitwise reproducibility is
limited to supported operations within the same hardware/software environment,
not across PyTorch/CUDA versions or CPU/GPU/Metal backends. See the
[PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.10/notes/randomness.html).

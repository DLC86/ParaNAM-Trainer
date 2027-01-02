# `.pnam` file specification and change log

**ParaNAM Trainer / PNAM Player — model file format 1.0.0**

Reference implementation review: 29 December 2026.

This document describes the parametric neural audio model exchange format used by ParaNAM Trainer and PNAM Player. It is intended for developers of trainers, model editors, converters, and playback runtimes. It follows the organization of the [NAM model file specification](https://neural-amp-modeler.readthedocs.io/en/latest/model-file.html), but describes the parametric schema independently of the stock NAM schema.

**Status:** implementation-derived specification, not a new file-format revision. The words *must* and *should* describe interoperable files and recommended reader behavior, respectively. Training configuration files, checkpoints, and optimizer state are not PNAM model files.

## 1. The current specification

A native PNAM file is a JSON object, normally stored with the extension `.pnam`. It represents a mono audio model with adjustable controls; stereo playback can instantiate separate histories for left and right channels. Both the neural topology and the trained numerical data are self-contained.

| Root member | JSON type | Meaning |
| --- | --- | --- |
| `version` | string | Native parametric schema version, currently `"1.0.0"`. |
| `architecture` | string | Architecture identifier, used to select the decoder. |
| `config` | object | Architecture-specific topology and parameter definitions. |
| `weights` | array of numbers | Flat, architecture-specific numerical stream. |
| `sample_rate` | number, optional | Native model sample rate in Hz. Write the actual rate; omission is interpreted as unknown by Core and assumed to be 48 kHz by PNAM Player. |
| `metadata` | object, optional | Descriptive information, measurements and training provenance. |
| `extensions` | object, optional | Additional processing stages, notably `linear_volume` (section 8). Not part of the neural weight stream. |

JSON object member order, indentation and whitespace have no semantic meaning. **Array order is significant.** Serialized weights are numbers, not a byte array, base64 string, tensor dictionary, or a compressed checkpoint. The reference implementations generally use float32 for neural weights and arithmetic. Recent writers compact float32 weight literals without losing their float32 round-trip value; non-weight fields and higher-precision values introduced by export hooks retain their precision. Use finite numbers; reject NaN, infinity, impossible tensor dimensions or excessive allocation sizes.

### 1.1 Versioning

The parametric namespace is distinct from stock NAM 0.x. Application versions (e.g. ParaNAM Trainer 0.10.x or PNAM Player 0.6.2) are not the version stored in the model. The Python exporter and the C++ version checker both define the native parametric version as `1.0.0`.

For standalone registered parametric architectures the Core checker accepts 1.0.0, grades later 1.0.x patches as partially supported, and rejects other major/minor versions. The current dual-size branch selector is stricter: it explicitly requires the string `"1.0.0"`. Do not assume that a greater version is compatible merely because a generic JSON parser accepts it. The separate Faverooo dialect (section 11) uses an **integer** version and a different root structure.

### 1.2 Architecture identifiers

| Identifier | Meaning | Current export / playback |
| --- | --- | --- |
| `ParametricSlimmableContainer` | Packed Lite and Full parametric models | Canonical dual-width export; both branches must use the same child architecture. |
| `HyperWaveNet` | Audio WaveNet whose parameters are modified by a hypernetwork | Current single-width HyperWaveNet A2 export; also legacy non-A2 HyperWaveNet models. |
| `FiLMA2` | Audio A2 with control-dependent affine modulation | Current single-width FiLMA2 Linear or Neural; also a container child. |
| `HyperA2` | Historical name for a dual-width HyperWaveNet container | Read compatibility; migrate to the canonical container name. |
| `ConcatWaveNet` | WaveNet conditioned by concatenated control channels | Legacy playback schema, not a current desktop training choice. |
| `ConcatLSTM` | LSTM conditioned by concatenated control channels | Legacy playback schema. |
| `ParametricOutputGain` | Historical wrapper for measured linear output attenuation | Read compatibility; use the optional extension for new exports. |
| `WaveNet`, `SlimmableContainer` | Stock static NAM architectures | Static baking outputs, not native live-control PNAM architectures. |

The filename extension is not an architecture discriminator. In particular, PNAM Player also loads stock NAM files and the Faverooo PNAM dialect. See [T1], [T2], [P1], [C1].

## 2. Parametric controls

The neural controls are defined by a nonempty ordered array, `config.params`. The top-level array of a dual-width container and the two child arrays must be identical for current Core playback, after any indexed-switch compatibility normalization.

| Member | Type | Semantics |
| --- | --- | --- |
| `name` | string | Nonempty unique control name. |
| `min`, `max` | number | Physical/model control range; finite, with min strictly less than max. |
| `default` | number | Nominal raw setting, within the inclusive range. |
| `type` | string | `continuous` (default when absent in Core) or `switch`. |
| `step` | positive number or null, optional | Capture-planning increment for a continuous control; not neural quantization. |
| `avoid_zero` | boolean, optional | Capture-planning flag; no inference effect. |
| `index` | nonnegative integer, optional | Display position, not input position. |
| `options` | array, switch only | Canonical indexed switch options. |
| `enum_names` | array of strings or null, legacy | Switch labels in **neural value** order; absent or null for continuous controls. |

A knob supports arbitrary real settings in its defined range. Ranges need not be 0–10 and can be bipolar. Do not silently substitute a generic 0–1 or 0–10 range. Changing a trained range changes how its neural input is encoded; it is not equivalent to editing a display label. Training capture increments and avoided positions do not constrain the interpolation at inference time.

### 2.1 Continuous controls

Example:

```json
{
  "name": "Gain",
  "type": "continuous",
  "min": 0.0,
  "max": 10.0,
  "default": 5.0,
  "step": 0.5,
  "avoid_zero": false,
  "index": 1
}
```

The encoded input for a raw value `v` is:

```text
e = 2 * (v - min) / (max - min) - 1
```

The minimum, midpoint and maximum map to -1, 0 and +1 respectively. This is signed min-max normalization, not an adjustable taper stored in the file. The reference hypernetwork encoder does not clamp continuous values in this formula; hosts should constrain their controls to the declared physical range. The static bake path explicitly rejects out-of-range settings.

### 2.2 Switches

A switch has N distinct positions, N >= 2. Its minimum is 0, maximum N-1, and its default is an integer neural position. Names must be unique and nonempty. The canonical representation separates the stable neural value from the displayed position:

```json
{
  "name": "Channel",
  "type": "switch",
  "min": 0,
  "max": 2,
  "default": 1,
  "index": 0,
  "options": [
    {"name": "Clean", "value": 0, "index_sw": 2},
    {"name": "Crunch", "value": 1, "index_sw": 0},
    {"name": "Lead", "value": 2, "index_sw": 1}
  ],
  "step": null,
  "avoid_zero": false
}
```

Both `value` and `index_sw` independently form permutations of 0 through N-1. The example displays Crunch, Lead, Clean; Crunch is still neural value 1. The option array itself is normally emitted in value order; readers should use the explicit values.

A switch is encoded as an N-element **one-hot vector**: entry v is 1, all others are 0. Never normalize the integer switch index to a single continuous scalar and never use the displayed position as the neural index.

The legacy equivalent in neural order is:

```json
{
  "name": "Channel",
  "type": "switch",
  "min": 0,
  "max": 2,
  "default": 1,
  "enum_names": ["Clean", "Crunch", "Lead"]
}
```

Legacy files cannot express a separate visual order. PNAM Player translates indexed options to temporary `enum_names` ordered by value before constructing Core DSP, while retaining the original visual mapping for the UI. If both representations exist, their neural names must agree.

### 2.3 Neural input order and dimension

Concatenate the encoded components in the order of `config.params`, **not** by sorting on `index` or name. If there are continuous knobs and switches of cardinalities N1, N2, …, the encoded dimension E equals the number of knobs plus the sum of those cardinalities.

Example: neural array [Gain, Channel] from the examples above, with Gain=7.5 and Channel=Crunch (1), yields [0.5, 0, 1, 0]. The display order [Channel, Gain] changes none of these numbers.

When display indices are supplied, every neural control must have a valid distinct index covering the display sequence, together with the Linear Volume index when present. Without display indices, retain the legacy ordering. The extra volume control is inserted into the host control list and removed before passing the neural vector to inference.

**Safe edits:** rename controls or switch labels, change defaults within range, and modify display indices without permuting neural arrays or remapping switch values. Propagate edits to every child copy. Editing metadata does not retrain the model; measured loudness may no longer correspond to a newly edited nominal setting. See [T3], [T4], [P2], [C2].

## 3. A2 audio topology

The current HyperWaveNet A2 and FiLMA2 branches use the stock A2 audio network, with one layer array, mono input and condition input, 23 residual layers, an ungated activation, residual 1x1 projections and a 16-tap output head rechannel convolution.

| | Lite | Full |
| --- | ---: | ---: |
| `channels` | 3 | 8 |
| `bottleneck` | 3 | 8 |
| Residual layers | 23 | 23 |
| Audio receptive field | 6347 samples | 6347 samples |
| Base serialized weight count (including head scale) | 1871 | 12146 |
| FiLM coefficient width | 138 | 368 |

The receptive field is 1 + sum((kernel_size - 1) × dilation) + 15, counting the output head. At 48 kHz this corresponds to approximately 132.2 ms of input history, **not** a lookahead latency of 132.2 ms.

```text
kernel_sizes = [6,6,6,6,6,6,6, 6,6,6,6,6,6,6, 15,15, 6,6,6,6,6,6,6]
dilations    = [1,3,7,17,41,101,239, 1,3,7,17,41,101,239, 1,13, 1,3,7,17,41,101,239]
```

The original A2 activation is LeakyReLU (negative slope 0.01). Trainer 0.10.1 adds experimental acoustic FastTanh, serialized using the NAM activation name `Fasttanh`. It changes the activation but not tensor counts or the conditioner activation. Verify runtime activation support; do not substitute LeakyReLU or the exact mathematical tanh for a selected Fasttanh implementation.

The exported WaveNet config has `layers`, `head` (null for A2's separate optional post-head), and `head_scale`. The A2 layer-array `head` object is not the same as the root `head`. The layer-array includes `input_size`, `condition_size`, `channels`, `bottleneck`, `kernel_sizes`, `dilations`, `activation`, `head`, `layer1x1`, grouping and gating fields, and may explicitly serialize inactive stock WaveNet feature flags. Preserve the stock NAM representation rather than inferring a generic WaveNet solely from width.

### 3.1 Exact flat A2 base-weight order

Let C denote channels and K_l the kernel length of layer l. Every tensor is flattened in C/PyTorch row-major order (last dimension varies fastest). The stream is independent of host Eigen matrix storage and SIMD layout.

| Sequence | Shape | Number of floats |
| --- | --- | ---: |
| Input rechannel weight | [C, 1, 1] | C |
| For every layer l=0..22, in order: | | |
| — Dilated convolution weight | [C, C, K_l] | C² K_l |
| — Dilated convolution bias | [C] | C |
| — Audio input mixer weight (no bias) | [C, 1, 1] | C |
| — Residual 1x1 convolution weight | [C, C, 1] | C² |
| — Residual 1x1 convolution bias | [C] | C |
| Head rechannel convolution weight | [1, C, 16] | 16C |
| Head rechannel bias | [1] | 1 |
| Output head scale | scalar | 1 |

A layer's segment length is C²(K_l+1)+3C. The exact branch-local starting offset of layer l is C + sum of all preceding layer segment lengths. For an individual dilated kernel weight use offset + ((out*C+in)*K_l+tap). PyTorch Conv1d is cross-correlation with the temporal kernel ordered oldest-to-newest in its causal window; dilation controls tap spacing, not serialization order.

The base total is `B(C) = 179*C*C + 86*C + 2`. The final scalar mirrors the exported config head scale. Maintain consistency between the two: optimized audio runtime and export logic can read the trailing weight directly. The HyperWaveNet delta map does not target this scalar.

For inference, feed the original mono audio as the WaveNet conditioning input, not the knob vector. For each layer form the dilated convolution plus audio input mixin, activate, accumulate the activated feature into the head path and apply the residual projection to continue the residual stream. Apply the 16-tap head rechannel and final scale. Use the stock NAM WaveNet implementation for detailed causal history, padding and activation semantics. See [T5], [T6], [C3].

## 4. Packed parametric container

The canonical dual-size architecture is `ParametricSlimmableContainer`. Its root config contains:

- `params`: ordered neural controls.
- `size`: nominal selected width, `"lite"` or `"full"`.
- `head_scale`: root head-scale reference.
- `hypernet`: hypernetwork recipe for HyperWaveNet containers, without the child-specific delta map; **or**
- `conditioning`: `"linear"` or `"neural"` for FiLMA2 containers.
- `submodels`: exactly two descriptors in Lite, then Full order.
- Optional `activation` for a non-default acoustic activation.

Each child descriptor contains the following fields:

| Member | Meaning |
| --- | --- |
| `name` | `lite` or `full`. |
| `max_value` | 0.5 for Lite, 1.0 for Full. |
| `architecture` | `HyperWaveNet` or `FiLMA2`. Both children use the same identifier. |
| `config` | The complete standalone branch config including its copy of `params`. |
| `weight_offset` | Zero-based offset into the root weight array, measured in **numbers**, not bytes. |
| `weight_count` | Total number of base plus conditioner values in the branch. |
| `base_weight_count` | Length of the ordinary WaveNet prefix, including its head-scale scalar. |
| `metadata` | Optional branch-specific measurements such as `loudness` and `gain`. |

For total Lite length L and Full length F, Lite begins at 0, Full at L; the root weights array has length L+F. No gaps, overlapping ranges, trailing values or nested leaf weight arrays are allowed in this container. In contrast, stock static `SlimmableContainer` uses complete child model objects and an empty root weights array.

Select the desired branch before initializing DSP. Copy its config and architecture, slice the root array, preserve sample rate and root calibration metadata, and select the appropriate branch loudness. PNAM Player normally defaults to Full and stores its own size setting in the host session. Do not execute both widths or interpolate audio weights between widths. A normalized size selector historically uses values below 0.5 for Lite and values at or above 0.5 for Full; the native player explicitly selects a branch.

HyperWaveNet A2's two trained branches are independent. In FiLMA2, Lite and Full are nested shared-width models; the exported Lite branch contains the appropriate channel prefixes of Full's audio weights and conditioner readout, yet remains independently decodable. Only-Lite and Only-Full jobs export standalone `HyperWaveNet` or `FiLMA2`, not a malformed one-child container; the selected branch is extracted and its metadata preserved. See [T1], [T5], [C4].

## 5. HyperWaveNet (including HyperWaveNet A2)

HyperWaveNet implements a control-conditioned weight generator. A small dense neural network receives the encoded controls e and produces deltas for selected audio tensors. The audio model is a standard WaveNet with realized weights W(e):

```text
W(e) = W_base + DeltaW(e)
```

This is not a bank of static NAM files with output crossfading. The learned function can generate weights for control combinations absent from training; accuracy depends on the capture dataset and training.

### 5.1 Branch config

A branch extends stock WaveNet config by adding `params` and `hypernet`. The latter contains:

| Key | Meaning |
| --- | --- |
| `hidden_sizes` | Array of positive hidden widths (empty means a direct linear readout). |
| `activation` | NAM activation name or activation config for hidden layers; Core defaults to ReLU. |
| `mode` | `full` or `low_rank`; unrelated to A2 model size. Core's legacy default is low_rank. |
| `rank` | Positive requested rank for low-rank mode. |
| `selector` | Optional training-side tensor selection, with include/exclude names or suffixes. |
| `delta_map` | Required ordered target list defining inference layout; do not reconstruct it by guessing from selector names. |

Each entry in the delta map holds `name`, `mode`, `numel`, and `export_offset`. A full target consumes `numel` consecutive readout coefficients. A low-rank target additionally holds `rank`, `out_features` and `rest_features`. These describe the target tensor reshaped to [out_features, rest_features]. The target readout width is rank × (out_features + rest_features), and numel = out_features × rest_features. Training caps rank to the dimensions and uses full mode for degenerate matrices or vectors. The mode on **each entry** governs decoding, even within a low_rank hypernetwork.

Example of a valid full target for the Lite input rechannel tensor (offset zero):

```json
{
  "name": "_layer_arrays.0._rechannel.weight",
  "mode": "full",
  "numel": 3,
  "export_offset": 0
}
```

A 3-by-3 residual weight tensor with rank 2 consumes 12 readout coefficients for its 9 audio weights. Its offset is the exact layer offset plus the preceding convolution, bias, and input mixer counts. Target name is informational for the C++ delta application; the offset and shape determine the actual slice. The Python exporter derives offsets by walking the audio template's named parameters. Validate that targets do not overrun the base or overlap other targets; the final head-scale slot is not a neural parameter.

### 5.2 Exact conditioner serialization

A branch's stream is:

```text
[stock WaveNet base weights, including head scale]
[hidden layer 0 weight, hidden layer 0 bias]
...
[hidden layer M-1 weight, hidden layer M-1 bias]
[final readout weight]
[final readout bias]
[anchor vector]
```

Let E be the encoded dimension, hidden widths h1 through hM, h0=E, and D the sum of readout widths over delta_map entries. Let H=hM (or E if M=0). Each dense weight matrix shape is [out, in], row-major; each bias is a vector of length out. The final matrix is [D,H], bias and anchor are each length D. The state length is:

```text
S = sum_i (h_i*h_(i-1) + h_i) + D*H + 2*D
branch weight_count = B + S
```

The offset of each target in the readout is the sum of preceding target readout widths, which is **not** generally the same as its audio export offset. Always consume the anchor vector, including in all-full mode.

Evaluate the hidden layers with the declared activation and the final affine readout without an output activation. For a full entry add the appropriate segment directly to the base slice; ignore its anchor values. For a low-rank entry add the corresponding anchor segment to the raw readout, split into U=[out_features,rank] and V=[rank,rest_features] (both row-major), multiply U×V and add the flattened product to the base slice. The preserved anchor supplies the exact learned factor baseline; do not re-seed or randomize it at inference.

Read and validate the entire conditioner state, initialized once per model. The C++ implementation uses the same matrix order, state counts, signed min-max/one-hot encoding and target math. Neither hidden activation nor low-rank mode is an audio architecture identifier. See [T7], [C5].

### 5.3 Legacy general HyperWaveNet

The original HyperWaveNet format can contain a more general stock WaveNet topology. Do not assume every standalone HyperWaveNet is A2: derive its base layout from its actual layer configuration and use the exact stock WaveNet export sequence for each layer array. That sequence is input rechannel, each layer's convolution and bias, input mixer, optional residual projection and optional head projection, enabled stock FiLM tensors in the exporter-defined order, layer-array head rechannel; then any separate post-head and the trailing head scale. The nested `condition_dsp` path is not a supported current HyperWaveNet conditioning target; the reference loader rejects it rather than applying ambiguous offsets.

The target stream and dense conditioner serialization remain as described above; A2 counts apply only to A2-shaped children.

## 6. FiLMA2 Linear and Neural

FiLMA2 uses the same stock A2 base but generates two affine coefficients per channel, per residual layer, instead of an independent delta for every audio weight. It implements feature-wise linear modulation (FiLM).

In a child config, the corresponding discriminator is:

```json
{
  "film": {"conditioning": "neural"}
}
```

Use `"linear"` for the linear conditioner. These are **not** separate root architecture strings. Both use `"FiLMA2"` as a leaf architecture.

### 6.1 Coefficient generation

For E encoded controls and width C, D = 23*C*2. Readout order is [layer][output channel][gamma_delta, beta], with beta varying fastest.

- Linear: one dense affine map from E to D, no hidden activation.
- Neural: dense E → 16, ReLU, dense 16 → D; no final activation.

The learned affine transform is gamma = 1 + gamma_delta, beta = beta. The +1 is important: zero readout produces identity modulation.

For each layer and output channel o, let the original dilated convolution be K, its bias b, and mono input-mixer weights M. Fold the coefficients into the audio weights:

```text
K'[o,:,:] = gamma[o] * K[o,:,:]
b'[o]     = gamma[o] * b[o] + beta[o]
M'[o,:,:] = gamma[o] * M[o,:,:]
```

Equivalently apply gamma and beta to the sum of convolution, bias and the mono audio input mixin immediately before the acoustic activation. Do **not** modulate input rechannel, residual projection, head weights or head scale. In particular, adding beta after the activation is not equivalent.

### 6.2 Exact FiLMA2 state order and counts

The base prefix is the same B(C) stream as section 3.1. The rest is:

| Linear | Neural |
| --- | --- |
| Readout weight [D,E] | Hidden weight [16,E] |
| Readout bias [D] | Hidden bias [16] |
| Reserved zero anchor [D] | Readout weight [D,16] |
| — | Readout bias [D] |
| — | Reserved zero anchor [D] |

All matrices are row-major. The reserved anchor is physically present and must contain only zeros. Core requires exact lengths and finite values and rejects a nonzero anchor. Its readout uses the same dense state reader as HyperWaveNet with one full target, but does not use a serialized hypernet.delta_map.

```text
Linear: S = D*E + 2*D
Neural: S = 16*E + 16 + 18*D
weight_count = B(C) + S
```

Examples for a single knob and a three-position switch (E=4):

| Variant | Lite state | Lite total | Full state | Full total | Packed total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear | 828 | 2699 | 2208 | 14354 | 17053 |
| Neural | 2564 | 4435 | 6704 | 18850 | 23285 |

In a dual-size Neural file, Lite begins at 0 and Full at 4435 for this example. The root length is 23285. Different control cardinalities change the count.

### 6.3 Shared widths

FiLMA2 trains nested widths: Lite takes the first three output channels and, where a tensor has an input-channel dimension, its first three input channels, from the Full audio base. The input and output mono dimensions remain mono. Its readout retains the first three channels *within each layer's* [layer,8,2,...] block; do not take a contiguous prefix of the entire Full readout. The hidden network is shared. Each exported child gets its own complete copy of the conditioner state, including the reserved zeros. Python dual-size import validates the shared-weight relationship rather than treating arbitrarily independent FiLMA2 branches as a training checkpoint.

Native training uses the same layout: it slices the shared audio base and readout per width, then concatenates the exported branches. This is distinct from independently trained HyperWaveNet A2 branch weights. See [T8], [T9], [C6].

## 7. Runtime inference and control transitions

At initialization validate the schema, select width, load the native sample rate and initialize default raw values. Encode controls, evaluate the conditioner, materialize the effective audio weights, and process the causal audio network. Retain the immutable base weights so every subsequent update starts from W_base, not from already modified weights. Retain audio histories across block boundaries and ordinary control updates.

For fixed controls, a parametric model is equivalent to its corresponding baked WaveNet (subject to normal implementation-specific floating-point differences). Moving controls are a different case. Current PNAM Player uses one running network per audio channel, regenerates supported HyperWaveNet/FiLMA2 weights at intervals of 100 ms of model time, and performs a linear sample-wise 100 ms interpolation of kernel weights to the new target. For FiLMA2, the affine fold is linear in gamma_delta and beta, so interpolation of folded coefficients has the equivalent mathematical effect. The player does not crossfade two audio outputs for ordinary control moves. A player may implement a different update policy; the native JSON format does not encode the cadence or ramp duration.

Use the model sample rate for time constants and causal dilation interpretation. The current player can resample and optionally oversample via its DSP layer; these are player settings, not PNAM fields. The 0.6.1/0.6.2 runtime uses multiple native-rate phase histories when oversampling; the file does not need modified kernels or a different sample_rate to enable it. Loading a new width, model or oversampling setting entails a different prepared DSP state and is not ordinary knob interpolation.

For DSP correctness test the fixed-control model first at its native rate with external IR, calibration, DC blocker, oversampling and manual gains disabled, and only then compare live controls with transition policy accounted for. See [P1], [P2], [C5], [C6].

## 8. Linear Volume extension (measured output attenuator)

Some hardware controls behave as output-only linear attenuators, independently of the nonlinear audio circuit. ParaNAM Trainer can separately measure this response instead of teaching the neural model an extra control dimension. The neural captures use the maximum-volume reference; the separately measured curve is applied as a scalar multiplier **after** the neural audio model.

The canonical root member is `extensions.linear_volume`. This is not a member of `metadata`, is not part of `config.params`, and does not change the encoded dimension, weight count, delta map or branch offsets. Do not confuse it with a user-facing master/output trim or an ordinary neural knob named Volume.

### 8.1 Exact JSON schema

```json
{
  "extensions": {
    "linear_volume": {
      "schema_version": 1,
      "name": "Volume",
      "min": 0.0,
      "max": 10.0,
      "default": 5.0,
      "index": 2,
      "reference": 10.0,
      "interpolation": "pchip",
      "points": [[0.0, 0.0], [10.0, 1.0]],
      "segments": [
        {
          "left": 0.0,
          "right": 10.0,
          "coefficients": [0.0, 0.0, 0.1, 0.0]
        }
      ],
      "smoothing_ms": 5.0
    }
  }
}
```

This illustrative curve is linear in amplitude, deliberately simple enough to check algebraically; measured controls normally use multiple nonlinear segments.

| Field | Role |
| --- | --- |
| `schema_version` | Integer 1, independent of the model file's string version. |
| `name` | Nonempty unique displayed control name; not a neural control name. |
| `min`, `max`, `default` | Finite raw range and default within it. |
| `index` | Integer insertion/display position, 0..neural control count, coordinated with neural `index` values. |
| `reference` | Maximum reference control setting used by the trainer. |
| `interpolation` | String `pchip`: shape-preserving piecewise cubic Hermite interpolation. |
| `points` | Ordered pairs [raw value, linear amplitude ratio], not dB. |
| `segments` | One interval per consecutive pair of points. |
| `left`, `right` | Raw x coordinates bounding each segment. |
| `coefficients` | Four finite cubic coefficients in descending degree order. |
| `smoothing_ms` | Trainer writes 5.0; current Player uses a fixed 5 ms time constant, rather than reading arbitrary values from the field. |

The loader requires 2–65 points, increasing x coordinates, first x=min, last x=max, finite monotonic nondecreasing gains in [0,1], and final gain equal to 1 within tolerance. The minimum gain need not be zero. There must be exactly N-1 segments, with endpoints equal to the corresponding point x values. The test for each segment validates endpoint agreement (1e-6) and a nonnegative derivative up to numerical tolerance (including interior extrema of the derivative). The exporter derives the curve from measured RMS attenuation with waveform-linearity verification, using monotone PCHIP; its format is not a table of evenly spaced dB gains.

### 8.2 Evaluation and processing

For control value x, clamp to [min,max], choose the interval containing x, and set t=x-left. For coefficients [a,b,c,d]:

```text
g(x) = clamp(((a*t + b)*t + c)*t + d, 0, 1)
y_out[n] = g_smoothed[n] * y_neural[n]
```

The current Player uses an exponential one-pole smoother, independently of its neural weight ramp:

```text
alpha = 1 - exp(-1 / (0.005 * sample_rate))
g_smoothed[n] = g_smoothed[n-1] + alpha * (g_target - g_smoothed[n-1])
```

Here sample_rate refers to the output path's processing rate as supplied to the gain smoother. This is a time constant, not a linear fade completing after exactly 5 ms. Initialize to the gain at the nominal value. If no extension exists, the gain stage is unity. When baking at a fixed control setting, use the evaluated steady-state ratio, not the transient smoothed state.

A reader that ignores the extension loses the output-only control and plays the neural model at its maximum-volume reference. If a reader lacks extension support it should report this limitation rather than claim complete equivalence.

### 8.3 Historical wrapper and migration

Older exports use `architecture: "ParametricOutputGain"` with the following config structure (fragment):

```json
{
  "base_architecture": "HyperA2",
  "base_config": {},
  "output_gain": {
    "schema_version": 1,
    "name": "Volume",
    "min": 0,
    "max": 10,
    "default": 5,
    "index": 2,
    "reference": 10,
    "interpolation": "pchip",
    "points": [[0, 0], [10, 1]],
    "segments": [{"left": 0, "right": 10, "coefficients": [0, 0, 0.1, 0]}],
    "smoothing_ms": 5
  }
}
```

The empty base_config above is a placeholder for the full historical neural config, **not** a loadable model. The weights live at the original wrapper root. To migrate, set root architecture to base_architecture (rename HyperA2 to ParametricSlimmableContainer when appropriate), root config to base_config and extensions.linear_volume to output_gain. Preserve weights, rate and metadata. No retraining or reordering is needed. The historical wrapper loader explicitly permits HyperA2, HyperWaveNet and ParametricSlimmableContainer; the modern extension is independent of the neural architecture routing and also works for supported standalone FiLMA2 playback. Reject conflicting duplicate extensions. See [T4], [T10], [P3].

## 9. Metadata, calibration and output normalization

Metadata is distinct from the learned model parameters. Optional metadata should survive conversion or harmless editing unless a field becomes invalid. Model audio behavior is defined by the weights, topology, encoded controls and supported DSP extensions, not by product-name strings.

| Optional metadata member | Meaning |
| --- | --- |
| `date` | Object with integer year, month, day, hour, minute, second. |
| `name` | Model display name. |
| `modeled_by` | Author. |
| `gear_make`, `gear_model` | Manufacturer, device identification. |
| `gear_type` | NAM gear class (amp, pedal, pedal_amp, amp_cab, amp_pedal_cab, preamp, studio). |
| `tone_type` | NAM tone category (clean, overdrive, crunch, hi_gain, fuzz). |
| `notes` | User-provided descriptive string. |
| `input_level_dbu` | Analog input reference corresponding to a full-scale digital sine peak during capture. |
| `output_level_dbu` | Analog capture-return reference corresponding to a full-scale digital sine peak. |
| `input_z` | Optional positive finite input impedance in ohms (not kΩ, not dB); omitted if unspecified. |
| `loudness` | Measured model output level in dB using the standardized reference stimulus. |
| `gain` | NAM compression/gain heuristic, generally 0–1, not the input gain or output trim. |
| `training`, `paranam_training` | Training metrics and provenance, if supplied. |

Example:

```json
{
  "name": "Example amplifier",
  "modeled_by": "Example author",
  "gear_type": "amp",
  "tone_type": "crunch",
  "input_level_dbu": 12.0,
  "output_level_dbu": 12.0,
  "input_z": 1000000,
  "loudness": -22.5,
  "training": {
    "validation_esr_full": 0.007,
    "validation_esr_lite": 0.013,
    "train_esr_full": 0.005,
    "train_esr_lite": 0.01,
    "epoch": 200,
    "epoch_full": 200,
    "epoch_lite": 195,
    "optimizer": "Adam"
  }
}
```

Values are illustrative, not measurements from a supplied model. Parametric ESR fields are width-specific; ESR is an error-to-signal energy ratio, not a dB value. New parametric exports omit the ambiguous generic `validation_esr`, `validation_reference` and `validation_esr_mean` fields used in static/older metadata. Single-width exports retain only the trained width's fields and record `a2_flavor`. Training metadata may include `backend`, `waveform_loss`, `mrstft_weight`, `advanced_training` and intermediate checkpoint flags. If another producer already stores a non-dictionary `training` member, ParaNAM writes its summary to `paranam_training` instead. These fields are descriptive, not required to run DSP.

### 9.1 Loudness

Since ParaNAM Trainer 0.9.6, the reference algorithm follows upstream NAM's standardized 1.75 s train of seven 250 ms instrument-shaped pink-noise bursts from -39 to -15 dBFS RMS. The output is K-weighted (BS.1770), burst edges are excluded, and the per-burst dB levels are averaged with a +3 dB calibration offset. Use the reference WAV and measurement implementation for numerical compatibility, not a conventional integrated program-LUFS meter.

Parametric measurements use nominal neural controls. The optional Linear Volume attenuator retains the maximum-volume reference; the volume default does not redefine the neural loudness measurement. Earlier files use the older loudness algorithm, and are not rewritten when loaded by a new player. There is no separate automatic file-format bump for the loudness measurement change.

For a packed model, root loudness/gain describe the highest available trained width; the branch metadata can provide its own values. PNAM Player prefers finite selected-child loudness, otherwise root loudness. Input/output calibration and gear type always come from the root, not from child overrides. Editing a default or baking at a different setting can make inherited measurement metadata stale; recompute measurements if distributing a newly calibrated static model.

### 9.2 Reference player calibration

Let I be the interface input reference in dBu corresponding to digital full-scale and O be the playback reference in dBu. The reference player's correction gains in dB are:

```text
input correction  = I - metadata.input_level_dbu
normalized output = -18 - selected_loudness
calibrated output = metadata.output_level_dbu - O
raw output        = 0 dB correction
```

Input correction only applies when calibration is enabled and model input reference is present. The output mode is independent of input correction. Auto chooses Normalized for amp, pedal_amp, amp_cab and amp_pedal_cab, and Calibrated otherwise; for Faverooo models exported output_trim_db takes precedence in Auto. Missing required metadata produces no correction. The player retains legacy output reference fallback fields `return_level` and `return_level_dbu` when standard output calibration is absent. Convert corrections to amplitude gain with 10^(dB/20).

Do not treat input_z as a digital EQ, or force input/output levels to arbitrary defaults. Calibration, interface gain, and model normalization are host processing. The engine does not simulate pickup loading merely from an impedance metadata string/number.

### 9.3 Dataset scaling compensation

When training normalizes targets by a shared factor s, the exported neural model is adjusted by 1/s so that it reproduces the captured level instead of the normalized dataset level. The Python export hook updates both the config head_scale and the last value of each branch base stream, and adjusts corresponding loudness metadata. Native finalization measures the selected exported state and compacts serialized weights. Do not apply 1/s again in a playback implementation; it is already baked into the file. Explicit Train calibration metadata overrides capture-derived values without rewriting historical captured data or neural weights. See [T11], [T12], [P2].

## 10. Static NAM baking

Baking creates an ordinary static NAM at one supplied control setting without retraining. The resulting model is no longer adjustable. The correct procedure is:

1. Validate source and resolve neural raw values in array order, using stable integer switch values.
2. Select a branch, or iterate both widths for a packed export.
3. Encode controls exactly as in section 2.
4. Materialize HyperWaveNet base + decoded deltas, or fold FiLMA2 as in section 6.
5. Keep the ordinary base-sized WaveNet stream; remove parametric configuration fields (`params`, `hypernet` or `film`).
6. Set architecture to `WaveNet` and use the stock NAM schema version (current baked format 0.7.0).
7. If Linear Volume is present, evaluate its gain and multiply the head scale in both config and final weight slot. Do not carry the volume extension into the baked neural model.
8. For two widths, write a stock `SlimmableContainer` with `config.submodels` containing two objects, each with `max_value` and a complete child NAM under `model`, in ascending threshold order. Root weights are empty. For a single width, write the one WaveNet NAM.
9. Preserve native sample rate and appropriate metadata, validate that the result loads, and write atomically.

PNAM Player records optional static-export provenance under `metadata.nam_parametric_plugin.static_export`: `schema_version`, `source_file`, `source_architecture`, `controls` (name, type, raw value, plus label for a switch), and `variants` for dual-size exports. The Linear Volume path records the evaluated `output_gain` in the relevant baked leaf metadata.

External cab IR, manual Input/Output Gain, interface calibration and runtime oversampling are not baked into the model. Stock NAM loader support is still needed for the resulting WaveNet topology and activation; older A1-only engines may not support A2. The reference player does not offer static export for Concat models or Faverooo PNAM v1.

Caution: Python import of an arbitrary external HyperWaveNet model requires compatible target names/selector as well as consistent weight layout; the C++ loader relies on serialized offsets for its application. Use the original reference exporter when creating new files rather than arbitrarily constructing precision-sensitive tensors. See [T13], [P2], [P4], [C6].

## 11. Legacy and other PNAM dialects

### 11.1 Historical native models

- `HyperA2`: same two-slice layout as the canonical HyperWaveNet container. Current reader supports either architecture name; renaming alone does not affect the sound.
- Legacy enum_names: convert to indexed options with value and index_sw both equal to the original position, unless explicit display information is available.
- `ParametricOutputGain`: migrate as in section 8.3.
- Original standalone HyperWaveNet: retain full original WaveNet topology and delta map.
- `ConcatWaveNet`: feeds the encoded control vector as channels alongside the input audio. The underlying WaveNet config and flat weights are serialized using stock WaveNet order. For this architecture the first network input includes 1+E features; do not treat controls as hypernetwork inputs.
- `ConcatLSTM`: recurrent input is audio followed by the E encoded control features. `config` contains `hidden_size`, `num_layers`, `train_burn_in`, `train_truncate` and `params`. For each cell, serialize in order the row-major [4H,I+H] matrix concatenating input/recurrent weights along columns (gate order input, forget, cell, output), summed input and recurrent bias [4H], initial hidden [H], initial cell [H]. I=1+E for the first layer, otherwise H. Finish with the output head weight [1,H] and bias [1]. Initial hidden/cell values are exported from burn-in on nominal controls and silence; they are part of the model, not an optimizer state. See [T14].

### 11.2 Faverooo ParametricNAM v1 — separate format

Do **not** confuse this with the native version string 1.0.0. PNAM Player 0.5.6 introduced direct compatibility with the Faverooo reference trainer. Dispatch on root `format: "pnam"` and integer `version: 1`. Its main members are `amplifier` (name), `base_nam` (complete stock A1 WaveNet model), `controls` and `film_linear`. Optional `output_trim_db` is bounded to [-24,24] by the reviewed reader.

A control descriptor includes `id`, `label`, `min`, `max`, `default`, `model_min`, `model_max` and optional positive `capture_step`. The reviewed loader accepts 1–8 continuous controls with unique IDs. Map the raw value linearly to its model_min..model_max range, rather than using native PNAM normalization unconditionally.

`film_linear` holds entries in actual layer-array/layer order, each containing nested `scale` and `shift` matrices [audio channels, control count] and a `bias` vector [audio channels]. The base is a valid stock mono A1 WaveNet, not a packed A2. The loader rejects unsupported gating, slimmable structures and inconsistent weight/layer counts; use its implementation and the [Faverooo reference project](https://github.com/Faverooo/ParametricNAM-Training) for a dedicated format specification. This dialect is played directly, not translated into FiLMA2. It has block-boundary control updates, no Full/Lite toggle, no static bake support in the reviewed Player, and independent Auto output trim handling. See [C7], [P1].

## 12. Examples and conformance checks

### 12.1 Complete synthetic example generation

The concise JSON examples above are valid snippets of their respective objects, not trained, playable models on their own. The following self-contained Python code writes complete synthetic PNAMs without needing training audio or model weights. It generates a dual-width FiLMA2 Linear or Neural payload, and a simple HyperWaveNet container with one full delta target per branch. The synthetic tensors are intentionally zero so this is a **serialization fixture, not a usable amp capture**. The minimal WaveNet layer configuration follows the native runtime test fixture. For PyTorch training import, prefer the actual trainer's exporter, which emits the expanded stock config and full parameter names.

```python
import copy
import json
from pathlib import Path

params = [
    dict(name="Gain", type="continuous", min=0, max=10, default=5, index=1),
    dict(name="Mode", type="switch", min=0, max=2, default=1, index=0,
         options=[
             dict(name="Clean", value=0, index_sw=2),
             dict(name="Crunch", value=1, index_sw=0),
             dict(name="Lead", value=2, index_sw=1),
         ]),
]
volume = dict(
    schema_version=1, name="Volume", min=0, max=10, default=5, index=2,
    reference=10, interpolation="pchip", points=[[0, 0], [10, 1]],
    segments=[dict(left=0, right=10, coefficients=[0, 0, 0.1, 0])],
    smoothing_ms=5.0,
)

K = [6]*14 + [15, 15] + [6]*7
d = [1, 3, 7, 17, 41, 101, 239]*2 + [1, 13] + [1, 3, 7, 17, 41, 101, 239]
E = 4
assert 1 + sum((k-1)*j for k,j in zip(K,d)) + 15 == 6347

def model(kind):
    hyper = kind == "hyper"
    recipe = dict(mode="full", hidden_sizes=[], activation="ReLU")
    shared = dict(params=copy.deepcopy(params), size="full", head_scale=0.01)
    if hyper:
        shared["hypernet"] = recipe
    else:
        shared["conditioning"] = kind
    entries, weights = [], []
    for name, C, limit in [("lite", 3, 0.5), ("full", 8, 1.0)]:
        B = 179*C*C + 86*C + 2
        layer = dict(input_size=1, condition_size=1, channels=C,
                     bottleneck=C, kernel_sizes=K, dilations=d,
                     activation=[dict(type="LeakyReLU", negative_slope=0.01)]*23,
                     layer1x1=dict(active=True, groups=1),
                     head=dict(out_channels=1, kernel_size=16, bias=True))
        config = dict(layers=[layer], head=None, head_scale=0.01,
                      params=copy.deepcopy(params))
        if hyper:
            arch = "HyperWaveNet"
            D = C
            S = D*(E+2)
            config["hypernet"] = dict(**recipe, delta_map=[
                dict(name="_layer_arrays.0._rechannel.weight", mode="full",
                     numel=C, export_offset=0),
            ])
        else:
            arch = "FiLMA2"
            D = 46*C
            S = D*(E+2) if kind == "linear" else 16*E+16+18*D
            config["film"] = dict(conditioning=kind)
        base = [0.0]*B
        base[-1] = 0.01
        entries.append(dict(name=name, max_value=limit, architecture=arch,
                            config=config, weight_offset=len(weights),
                            weight_count=B+S, base_weight_count=B))
        weights.extend(base + [0.0]*S)
    shared["submodels"] = entries
    return dict(version="1.0.0", architecture="ParametricSlimmableContainer",
                config=shared, weights=weights, sample_rate=48000,
                extensions=dict(linear_volume=copy.deepcopy(volume)))

for kind, expected in [("linear", 17053), ("neural", 23285), ("hyper", 14083)]:
    payload = model(kind)
    assert len(payload["weights"]) == expected
    p = Path("example_" + kind + ".pnam")
    p.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")))
    # Single-width version: select the full child and leave the extension intact.
    child = payload["config"]["submodels"][1]
    start = child["weight_offset"]
    standalone = dict(payload, architecture=child["architecture"],
                      config=child["config"],
                      weights=payload["weights"][start:start+child["weight_count"]])
    Path("example_" + kind + "_full.pnam").write_text(
        json.dumps(standalone, allow_nan=False, separators=(",", ":")))
```

The expected HyperWaveNet packed count in this minimal one-target example is B(3)+18+B(8)+48 = 14083. This is not the default trainer's full-delta target selection: real HyperWaveNet state widths depend on the complete delta map.

### 12.2 Implementer checklist

- Parse JSON and dispatch by dialect, version and architecture. Check all counts before allocation or slicing.
- Verify rates, activation support, topology, parameter definitions, switch permutations and branch copies. Reject malformed or nonfinite weights and invalid extension polynomials.
- Check every contiguous branch offset and count, expected base size and conditioner state length; reject unowned extra weights.
- Compare encoded controls with the example at min, midpoint, max, and every switch index. Reordering the UI must not change the DSP result.
- Verify conditioner matrix order and anchor semantics with nonzero test tensors. Zero-only fixtures cannot detect all transposition mistakes.
- Compare audio from the parametric engine at fixed values against baked static WaveNet output for multiple blocks, both widths and both FiLMA2 modes; include low-rank and full hypernet targets with nontrivial values.
- Test Linear Volume at endpoints, interior segment boundaries and default; check fixed-gain baking, smoother convergence, and absence of an extra neural dimension.
- Test legacy indexed and nonindexed switches, wrapper migration, single-width files, root calibration and child loudness fallback.
- Exercise unsupported schema/architecture, malformed count, missing/duplicate indices and nonfinite numbers.
- Match actual runtime transitions separately from fixed-control weight parity.

The reference test suites include HyperA2 container, switch combination, static export, calibration, control transition and native training checks. They are better numerical conformance references than arbitrary audio recordings. See [T15], [P4].

## 13. Change log

The entries below describe substantive file-format or reader changes, not every application release. Unless specified, the native parametric version remained 1.0.0.

| Milestone | File/reader change |
| --- | --- |
| Original native parametric format | HyperWaveNet, ConcatWaveNet and ConcatLSTM use native parametric controls and architecture-specific flat weights. |
| HyperA2 | Packed Lite/Full HyperWaveNet branches, slice offsets/counts, common controls, two independent base + hypernetwork states. |
| ParaNAM Trainer 0.7.2 | New architecture name ParametricSlimmableContainer; no change to HyperA2 weight order. Legacy output gain wrapper replaced by extensions.linear_volume; display index added. |
| Trainer 0.7.3 | Compatibility rollback: switches emitted using enum_names in neural order; indexed files still accepted; input_z exposed. |
| Trainer 0.7.4 | Canonical indexed switch options with value and index_sw; static A2 uses stock NAM 0.7.0. |
| Trainer 0.8.4 | Model Editor adds safe display/default/label edits and metadata editing, preserving trained neural weights. |
| Trainer 0.9.0 | FiLMA2 Neural and Linear added; shared nested Lite and Full, separate coefficient streams; exact static baking. Compact JSON exports. |
| Trainer 0.9.6 | Official NAM loudness algorithm adopted, with independent per-width metadata; no schema bump. |
| Trainer 0.10.0 | Explicit Train dBu metadata priority and editable model name. |
| Trainer 0.10.1 | Experimental Fasttanh acoustic activation, improved single-width export and per-width checkpoint ESR. |
| Player 0.5.6 | Native Faverooo version-1 compatibility, distinct from the native schema; shared FiLMA2 runtime. |
| Player 0.6.1–0.6.2 | Model oversampling and phase multicore; compact static NAM serialization with float32 round-trip preservation. No new PNAM fields required. |

## 14. Reference implementation sources

The following commit-specific links were used for this implementation review. Branch heads observed through the GitHub connector: ParaNAM Trainer `572e09d543ae03d3e6497ed0fbd8676fd09417ca`, PNAM Player `a112ad3b15e06626105eed4d04c61ea848db04c4`. Shared Core source was reviewed at `e1378ef45458aba1f1df73357fee8df2be9e198f`, the submodule update shown in [Player commit ac44f0e](https://github.com/DLC86/PNAM-Player/commit/ac44f0ea9ccc2b16c14a42c0c6184ed9b3b5cc37). The current Player declares this shared Core dependency in .gitmodules; the final gitlink tree contents (and Trainer's embedded Player gitlink) could not be independently retrieved through the connector. Thus the intended shared dependency is identified, but exact recursive pin identity at both branch heads is not asserted.

**Verification scope:** source comparison of the format-relevant Python exporters, native export path, model editor, C++ loader/conditioner/baker and relevant test fixtures. Direct recursive Git checkout was unavailable in the environment. This is not a claim that every unrelated repository file, third-party numerical library or dependency revision was audited. The included synthetic generator was checked independently for JSON syntax and counts; the full native build and Python–C++ numeric parity suite were not executed here. In particular, compatibility of experimental activations with each released binary should be tested before advertising support.

### ParaNAM Trainer

**[T1] Schema, version and export selection:** [`nam/models/exportable.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/exportable.py), [`nam/models/parametric/_constants.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_constants.py), [`nam/models/parametric/_base.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_base.py), [`paranam/a2_flavors.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/paranam/a2_flavors.py).

**[T2] Architecture registration:** [`nam/models/parametric/__init__.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/__init__.py), [`nam/models/_from_nam.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/_from_nam.py).

**[T3] Control definitions and encoding:** [`nam/models/parametric/_spec.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_spec.py), [`nam/models/parametric/_base.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_base.py).

**[T4] Display annotations and editing:** [`nam/capture/export.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/capture/export.py), [`paranam/model_editor_core.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/paranam/model_editor_core.py).

**[T5] A2 topology and container:** [`nam/models/parametric/_hyper_a2.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_hyper_a2.py), [`docs/hyper_a2.md`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/docs/hyper_a2.md), [`nam/_a2_options.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/_a2_options.py).

**[T6] Audio base serialization:** [`nam/models/wavenet/_wavenet.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/wavenet/_wavenet.py), [`nam/models/wavenet/_layer_array.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/wavenet/_layer_array.py), [`nam/models/wavenet/_conv.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/wavenet/_conv.py).

**[T7] HyperWaveNet target and state serialization:** [`nam/models/parametric/_hyperwavenet.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_hyperwavenet.py), [`nam/models/parametric/_hypernet.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_hypernet.py).

**[T8] FiLMA2 export and inference:** [`nam/models/parametric/_film_a2.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_film_a2.py).

**[T9] Native export and reconstruction:** [`paranam/fast_cpu_training.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/paranam/fast_cpu_training.py), [`paranam/export_metadata.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/paranam/export_metadata.py).

**[T10] Linear Volume measurement and extension:** [`nam/capture/output_gain.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/capture/output_gain.py), [`nam/capture/export.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/capture/export.py).

**[T11] Metadata and loudness:** [`nam/models/metadata.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/metadata.py), [`nam/models/base.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/base.py), [`docs/release-0.9.6.md`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/docs/release-0.9.6.md).

**[T12] Training provenance and calibration:** [`paranam/training.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/paranam/training.py), [`nam/capture/input_calibration.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/capture/input_calibration.py), [`nam/models/parametric/_export.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_export.py).

**[T13] Static baking and scale compensation:** [`nam/models/parametric/_export.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_export.py), [`nam/models/parametric/_hyper_a2.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_hyper_a2.py), [`nam/models/parametric/_film_a2.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_film_a2.py).

**[T14] Concat legacy variants:** [`nam/models/parametric/_concat_wavenet.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_concat_wavenet.py), [`nam/models/parametric/_concat_lstm.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/nam/models/parametric/_concat_lstm.py).

**[T15] Reference tests:** [`tests/parametric/test_hyper_a2.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/tests/parametric/test_hyper_a2.py), [`tests/parametric/test_spec.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/tests/parametric/test_spec.py), [`tests/paranam/test_model_editor.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/tests/paranam/test_model_editor.py), [`tests/paranam/test_fast_cpu.py`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/tests/paranam/test_fast_cpu.py).

**[T16] Release notes:** [`docs/release-0.7.2.md`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/docs/release-0.7.2.md), [`docs/release-0.7.3.md`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/docs/release-0.7.3.md), [`docs/release-0.7.4.md`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/docs/release-0.7.4.md), [`docs/release-0.8.4.md`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/docs/release-0.8.4.md), [`docs/release-0.9.0.md`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/docs/release-0.9.0.md), [`docs/release-0.9.6.md`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/docs/release-0.9.6.md), [`docs/release-0.10.0.md`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/docs/release-0.10.0.md), [`docs/release-0.10.1.md`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/docs/release-0.10.1.md).

**[T17] Shared dependency declaration and playback build:** [`.gitmodules`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/.gitmodules), [`native/CMakeLists.txt`](https://github.com/DLC86/ParaNAM-Trainer/blob/572e09d543ae03d3e6497ed0fbd8676fd09417ca/native/CMakeLists.txt).


### PNAM Player

**[P1] Supported model types and runtime build:** [`README.md`](https://github.com/DLC86/PNAM-Player/blob/a112ad3b15e06626105eed4d04c61ea848db04c4/README.md), [`CMakeLists.txt`](https://github.com/DLC86/PNAM-Player/blob/a112ad3b15e06626105eed4d04c61ea848db04c4/CMakeLists.txt), [`.gitmodules`](https://github.com/DLC86/PNAM-Player/blob/a112ad3b15e06626105eed4d04c61ea848db04c4/.gitmodules).

**[P2] Model load, normalization, smoothing, metadata and bake:** [`Source/DSP/NamModelEngine.cpp`](https://github.com/DLC86/PNAM-Player/blob/a112ad3b15e06626105eed4d04c61ea848db04c4/Source/DSP/NamModelEngine.cpp), [`Source/NamParametricPluginProcessor.cpp`](https://github.com/DLC86/PNAM-Player/blob/a112ad3b15e06626105eed4d04c61ea848db04c4/Source/NamParametricPluginProcessor.cpp).

**[P3] Volume curve and historical wrapper:** [`Source/DSP/OutputGainCurve.h`](https://github.com/DLC86/PNAM-Player/blob/a112ad3b15e06626105eed4d04c61ea848db04c4/Source/DSP/OutputGainCurve.h).

**[P4] Static export and switch regression fixtures:** [`Tests/StaticExportTest.cpp`](https://github.com/DLC86/PNAM-Player/blob/a112ad3b15e06626105eed4d04c61ea848db04c4/Tests/StaticExportTest.cpp), [`Tests/SwitchCombinationTest.cpp`](https://github.com/DLC86/PNAM-Player/blob/a112ad3b15e06626105eed4d04c61ea848db04c4/Tests/SwitchCombinationTest.cpp).


### Shared NeuralAmpModelerCore

**[C1] Version checking and architecture dispatch:** [`NAM/get_dsp.cpp`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/get_dsp.cpp), [`NAM/parametric_version.h`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/parametric_version.h), [`NAM/parametric_version.cpp`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/parametric_version.cpp).

**[C2] Control validation:** [`NAM/parametric_control.cpp`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/parametric_control.cpp), [`NAM/parametric_control.h`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/parametric_control.h).

**[C3] A2 topology and layout constants:** [`NAM/wavenet/a2_fast.h`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/wavenet/a2_fast.h), [`NAM/wavenet/film_a2.h`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/wavenet/film_a2.h).

**[C4] Packed branch selector:** [`NAM/wavenet/hyper_a2.h`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/wavenet/hyper_a2.h).

**[C5] Native hypernetwork and WaveNet conditioning:** [`NAM/hypernet.cpp`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/hypernet.cpp), [`NAM/hypernet.h`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/hypernet.h), [`NAM/wavenet/hyperwavenet.cpp`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/wavenet/hyperwavenet.cpp).

**[C6] Native FiLMA2 folding, verification and baking:** [`NAM/wavenet/film_a2.h`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/wavenet/film_a2.h), [`NAM/wavenet/hyperwavenet.cpp`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/wavenet/hyperwavenet.cpp).

**[C7] Faverooo dialect compatibility:** [`NAM/favero_pnam.h`](https://github.com/DLC86/NeuralAmpModelerCore/blob/e1378ef45458aba1f1df73357fee8df2be9e198f/NAM/favero_pnam.h).


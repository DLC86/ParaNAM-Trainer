# Third-party software and capture signals

## Original authors and project lineage

**Phillip Self** is the author of the original
[parametric trainer](https://github.com/phillipmself/neural-amp-modeler-parametric),
[NAM Parametric Plugin](https://github.com/phillipmself/NamParametricPlugin) and
[parametric inference fork](https://github.com/phillipmself/NeuralAmpModelerCoreParametric)
on which this application and its playback integration build. **Steven Atkinson**
and the NAM contributors created the underlying Neural Amp Modeler, NAM Core and
AudioDSPTools. **Carmelo Di Lio (DLC86)** maintains this derivative application
and holds copyright in his original ParaNAM Trainer contributions.

The combined ParaNAM Trainer distribution includes GPL-3.0-only native training
components and is distributed under [GPL version 3](LICENSE). The original
MIT notice is reproduced verbatim below; MIT-covered upstream code retains its
original terms. The root LICENSE is the license of the combined application. Phillip
Self's original plugin MIT license is preserved in
`external/playback-runtime/LICENSE` and shipped under `licenses/playback-plugin`.
See [CREDITS.md](CREDITS.md) for component-specific contributions and sources.

## Upstream Neural Amp Modeler MIT notice

The following is the complete original notice formerly distributed as
`LICENSE-MIT`. It applies to the upstream MIT-covered portions of
[Neural Amp Modeler](https://github.com/sdatkinson/neural-amp-modeler)
and the derivative parametric trainer; it is not a second license for the
combined ParaNAM Trainer application.

```text
MIT License

Copyright (c) 2019-2025 Steven Atkinson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Training and runtime foundations

ParaNAM Trainer includes the MIT-licensed Neural Amp Modeler code by Steven
Atkinson and the parametric capture/model code by Phillip Self and contributors.
The original MIT notice is reproduced above. The source baseline is DLC86's
neural-amp-modeler-parametric branch Knobs+Switch, commit cb442001e78655b1cd3470031b66a8d7bf212424.

The installer includes Python (PSF license), PySide6/Qt (LGPLv3/GPLv3 or commercial
terms), PyTorch (BSD-style license), PyTorch Lightning (Apache 2.0), NumPy and SciPy
(BSD), PortAudio (MIT-style), sounddevice (MIT), and their dependencies. Their
license notices and shared libraries are distributed with the application bundle.
Additional direct dependencies include librosa (ISC), Matplotlib (PSF-based),
Pydantic (MIT), cryptography (Apache-2.0 or BSD), safetensors (Apache-2.0),
filelock (Unlicense), psutil (BSD-3-Clause), tqdm (MPL-2.0/MIT) and wavio (MIT),
with their upstream distribution metadata and transitive dependencies. The
release SBOM provides the resolved package versions; individual license files
remain authoritative.
SoundFile/libsndfile, Lightning Fabric, TorchMetrics and TensorBoard contributors
also provide audio loading, training support and diagnostics. PyInstaller,
Inno Setup and CMake are build/packaging tools; the original vendor licenses and
resolved runtime metadata are retained for redistributed components.
The one-folder distribution leaves Qt shared libraries replaceable.

Capture assets are the unmodified TONE3000 sweep T3K-sweep-v3.wav and the
validation.wav asset published with the upstream parametric trainer's
training-inputs-v1 release. Source URLs, sample counts and SHA-256 hashes are
recorded in paranam/assets/manifest.json. They are bundled for offline capture,
credited to their respective authors, and are not synthetic substitutes.

No CUDA or ROCm runtime is bundled or downloaded; GPU training uses the
native cpugrad Vulkan backend against the operating system's graphics driver.


The Inter typeface is bundled under the SIL Open Font License 1.1; its full license
is in paranam/assets/Inter-OFL.txt.

The Michroma title typeface is bundled under the SIL Open Font
License 1.1; its full license is in paranam/assets/Michroma-OFL.txt.

The TTS logo is included from [NAM On Steroids / NAM Oversampler](https://github.com/DLC86/NAM-Oversampler) and belongs to The Tone Scientist.

TTS input v11.wav is bundled at the repository owner's request. Its exact original
bytes and SHA-256 are recorded in paranam/assets/manifest.json.

The bundled native playback library uses the [PNAM Player](https://github.com/DLC86/PNAM-Player)
DSP engine pinned by the `external/playback-runtime` Git submodule, its
recursively pinned parametric NAM Core, AudioDSPTools and Eigen dependencies.
The release checkout and SBOM identify the actual revisions rather than a
historical fixed hash in this notice. Their license files are included in the
application's licenses/playback-* folders. The library does not link JUCE; the
desktop interface and audio streaming use Qt and PortAudio as before.


## Fast CPU and Vulkan native training

The combined native training engine is distributed under **GPL-3.0-only**. ParaNAM Trainer 0.12.0 obtains [PNAM-Engine](https://github.com/DLC86/PNAM-Engine/tree/836a49e2b4d8bd5c8c721e72dc96d259ae0318f4) at `836a49e2b4d8bd5c8c721e72dc96d259ae0318f4` via the `native/cpugrad` gitlink; PNAM-Engine retains the GPL CPU conditioner MLP and derived trainer orchestration. The standalone CPU hidden activation math and learned coefficient gradients now reside in the MIT cpugrad-PNAM backend, alongside the Vulkan equivalents. The fused GPU level-loss shader is now part of the MIT compute backend. The MIT compute primitives and A2 topology are provided by the pinned cpugrad-PNAM dependency. IllusionFpv authorized the MIT release of the adapted GPU HyperA2 shader; the backend documents this permission. The build obtains
the actual source revisions, not the latest upstream release:

- [Bolt Trainer](https://github.com/IllusionFpv/bolt-trainer), Nicola /
  IllusionFpv and contributors (GPL-3.0-only): native parametric training
  paths, Vulkan integration and optimization reference configurations adapted
  into PNAM-Engine. The original GPL-derived code remains subject to GPL.
  IllusionFpv's separately licensed compute contributions retain the MIT
  notices and permissions documented by cpugrad-PNAM.
- [nam-cpu-trainer](https://github.com/mikeoliphant/nam-cpu-trainer/tree/562e61e1bd4997d5114464164975747a5a2e4d4d),
  copyright Mike Oliphant and contributors, GPL-3.0-only. Historical source of the retired separate Fast CPU trainer; its relevant
  GPL integration and attribution are retained in PNAM-Engine.
- [cpugrad](https://github.com/mikeoliphant/cpugrad/tree/c9d6e64e7a19797f07d7937599bf32dae1344a32),
  copyright (c) 2026 Mike Oliphant, MIT. The optimized pinned math headers
  provide CPU activation, dense, convolution and weight-gradient kernels.
  The original trainer's recursively pinned cpugrad tree supplies its FFT
  dependencies. The build script preserves both cpugrad license copies.
- [NeuralAudio](https://github.com/mikeoliphant/NeuralAudio) and its pinned
  Eigen dependency: native channel buffers and numerical templates;
  NeuralAudio's upstream license and Eigen's MPL-2.0 and other applicable
  notices are retained from the exact recursive checkout.
- [AudioFFT](https://github.com/HiFi-LoFi/AudioFFT) (MIT), including Takuya
  Ooura's FFT implementation, and [PFFFT](https://bitbucket.org/jpommier/pffft/)
  (BSD-style notices, Julien Pommier and upstream contributors): the native
  double-precision and SIMD single-precision MRSTFT backends. Original notices
  are retained from the source files and dependency directories.
- [cpugrad (ParaNAM `pnam` branch)](https://github.com/DLC86/cpugrad-PNAM/tree/ae502e6121d5dae6b184d8b00280482553b6537d),
  based on [IllusionFpv's fork](https://github.com/IllusionFpv/cpugrad) of Mike Oliphant's cpugrad (MIT, copyright (c) 2026
  Mike Oliphant), pinned at `ae502e6121d5dae6b184d8b00280482553b6537d` on
  branch `pnam`. Its CPU kernels and gpugrad GPU backend -- including
  IllusionFpv's spectral-convergence MR-STFT loss and 16-bit support --
  are compiled into ParaNAM's `paranam_cpugrad` library
  (`native/cpugrad`), which also ships to Kaggle/Colab workers as
  `libparanam_cpugrad.so` in the cloud source bundle. The build fetches
  the exact pinned tree and its recursive NeuralAudio/Eigen/AudioDSP
  submodules and preserves their license and notice files
  (`licenses/cpugrad` in the installer, `licenses/` in the cloud bundle).
- Earlier ParaNAM releases included a separate Vulkan A2 engine and shaders
  in `native/vulkan_a2`, based on the A2 math and inspired by the
  [gpugrad Vulkan backend](https://github.com/mikeoliphant/cpugrad). That
  engine was removed from this branch; its prior-release attribution and
  GPL-3.0-only licensing are retained here for source history.

Build instructions and pinned source retrieval are in
`packaging/build_fast_cpu.py` (shared toolchain helpers), `packaging/build_vulkan_a2.py`,
`packaging/build_cpugrad.py`, 
and `native/cpugrad/CMakeLists.txt`.
The corresponding source of each released build is identified by its GitHub
release/build commit and the pinned dependency revisions. Source, patches,
build scripts and dependency retrieval information are available from
[the ParaNAM Trainer repository](https://github.com/DLC86/ParaNAM-Trainer).
See the bundled SBOM and original notices for the exact release dependency set.
Additional source-level provenance is recorded in [PNAM-Engine NOTICE](https://github.com/DLC86/PNAM-Engine/blob/836a49e2b4d8bd5c8c721e72dc96d259ae0318f4/NOTICE.md)
and [cpugrad-PNAM provenance](https://github.com/DLC86/cpugrad-PNAM/blob/ae502e6121d5dae6b184d8b00280482553b6537d/PNAM-provenance.md).
Native JSON support uses [nlohmann/json](https://github.com/nlohmann/json)
(MIT, Niels Lohmann and contributors), with its original notice retained in
the pinned dependencies.

## Training methods and research references

- [Faverooo / ParametricNAM-Capture](https://github.com/Faverooo/ParametricNAM-Capture):
  source of the Dual File-normalized ESR objective and inspiration for the
  FiLMA2 presets and update-based cadence. ParaNAM adapts the method to its
  Full/Lite models and native training engine; the bundled stimulus and its MIT
  notice are documented separately below.
- **Popstar (Claude Paranam Popstar 1.1)** shared the
  [comparative HyperA2 training experiment](https://www.thegearpage.net/board/index.php?threads/claude-fable-solved-nam-parametric-again.2861017/).
  The mixed-capture mini-batches, run-length-aware LR scheduling, EMA and
  adaptive gradient clipping were inspired by that work and independently
  implemented for ParaNAM's native backend. This is acknowledgment of the
  ideas, not a claim that Popstar's source code was incorporated.
- [PANAMA (Parametric Active-learning for Neural Amp Modeling Assistance)](https://arxiv.org/abs/2509.26564)
  and its authors: Latin-hypercube starter-set planning, query-by-committee,
  output-variance acquisition, continuous-control optimization and grouping.
  The parametric trainer reimplements these methods for its NAM models and
  capture workflow; see [active-learning documentation](docs/active_learning_usage.md)
  and the source attributions in `nam/capture/planner.py`,
  `nam/models/parametric/_active_learning_params.py` and
  `nam/train/active_learning.py`.
- [WaveNet](https://arxiv.org/abs/1609.03499) and the
  [channel-slicing method](https://arxiv.org/abs/2511.07470): research
  foundations of the inherited WaveNet and slimmable model implementations.
- [TONE3000 loudness research](https://github.com/tone-3000/loudness-research):
  background and evaluation of the inherited K-weighted loudness
  measurement. The TONE3000 web-player IR normalization and audio asset
  provenance are listed separately below.
- Mike Oliphant's nam-cpu-trainer and
  [cpugrad timestamp and synchronization work](https://github.com/mikeoliphant/cpugrad/commit/8b9168773440d3d37d3754c498920d35824d044f)
  also inspired offline audio alignment and native hardware profiling and
  transfer synchronization. ParaNAM uses its own capture/profile formats.

## Vulkan runtime on desktop and cloud

Vulkan API headers and the loader from the Khronos Group and contributors
([Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers),
[Vulkan-Loader](https://github.com/KhronosGroup/Vulkan-Loader)) are Apache-2.0.
The LunarG SDK and shader compiler are build tools, not wholesale bundled SDKs.
Windows/Linux generally use the installed GPU driver/loader. The macOS
distribution bundles the SDK's loader and [MoltenVK](https://github.com/KhronosGroup/MoltenVK)
(Apache-2.0); Apple Silicon additionally ships [KosmicKrisp](https://docs.mesa3d.org/drivers/kosmickrisp.html),
the MIT-licensed Mesa Vulkan-on-Metal driver developed by LunarG and contributors.
Mesa and shader translation/compiler dependencies retain their individual licenses
and notices. Intel macOS uses MoltenVK only. The build records license files
available in the installed SDK; platform driver redistribution remains governed
by the respective upstream terms.

## auraloss

Christian J. Steinmetz and Joshua D. Reiss created the audio-focused loss functions
used by the vendored auraloss implementation, including MRSTFT. Sources:
https://github.com/csteinmetz1/auraloss and the adapted
https://github.com/Atkinson-Advanced-Modeling/auraloss.
The original Apache-2.0 license is retained at `nam/_dependencies/auraloss/LICENSE`
and is copied into the installer under `licenses/auraloss`.

Reference: Steinmetz, Christian J. and Reiss, Joshua D. (2020),
*auraloss: Audio focused loss functions in PyTorch*, DMRN+15.

## Tone3000 preview impulse responses

The six WAV files in `paranam/assets/irs/` (Ampeg, Celestion, Eminence,
Mesa, Plate and Spring) are reproduced unchanged from the official TONE3000
web player, revision `ea8dc285462d6cedd982691b9f090cd03dac04a2`:
https://github.com/tone-3000/neural-amp-modeler-wasm/tree/ea8dc285462d6cedd982691b9f090cd03dac04a2/ui/public/irs

Copyright (c) 2026 TONE3000. MIT license; the complete upstream UI license
is included as `paranam/assets/irs/LICENSE.txt`. `manifest.json` records
source URLs and SHA-256 digests. IR normalization follows the upstream
`ui/src/audio/irGain.ts` left-channel, 64-frequency mean-power method.

## TONE3000 preview inputs

The eight bundled audition WAVs in `paranam/assets/previews` come from the
TONE3000 web preview player, under its MIT license. Original file names, pinned
source URLs and SHA-256 hashes are retained in that directory's `manifest.json`;
the complete upstream license is included as `LICENSE.txt` and bundled with the app.

## Resampling component license notices

The native playback runtime uses AudioDSPTools resampling components derived from
iPlug 2, Cockos WDL and Paul Walker / Surge Synth Team. These notices are retained
from the pinned `external/playback-runtime/external/AudioDSPTools` source tree.

### iPlug 2 / Lanczos resampler

````text
// File: LanczosResampler.h
// Created Date: Saturday December 16th 2023
// Author: Steven Atkinson (steven@atkinson.mn)


// This file originally came from the iPlug2 library and has been subsequently modified;
// the following license is copied as required from
// https://github.com/iPlug2/iPlug2/blob/40ebb560eba68f096221e99ef0ae826611fc2bda/LICENSE.txt
// -------------------------------------------------------------------------------------

/*
iPlug 2 C++ Plug-in Framework.

Copyright (C) the iPlug 2 Developers. Portions copyright other contributors, see each source file for more information.

Based on WDL-OL/iPlug by Oli Larkin (2011-2018), and the original iPlug v1 (2008) by John Schwartz / Cockos

LICENSE:

This software is provided 'as-is', without any express or implied warranty.  In no event will the authors be held liable
for any damages arising from the use of this software.

Permission is granted to anyone to use this software for any purpose, including commercial applications, and to alter it
and redistribute it freely, subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If
you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not
required.
1. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original
software.
1. This notice may not be removed or altered from any source distribution.

iPlug 2 includes the following 3rd party libraries (see each license info):

* Cockos WDL https://www.cockos.com/wdl
* NanoVG https://github.com/memononen/nanovg
* NanoSVG https://github.com/memononen/nanosvg
* MetalNanoVG https://github.com/ollix/MetalNanoVG
* RTAudio https://www.music.mcgill.ca/~gary/rtaudio
* RTMidi https://www.music.mcgill.ca/~gary/rtmidi
*/
// -------------------------------------------------------------------------------------

/*
 This code is derived from
 https://github.com/surge-synthesizer/sst-basic-blocks/blob/main/include/sst/basic-blocks/dsp/LanczosResampler.h

 The following license info is copied from the above file:

 * sst-basic-blocks - an open source library of core audio utilities
 * built by Surge Synth Team.
 *
 * Provides a collection of tools useful on the audio thread for blocks,
 * modulation, etc... or useful for adapting code to multiple environments.
 *
 * Copyright 2023, various authors, as described in the GitHub
 * transaction log. Parts of this code are derived from similar
 * functions original in Surge or ShortCircuit.
 *
 * sst-basic-blocks is released under the GNU General Public Licence v3
 * or later (GPL-3.0-or-later). The license is found in the "LICENSE"
 * file in the root of this repository, or at
 * https://www.gnu.org/licenses/gpl-3.0.en.html
 *
 * All source in sst-basic-blocks available at
 * https://github.com/surge-synthesizer/sst-basic-blocks

 * A special note on licensing: This file (and only this file)
 * has Paul Walker (baconpaul) as the sole author to date.
 *
 * In order to make this handy small function based on public
 * information available to a set of open source projects
 * adapting hardware to software, but which are licensed under
 * MIT or BSD or similar licenses, this file and only this file
 * can be used in an MIT/BSD context as well as a GPL3 context, by
 * copying it and modifying it as you see fit.
 *
 * If you do that, you will need to replace the `sum_ps_to_float`
 * call below with either an hadd if you are SSE3 or higher or
 * an appropriate reduction operator from your toolkit.
 *
 * But basically: Need to resample 48k to variable rate with
 * a small window and want to use this? Go for it!
 *
 * For avoidance of doubt, this license exception only
 * applies to this file.
 */
````

### Cockos WDL — pointer list

````text
/*
    WDL - ptrlist.h
    Copyright (C) 2005 and later, Cockos Incorporated

    This software is provided 'as-is', without any express or implied
    warranty.  In no event will the authors be held liable for any damages
    arising from the use of this software.

    Permission is granted to anyone to use this software for any purpose,
    including commercial applications, and to alter it and redistribute it
    freely, subject to the following restrictions:

    1. The origin of this software must not be misrepresented; you must not
       claim that you wrote the original software. If you use this software
       in a product, an acknowledgment in the product documentation would be
       appreciated but is not required.
    2. Altered source versions must be plainly marked as such, and must not be
       misrepresented as being the original software.
    3. This notice may not be removed or altered from any source distribution.

*/
````

### Cockos WDL — heap buffer

````text
/*
    WDL - heapbuf.h
    Copyright (C) 2005 and later Cockos Incorporated

    This software is provided 'as-is', without any express or implied
    warranty.  In no event will the authors be held liable for any damages
    arising from the use of this software.

    Permission is granted to anyone to use this software for any purpose,
    including commercial applications, and to alter it and redistribute it
    freely, subject to the following restrictions:

    1. The origin of this software must not be misrepresented; you must not
       claim that you wrote the original software. If you use this software
       in a product, an acknowledgment in the product documentation would be
       appreciated but is not required.
    2. Altered source versions must be plainly marked as such, and must not be
       misrepresented as being the original software.
    3. This notice may not be removed or altered from any source distribution.

*/
````

## Faverooo CaptureStimulus

CaptureStimulus.wav from [ParametricNAM-Capture](https://github.com/Faverooo/ParametricNAM-Capture/tree/c162cfafa606ab008b8ca8f51977125741ee13a2), copyright (c) 2026 ParametricNAM contributors, MIT license. The bundled adaptation preserves the original stimulus and prepends/appends ParaNAM standard validation segments. The complete license is included in `paranam/assets/Faverooo-Capture-LICENSE.txt`; provenance and checksums are recorded in the asset manifest.


## A2 SIMD kernel optimization

Inspired by [nam-runtime-x86-turbo](https://github.com/MihirShrivastav/nam-runtime-x86-turbo),
by Mihir Shrivastava. Adapted in the shared NAM Core fork to static and parametric
A2 inference, with mutable weights and sample-wise smoothing. The original MIT
notice is retained below and in the pinned core.

```text
MIT License

Copyright (c) 2026 Mihir Shrivastava

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```


## Official cloud clients

The desktop cloud extra includes Google LLC's [google-colab-cli 0.8.0](https://github.com/googlecolab/google-colab-cli)
(Apache License 2.0) and the official [Kaggle CLI 2.2.5](https://github.com/Kaggle/kaggle-cli)
(Apache License 2.0). Their original distribution metadata and license files are
included by the desktop packaging recipe. ParaNAM calls their Python components
and adapts the Colab browser-consent flow and file transfer orchestration; the
upstream clients are not modified. The respective service terms and quotas apply.

The native HyperA2 v2 anchor initializer includes an altered portable adaptation of Giovanni Garberoglio's Zlib-licensed AVX math functions (based on Julien Pommier's sse_mathfun.h), from PyTorch v2.10.0. The full source notice is preserved in [PNAM-Engine's torch_cpu_normal.h](https://github.com/DLC86/PNAM-Engine/blob/836a49e2b4d8bd5c8c721e72dc96d259ae0318f4/torch_cpu_normal.h); the native implementation does not require the PyTorch runtime.



## Native NumPy-compatible training RNG

PNAM-Engine's independently implemented portable SeedSequence / PCG64-compatible
training planner uses the NumPy default_rng entropy mixing, PCG XSL RR 128/64
algorithm (Melissa O'Neill), buffered 32-bit outputs and bounded shuffle
semantics for historical checkpoint compatibility. NumPy is not required by
this native module. References: NumPy random/bit_generator.pyx,
random/src/pcg64, random/_generator.pyx (NumPy v2.4.6); PCG random
(https://www.pcg-random.org/). Relevant upstream notices are retained below.

### NumPy BSD-3-Clause

Copyright (c) 2005-2025, NumPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
       notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above
       copyright notice, this list of conditions and the following
       disclaimer in the documentation and/or other materials provided
       with the distribution.

    * Neither the name of the NumPy Developers nor the names of any
       contributors may be used to endorse or promote products derived
       from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

### NumPy random BSD-3-Clause

**Copyright (c) 2019 Kevin Sheppard. All rights reserved.**

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

**THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
THE POSSIBILITY OF SUCH DAMAGE.**

### PCG64 MIT

# PCG64

## The MIT License

PCG Random Number Generation for C.

Copyright 2014 Melissa O'Neill <oneill@pcg-random.org>

Permission is hereby granted, free of charge, to any person obtaining 
a copy of this software and associated documentation files (the "Software"), 
to deal in the Software without restriction, including without limitation 
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in 
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR 
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS 
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR 
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER 
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN 
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

# Fast CPU (Mike Oliphant)

The A2 training bridge uses [Mike Oliphant's nam-cpu-trainer](https://github.com/mikeoliphant/nam-cpu-trainer/tree/562e61e1bd4997d5114464164975747a5a2e4d4d) and its pinned cpugrad, NeuralAudio and Eigen dependencies. The trainer's model header is GPL-3.0 and cpugrad is MIT. This bridge is provided under GPL-3.0-only. CMake applies a correction to the conditioning slice of the last layer's backward pass, verified against the ParaNAM gradient reference.

Run `python packaging/build_fast_cpu.py` from the repository root with Git, CMake and a C++20 compiler. The script retrieves the exact upstream sources and submodules and installs the native library alongside the Python package. Linux uses Clang. Use `python -m pytest tests/paranam/test_fast_cpu.py` to verify the built library and the training worker.

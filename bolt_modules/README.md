# ParaNAM-specific Bolt modules

Bolt discovers each subfolder containing `NAME.h` automatically. Follow
[upstream module instructions](https://github.com/IllusionFpv/bolt-trainer/blob/809da837b6d5a0a79b4c16c698ce189724e08927/modules/AGENTS.md).
The build passes this folder to Bolt; CI checks each declaration on both
platforms and runs every module's CPU and GPU gradient test on Linux (Vulkan/lavapipe).
Modules are opt-in via `learning.bolt_modules`; nothing is enabled by default.

`paranam_module_probe` is a deliberately small integration/gradient-test
fixture, not a recommended training option and not exposed in the UI.
It adds output-energy regularization only if explicitly requested. Unlike
RMS-level loss it is not a duplicate of an upstream training feature.

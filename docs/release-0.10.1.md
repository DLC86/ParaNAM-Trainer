# ParaNAM Trainer 0.10.1

Maintenance release after 0.10.0.

## Vulkan GPU training

- Disabled packed FP16 arithmetic by default on NVIDIA GPUs to avoid the training slowdown observed on an NVIDIA L4 with the A2 Full architecture. The 16-bit memory option still uses 16-bit storage with FP32 arithmetic on supported NVIDIA devices.
- Other GPU vendors retain the existing packed arithmetic behavior. Developers can explicitly force the packed path for benchmarking with `PARANAM_VULKAN_PACKED=2`.
- Updated Vulkan regression coverage and precision documentation. FP32 remains the default training precision.

## Release packaging

- Rebuilt all supported installers from main for version 0.10.1, with exact-source CI checks, build attestations and dependency inventories.
- The draft release workflow is now version-specific and refuses to replace assets of an already-published release. The published 0.10.0 downloads and signed manifest remain unchanged.

# Flash System / GPU Report

**Purpose:** display a read-only snapshot of the installed PyTorch backend and the currently selected accelerator.

**Inputs:** none.

**Output:** PyTorch/CUDA/ROCm version details and, when exposed by the runtime, accelerator name, device memory, free VRAM and compute capability.

The node does not allocate model tensors, change settings, benchmark the device, or guarantee that a given kernel/model combination is supported. Runtime/device details are queried when the node executes and are not cached as a static result.

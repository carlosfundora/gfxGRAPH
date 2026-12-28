# ROCm Compatibility

`gfxGRAPH` is specialized for RDNA2 `gfx1030`, but its ROCm SDK discovery supports both the legacy ROCm layout and the newer Core SDK / TheRock layout.

## Verified matrix

| SDK/runtime | HIP runtime | Compiler | Target | Result |
| --- | --- | --- | --- | --- |
| ROCm 7.2.0 (`/opt/rocm-7.2.0`) | 7.2.26015 | Clang 22 | gfx1030 | configure, compile, link, runtime init pass |
| ROCm 10.1 Core SDK (TheRock source build) | 7.16.26343 | Clang 24 | gfx1030 | configure, compile, link, runtime init pass |

The tested HIP runtimes expose the same 103 HIP graph/capture symbols used for compatibility analysis. All graph APIs currently called by `gfxGRAPH` are present in both runtimes; no 7.2-versus-10.1 graph implementation split is required.

## SDK selection

Use `-DGFXGRAPH_ROCM_ROOT=<prefix>` to select an SDK explicitly. `GFXGRAPH_ROCM_ROOT`, `ROCM_PATH`, and `HIP_PATH` environment variables are also recognized when they point to a prefix containing `lib/cmake/hip`.

When no explicit root is provided, discovery prefers `/opt/rocm/core` and then falls back to the legacy `/opt/rocm` prefix. The HIP compiler is given both the selected runtime prefix and its device-library path, preventing headers, runtime libraries, or bitcode from silently coming from another ROCm installation.

Known device-library layouts are:

- legacy ROCm: `<prefix>/amdgcn/bitcode`
- Core SDK / TheRock: `<prefix>/lib/llvm/amdgcn/bitcode`

For another layout, set `-DGFXGRAPH_HIP_DEVICE_LIB_PATH=<path>` explicitly. Configuration fails instead of falling back to a different ROCm installation when the selected SDK's device libraries cannot be resolved.

## Legacy ABI note

The public `hgb_version_t.rocm_version` field is retained for source and ABI compatibility. Historically it has been populated from `hipRuntimeGetVersion()`, so the string is the HIP runtime version, not the ROCm SDK release number. Consumers must not use it to infer an SDK release such as ROCm 10.1.

## Architecture policy

`gfx1030` remains the CMake default and the validated deployment target. `CMAKE_HIP_ARCHITECTURES` is no longer hardcoded by native wheel metadata, so controlled builds may override it without editing package files. Runtime validation and optimization policy remain gfx1030-oriented.

## Current warning baseline

Both verified SDKs currently produce the same unchecked-`hipError_t` warning class. These are robustness issues to harden separately; they are not a ROCm 10.1 API compatibility regression.

## RX 6700 XT target normalization

With `HSA_OVERRIDE_GFX_VERSION` unset, both verified runtimes enumerate the physical RX 6700 XT as `gfx1031`. The validated gfxGRAPH deployment target remains `gfx1030`, so this machine class requires `HSA_OVERRIDE_GFX_VERSION=10.3.0` before HIP/PyTorch runtime initialization.

The Python bridge now prepares that override early for the known Navi 21/22 PCI IDs when the user has not supplied an override. User-provided values are never replaced. If the HIP runtime was already initialized before a required override could be applied, activation fails closed and instructs the caller to restart with the override set before importing/initializing HIP/PyTorch.

The native bridge also fails `hgb_init()` when the active runtime target is not gfx1030. This is a correctness guard: an explicit no-override ROCm 10.1 pipeline test on the physical gfx1031 device previously executed but returned an incorrect result. After the guard, the same case is rejected at initialization instead of continuing.

## Native GPU compatibility evidence

The native suite was built once with the ROCm 10.1 Core SDK and run on the RX 6700 XT with the gfx1030 override:

- ROCm 10.1/HIP 7.16 runtime: 9/9 native tests passed.
- ROCm 7.2/HIP 7.2 runtime using the same 10.1-built binaries: 9/9 native tests passed.

The suite covers conditional graphs, pipeline replay, shape pools, graph composition, routing, decode pools, profiler behavior, runtime handles, and the CUDA compatibility shim.

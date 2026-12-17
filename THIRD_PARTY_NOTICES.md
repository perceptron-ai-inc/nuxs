# Third-party source and dependencies

Original Perceptron code is BSD-3-Clause under the root `LICENSE`. This does not relicense upstream-derived source or the components below.

| Component | Source identity | Upstream license / disposition |
|---|---|---|
| QuACK | [v0.6.1](https://github.com/Dao-AILab/quack/tree/02c7f69881737731173a6a009aeb6f032e449b61) with gathered-load overlays | [Apache-2.0](nuxs/patches/quack/LICENSE); upstream terms and attribution retained. |
| SonicMoE | [3a03559](https://github.com/Dao-AILab/sonic-moe/tree/3a035591a9fa4e6c299f3d6c8675e57e9c033cf0) | [Apache-2.0](licenses/SonicMoE-LICENSE); NuXS adapts the real-expert top-k, [routing metadata](nuxs/routing/_metadata.py), live-route reduction and SwiGLU projection kernels. |
| Triton | [bitmatrix.py at 434aecb](https://github.com/triton-lang/triton/blob/434aecbe933af6a8d49595d4197bfc3df7618748/python/triton_kernels/triton_kernels/tensor_details/bitmatrix.py#L33) | [MIT](#triton-license); the keyed scan in the routing metadata comes from Triton via [SonicMoE](https://github.com/Dao-AILab/sonic-moe/blob/3a035591a9fa4e6c299f3d6c8675e57e9c033cf0/sonicmoe/functional/triton_kernels/bitmatrix.py). |
| MoonEP | [51e64aa55310f6c6b464deabd80de2e8b5426d3f](https://github.com/MoonshotAI/MoonEP/tree/51e64aa55310f6c6b464deabd80de2e8b5426d3f) submodule and overlays | [MIT](nuxs/patches/moonep/LICENSE); upstream attribution retained. |
| vLLM | [0.27.1](https://github.com/vllm-project/vllm/tree/v0.27.1), public x86_64 wheel SHA256 98e9fc2a1ed8549a733c9d1b242e2002b82367da9e29e37801761438cb3a2670 | Apache-2.0; installed dependency; native GPU adapter interfaces require pinned runtime qualification. |
| DeepEP | [567632dd59810d77b3cc05553df953cc0f779799](https://github.com/deepseek-ai/DeepEP/tree/567632dd59810d77b3cc05553df953cc0f779799) submodule and overlays | [MIT](nuxs/patches/deepep/LICENSE) except for the NVIDIA portions described below. The CPU-assisted IBGDA modification extends [PR 677](https://github.com/deepseek-ai/DeepEP/pull/677). |
| DeepGEMM | [572557e7ae9ad5331b81a1c250f141fba2c57962](https://github.com/deepseek-ai/DeepGEMM/tree/572557e7ae9ad5331b81a1c250f141fba2c57962) and [SM90 routed activation patch](nuxs/patches/deepgemm/sm90-gated.patch) | [MIT](nuxs/patches/deepgemm/LICENSE); modifies Hopper MegaMoE host validation and L1 JIT specialization. |

The `nuxs` Python wheel and source distribution exclude native build inputs and binaries. The `nuxs-kernels` wheel contains the modified QuACK, MoonEP, DeepEP and DeepGEMM implementations, including DeepGEMM's CUTLASS and fmt headers. Their licenses are included in the kernel wheel. The NuXS license does not replace them.

## NVSHMEM in the DeepEP extension

This software contains source code provided by NVIDIA Corporation. The DeepEP extension incorporates device code and a modified NVSHMEM-derived IBGDA header into its expert dispatch and combine kernels. The host library comes from NVIDIA's `nvidia-nvshmem-cu13` distribution. Do not redistribute the SDK as a standalone part of NuXS.

`nuxs` and `nuxs-kernels` both include the [NVSHMEM 3.4.5 agreement, supplement and additional notices](licenses/NVSHMEM-LICENSE.txt) and [application notice](licenses/NVSHMEM-NOTICE). These terms apply to the NVIDIA portions of DeepEP, not to the portable NuXS code. The NVIDIA portions are for use only by the application on NVIDIA GPUs. Before distributing a binary, the distributor must satisfy §1.2, including material additional functionality, application-only access, consistent terms, and the notification and enforcement obligations.

## Triton license

Copyright 2018-2020 Philippe Tillet

Copyright 2020-2022 OpenAI

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files
(the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software,
and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

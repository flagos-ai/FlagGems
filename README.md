[<img width="2182" height="602" alt="github+banner-20260130" src="https://github.com/flagos-ai/FlagGems/blob/master/.github/assets/banner-20260130.png" />](https://flagos.io/)

[中文版](./README_cn.md) | English

<div align="right">
  <a href="https://www.linkedin.com/company/flagos-community" target="_blank">
    <img src="https://github.com/flagos-ai/FlagGems/blob/master/docs/assets/Linkedin.png" alt="LinkIn" width="32" height="32" />
  </a>

  <a href="https://www.youtube.com/@FlagOS_Official" target="_blank">
    <img src="https://github.com/flagos-ai/FlagGems/blob/master/docs/assets/youtube.png" alt="YouTube" width="32" height="32" />
  </a>

  <a href="https://x.com/FlagOS_Official" target="_blank">
    <img src="https://github.com/flagos-ai/FlagGems/blob/master/docs/assets/x.png" alt="X" width="32" height="32" />
  </a>

  <a href="https://www.facebook.com/flagosglobalcommunity/" target="_blank">
    <img src="https://github.com/flagos-ai/FlagGems/blob/master/docs/assets/Facebook.png" alt="Facebook" width="32" height="32" />
  </a>

  <a href="https://discord.com/invite/ubqGuFMTNE" target="_blank">
    <img src="https://github.com/flagos-ai/FlagGems/blob/master/docs/assets/discord.png" alt="Discord" width="32" height="32" />
  </a>
</div>

## About

FlagGems is part of [FlagOS](https://flagos.io/), a fully open-source system software stack
designed to unify the model–system–chip layers and foster an open and collaborative ecosystem.
It enables a "develop once, run anywhere" workflow across diverse AI accelerators,
unlocking hardware performance, eliminating fragmentation among AI chipset-specific software stacks,
and substantially lowering the cost of porting and maintaining AI workloads.

FlagGems is a high-performance, generic operator library implemented in [Triton](https://github.com/openai/triton) language.
It is built on a collection of backend-neutral kernels that aims to accelerate LLM (Large-Language Models) training
and inference across diverse hardware platforms.

By registering with the ATen backend of [PyTorch](https://pytorch.org/), FlagGems facilitates a seamless transition,
allowing model developers to switch to Triton without changing the low level APIs.
Users can continue using their familiar Pytorch APIs while at the same time benefit from new hardware acceleration technologies.
For kernel developers, the Triton language offers readability, user-friendliness and performance comparable to CUDA.
This convenience allows developers to engage in the development of FlagGems with minimal learning investment.

## Features

FlagGems provides the following technical features.

- A large collection of PyTorch compatible operators
- Hand-optimized performance for selective operators
- Eager-mode ready, independent of `torch.compile`
- Automatic pointwise operator codegen supporting arbitrary input types and layout
- Fast per-function runtime kernel dispatching
- Multi-backend interface enabling support of diverse hardware platforms
- Over 10 supported backends
- C++ Triton function dispatcher (working in progress)

Check the [features](https://flagos-ai.github.io/FlagGems/overview/features/) documentation for more details.

## Getting Started

- Refer to the [Getting Started](https://flagos-ai.github.io/FlagGems/getting-started/) for a quick start.
- Refer to the [usage](https://flagos-ai.github.io/FlagGems/usage/) documentation for some details on using the software.

### OPTest images and benchmark dependencies

OPTest selects `test` and the extra named by `flagos-gpu-check` in `project.optional-dependencies`. In a prepared accelerator image, select one vendor from the checkout, for example:

```sh
uv pip install --python "$(command -v python3)" -e '.[test,mthreads]'
```

FlagGems compares against the image's ATen/torch-npu kernels. The grouped GEMM references use NVIDIA or PPU DeepGEMM, Hygon LightOp, MetaX mctlassEx, or MUSA MATE/MUBIN. The Hygon replay additionally needs its matching LMSlim routing package. The comparisons are also used with vLLM 0.32.0+empty; FlagGems itself does not require vLLM.

The comparison profiles target H800 CUDA, 910B A2 / torch 2.10 + torch-npu post7, BW1000 / DTK 26.04, C550 / MACA 3.9.1.6 + torch 2.10, S5000 / MUSA SDK 5.3 + the vendor's torch 2.11.0.post2 build, and ZW810E / PPU SDK 2.1 + torch 2.10. Select an image with the matching SDK and torch ABI before installation. OPTest sets `UV_SKIP_WHEEL_FILENAME_CHECK=1` on PPU because the SDK wheel filenames encode the build differently from their metadata. CUDA and Hygon source extensions require the image compiler and torch build headers.

The table lists the configured OPTest image tags. For 0.32.0+empty acceptance, select a compatible image wherever the table still shows 0.24.0 or a different SDK.

| Device | Vendor | OPTest image |
|---|---|---|
| H800 | `nvidia` | `harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-cuda-dev` |
| 910B | `ascend` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-ascend-cann9.0.0:2.2.0-0.3.0` |
| C550 | `metax` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-metax-maca3.8.1.3:2.2.0-0.3.0` |
| BW1000 | `hygon` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-hygon-dtk26.04:2.3.0-0.3.0` |
| MTT-S5000 | `mthreads` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-mthreads-musa5.2.0:2.2.0-0.3.0` |
| BI-V150 | `iluvatar` | `harbor.baai.ac.cn/flagos-app/vllm0.32.0-iluvatar-corex5.0.1:2.3.0-0.5.0.dev0_g814b6d3.d20261117` |
| PPU-ZW810E | `thead` | `harbor.baai.ac.cn/flagos-runtime/flagos-runtime-thead-ppu2.1.0:2.3.0` |
| MLU590-M9DE | `cambricon` | `harbor.baai.ac.cn/flagos-runtime/flagos-runtime-cambricon-neuware4.7.2:2.3.0` |
| P800 | `kunlunxin` | `harbor.baai.ac.cn/flaggems/flaggems-test-kunlunxin-p800:20261127` |
| W7900D | `amd` | `harbor.baai.ac.cn/flagos-runtime/flagos-runtime-amd-rocm7.2.4:2.3.0` |
| S60 | `enflame` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-enflame-tops1.10.6:2.2.0-0.3.0` |

Image references come from the per-backend configuration and repository overrides. [OPTest configuration](https://github.com/flagos-ai/optest/tree/4f1407e1b39cca51c6f54356a335c85cb1a97619/.github/configs)

## Sample models for testing

- Bert-base-uncased
- Llama-2-7b
- Llava-1.5-7b

## Contribution

<!--TODO(Qiming): replicate this to other repo.-->

- If you are interested in contributing to the FlagGems project, please refer to
  [contribution guide](https://flagos-ai.github.io/FlagGems/contribution/overview/).
  Any contributions would be highly appreciated.
- Please file an issue for feature requests or bug reports.
- Drop us an email at <a href="mailto:contact@flagos.io">contact@flagos.io</a> when you have questions or suggestions to share.
- Join the FlagGems WeChat group by scanning the QR code below. You will receive first-hand messages about updates and new releases.
  Let the team know your questions or ideas!

  <img width="204" height="180" alt="开源小助手" src="https://github.com/user-attachments/assets/da42799f-c7f7-43f0-91c3-f4935b24e968" />

## Citation

If you find our work useful, please consider citing our project:

```bibtex
@misc{flaggems2024,
    title={FlagOS/FlagGems: An operator library for large language models implemented in the Triton language.},
    url={https://github.com/flagos-ai/FlagGems},
    journal={GitHub},
    author={The FlagOS contributors},
    year={2024}
}
```

## License

The FlagGems project is licensed under the [Apache License (Version 2.0)](https://github.com/flagos-ai/FlagGems/blob/master/LICENSE).

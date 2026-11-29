<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

[<img width="2182" height="602" alt="github+banner-20260130" src="https://github.com/flagos-ai/FlagGems/blob/master/.github/assets/banner-20260130.png" />](https://flagos.io/)

中文版 | [English](https://github.com/flagos-ai/FlagGems/blob/master/READMEREADME.md)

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

  <a href="https://www.facebook.com/FlagOSCommunity" target="_blank">
    <img src="https://github.com/flagos-ai/FlagGems/blob/master/docs/assets/Facebook.png" alt="Facebook" width="32" height="32" />
  </a>

  <a href="https://discord.com/invite/ubqGuFMTNE" target="_blank">
    <img src="https://github.com/flagos-ai/FlagGems/blob/master/docs/assets/discord.png" alt="Discord" width="32" height="32" />
  </a>
</div>


## 介绍

FlagGems 是 [FlagOS](https://flagos.io/) 的一部分。
FlagOS 是一个面向多元AI芯片的开源、统一系统软件栈，旨在打通模型、系统与芯片层，
培育开放协作的生态系统。它支持“一次开发，多芯运行”的工作流，兼容多样化的 AI 加速芯片，
释放硬件性能潜力，消除各类 AI 芯片专用软件栈之间的碎片化问题，
并大幅降低大模型在多种 AI 硬件移植与维护的成本。

FlagGems 是一个使用 OpenAI 推出的[Triton 编程语言](https://github.com/openai/triton)实现的高性能通用算子库，
旨在为大语言模型提供一系列可应用于 PyTorch 框架的算子，加速模型面向多种后端平台的推理与训练。

FlagGems 通过对 PyTorch 的后端 ATen 算子进行覆盖重写，实现算子库的无缝替换，
一方面使得模型开发者能够在无需修改底层 API 的情况下平稳地切换到 Triton 算子库，
使用其熟悉的 PyTorch API 同时享受新硬件带来的加速能力，
另一方面对 kernel 开发者而言，Triton 语言提供了更好的可读性和易用性，可媲美 CUDA 的性能，
因此开发者只需付出较低的学习成本，即可参与 FlagGems 的算子开发与算子库建设。

## 特性

- 支持的算子数量规模较大
- 部分算子已经过深度性能调优
- 可直接在 Eager 模式下使用, 无需通过 `torch.compile`
- Pointwise 自动代码生成，灵活支持多种输入类型和内存排布
- Triton kernel 调用优化
- 灵活的多后端支持机制
- 代码库已集成十余种后端
- C++ Triton 函数派发 (开发中)

更多特性细节可参阅[特性介绍](https://flagos-ai.github.io/FlagGems/zh-cn/overview/features/) 文档。

## 快速入门

- 参考文档[开始使用](https://flagos-ai.github.io/FlagGems/zh-cn/getting-started/)快速安装使用 FlagGems。
- 参考文档[使用方法](https://flagos-ai.github.io/FlagGems/zh-cn/usage/)了解详细用法。

### OPTest 镜像与基线依赖

OPTest 从 `project.optional-dependencies` 选择 `test` 和 `flagos-gpu-check` 报告的同名厂商 extra。在已准备好的加速卡镜像内进入仓库目录，按厂商安装。例如摩尔线程使用以下命令。

```sh
uv pip install --python "$(command -v python3)" -e '.[test,mthreads]'
```

FlagGems 使用镜像的 ATen/torch-npu 作为基线。Grouped GEMM 依平台使用 NVIDIA 或 PPU DeepGEMM、海光 LightOp、沐曦 mctlassEx 或摩尔 MATE/MUBIN。海光 replay 还需厂商配套的 LMSlim 路由包。这些比较也用于 vLLM 0.32.0+empty 环境，FlagGems 本身不依赖 vLLM。

对比依赖对应 H800 CUDA、910B A2 / torch 2.10 + torch-npu post7、BW1000 / DTK 26.04、C550 / MACA 3.9.1.6 + torch 2.10、S5000 / MUSA SDK 5.3 + 厂商 torch 2.11.0.post2、ZW810E / PPU SDK 2.1 + torch 2.10。安装前选择匹配 SDK 和 Torch ABI 的镜像。PPU 的 SDK wheel 文件名与内部版本写法不同，OPTest 已设置 `UV_SKIP_WHEEL_FILENAME_CHECK=1`。CUDA 和海光的源码扩展需要镜像内的编译器和 Torch 头文件。

下表列出 OPTest 调度配置中的镜像标签。标签仍为 0.24.0 或 SDK 不匹配的平台，需切换到兼容镜像后再执行 0.32.0+empty 验收。

| 设备 | 厂商 | OPTest 镜像 |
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

镜像名已按设备配置和仓库覆盖项核对。[OPTest 配置](https://github.com/flagos-ai/optest/tree/4f1407e1b39cca51c6f54356a335c85cb1a97619/.github/configs)

## 供测试的模型

- Bert-base-uncased
- Llama-2-7b
- Llava-1.5-7b

## 贡献代码

<!--TODO(Qiming): Sync this with English version.-->
- 欢迎大家参与 FlagGems 的算子开发并贡献代码，
  详情请参考[参与项目](https://flagos-ai.github.io/FlagGems/zh-cn/contribution/overview/)。
- 欢迎提交问题报告（Issue）或者特性请求（Feature Request）
- 关于项目的疑问或建议，可发送邮件至<a href="mailto:contact@flagos.io">contact@flagos.io</a>。
- 我们为 FlagGems 创建了微信群。扫描二维码即可加入群聊！第一时间了解我们的动态和信息和新版本发布，
  或者有任何问题或想法，请立即加入我们！

  <img width="204" height="180" alt="开源小助手" src="https://github.com/user-attachments/assets/4e9a8566-c91e-4120-a011-6b5577c1a53d" />

## 引用

欢迎引用我们的项目：

```bibtex
@misc{flaggems2024,
    title={FlagOpen/FlagGems: FlagGems is an operator library for large language models implemented in the Triton language.},
    url={https://github.com/FlagOpen/FlagGems},
    journal={GitHub},
    author={BAAI FlagOpen team},
    year={2024}
}
```

## 许可证

本项目采用 [Apache License (version 2.0)](https://github.com/flagos-ai/FlagGems/blob/master/LICENSE) 授权许可。

# 当前模型设计点的比较

> English: [model-trends.md](model-trends.md)

本文人工维护，不由生成器输出。证据核对时间为 2026 年 12 月 9 日 Pacific / 12 月 10 日 UTC。
核心问题是：**模型名字中的参数规模，究竟对应哪些存储和计算？** 当前目录有 43 条 LLM/VL
记录；本文主要比较[本轮更新](../../tasks/projects/late-2026-model-refresh.md)的 8 条记录。
厂商的速度与质量结果没有在这里复现。

## 参数规模先看统计边界

| 记录                                                                         | 来源披露的口径                                         | 比较时要注意                                                                           |
| ---------------------------------------------------------------------------- | ------------------------------------------------------ | -------------------------------------------------------------------------------------- |
| [Qwen4-35B-A3B](../extracted/qwen4-35b-a3b.zh.md)                            | 主模型 35B、激活 3B，另有 20B n-gram 表和 2B MTP       | 35B 不是完整 checkpoint 的全部参数；查表与草稿头也不是主骨干的同一种计算。             |
| [Kimi K3.1 Pro](../extracted/kimi-k3.1-pro.zh.md)                            | 总量 2.8T、激活 104B；路由专家潜维 3584，隐藏宽度 7168 | 总容量、选中专家数量、专家通信宽度是不同维度。                                         |
| [Mistral Large 4](../extracted/mistral-large-4-1t-a52b.zh.md)                | 总量约 1T；49B active，含 embedding/output 时为 52B    | 两个 active 数字可以描述同一个 checkpoint，只是边界不同。                              |
| [Nemotron Super VL](../extracted/nemotron-3.5-super-vl-120b-a12b-bf16.zh.md) | 120B / 12B，88 个异构块                                | 应拆成 40 个 Mamba-2、40 个 MoE、8 个注意力块，不能直接当作 88 个标准 Transformer 层。 |
| [Nemotron Bolt E2B](../extracted/nemotron-3.5-bolt-e2b-bf16.zh.md)           | 总量 5B、effective 2B；Gemma 派生 dense 解码器         | effective 不是 MoE top-k 激活参数；逐层查表也贡献容量。                                |
| [Molmo3-8B](../extracted/molmo3-8b.zh.md)                                    | 8B 级语言骨干，完整模型总量未知                        | 视觉编码器、指点和 mask 头不能被默认为都包含在 8B 里。                                 |

Qwen 的 n-gram PLE 和 Gemma 的逐层 token PLE 寻址方式不同；词条分别维护
[n-gram 表](../../docs/glossary/ngram-embedding.zh.md)与
[逐层 token 输入](../../docs/glossary/per-layer-embedding.zh.md)。

## 注意力要拆开看，也要对准版本

[Kimi K3](../extracted/kimi-k3.zh.md) 到 [K3.1 Pro](../extracted/kimi-k3.1-pro.zh.md)
保留 69 个 KDA 层，把 24 个全局 Gated MLA 位置换成 Gated DSA。
[MiniMax M3](../extracted/minimax-m3.zh.md) 到 [M3.1 Flash](../extracted/minimax-m3.1-flash.zh.md)
把前三个全注意力层改为 MSA，但这些层的 FFN 仍是 dense。注意力类型和 FFN 类型是两个轴。

[Qwen4](../extracted/qwen4-35b-a3b.zh.md) 使用 30 个线性注意力层加 10 个 QSA 层；
[MiMo Flash MOPD](../extracted/mimo-v2.6-flash-mopd.zh.md) 则是 39 个局部 SWA 层加 9 个全局 GQA 层。
固定滑窗与按内容学习的稀疏选择不能混为一谈。MiniMax 的 top-k 单位是 128-token block，
不能拿 block 数直接与 DSA/QSA 的 token 预算比较。

Mistral Large 4 的最终权重使用 DSA、共享部分索引器，并保留部分 YOCO KV 关系。报告明确说
全规模模型移除了 SWA 和 CLA，不能把设计实验也算成最终采用。参见
[跨层 KV 共享](../../docs/glossary/cross-layer-kv-sharing.zh.md)，区分复用 KV 与复用索引器。

> 解读：一个“注意力家族”标签已经不足以描述完整的内存路径。应分别比较循环状态、局部 KV、
> 全局或稀疏 KV、跨层复用。这是架构比较，不是吞吐排行榜。

## 推理强度与投机解码分别记录

Qwen4 提供 `xhigh/high/low/off`，Kimi K3.1 是 `low/high/max`，MiniMax M3.1 有五个 effort 标签；
Mistral 把三个档位写进 model-settings 控制块。Nemotron Super 用两个布尔开关实现 regular、medium、off，
并在最后一条用户消息后附加 efficient 指令。同名或近似名称并不表示各家 token 预算和质量相同。

模块也不能只看“MTP”三个字：Qwen4 的一层 MTP、MiniMax 的五层 DSpark、Mistral 的三层 DSpark、
MiMo 的五层 DFlash 是不同构件。模块层数不能代替训练时额外预测目标的数量。MiMo 报告还区分了
早期 MTP 训练目标和后来用于 RL rollout 加速的 DFlash。

> 解读：比较时分别固定 effort、token 预算与草稿配置。
> [推理强度](../../docs/glossary/reasoning-effort.zh.md)和
> [投机解码](../../docs/glossary/speculative-decoding.zh.md)词条保留具体采用记录。

## 权重可下载，也不等于完整流水线已固定

MiniMax M3.1 Flash 已能正式收录。GLM-5.4、MiniMax M4、Nemotron 4 仍在发布跟进清单；
[核查记录](../../tasks/projects/late-2026-model-refresh.md#release-follow-ups)保留各自状态。
Amazon Ergo 的官方资料称已开放权重，但仍需定位并核验准确的官方 checkpoint，不能直接改写成“承诺未来开放”。

[H3-Image](../extracted/media/minimax-h3-image.zh.md) 开放了六步图像 DiT，但 model index 从另一个 H3 仓库
加载文本编码器，且未固定 revision。可选本地 prompt expander 与托管 Context-IR 也不是同一个组件。
[Bolt E2B](../extracted/nemotron-3.5-bolt-e2b-bf16.zh.md) 虽继承了音频和视觉 config，其发布声明的输入仍是 text。

> 解读：配置公开、权重可下载、支持某种模态、整条流水线可复现，是四个不同断言。
> 当前记录分别维护这些边界，并保留未知项和来源分歧。

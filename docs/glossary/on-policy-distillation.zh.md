# On-Policy Distillation (OPD，在策略蒸馏)

> English: [on-policy-distillation.md](./on-policy-distillation.md)

**Slug:** `on-policy-distillation`
**类别：** alignment
**一句话概括：** 让单个统一的学生模型在自己采样的轨迹（"在策略"）上最小化对一组教师专家模型的反向 KL，从而把按领域训练的多个专家整合进一个模型；通常作为 specialist 训练之后的合并步骤。
**首次提出：** [Gu et al., 2024 — On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649)；规模化与改进见 [Lu and Lab, 2025](https://arxiv.org/abs/2502.04428) 与 DeepSeek-V4 论文第 5.1.2 节。

## 概述

标准知识蒸馏（Hinton et al., 2015）让学生在固定数据集上对齐教师 logits。**在策略蒸馏**改为：训练轨迹由*学生自身*采样，再让学生在这些轨迹上去匹配教师。这样蒸馏信号与学生推理时实际生成的内容对齐，避免了 vanilla 蒸馏在学生分布偏离数据分布时出现的 off-policy 漂移。

$`N`$ 个教师专家 $`\{\pi_{E_1}, \dots, \pi_{E_N}\}`$ 的目标函数：

$`\mathcal{L}_{\mathrm{OPD}}(\theta) = \sum_{i=1}^{N} w_i \cdot D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{E_i})`$

其中 $`\pi_\theta`$ 是学生，$`w_i`$ 是各教师权重，反向 KL 在学生采样的轨迹上计算。反向 KL（相对于正向 KL）会惩罚学生在教师概率低的位置放置质量——鼓励学生集中在教师真正一致的区域。

DeepSeek-V4 把 OPD 用作**后训练的最终一步**，将 `>10` 个领域专家（数学 / 代码 / Agent / 指令跟随 / ...）整合进一个统一模型——取代 V3.2 在该位置使用的 mixed-RL 阶段。学生采样轨迹；对每条轨迹，相关领域教师的反向 KL 损失被计算并聚合。物理上分散于不同专家权重中的知识通过 logits 层面的对齐被整合到统一的参数空间，规避了权重合并或 mixed-RL 策略的性能退化。

V4 选用**全词表 logit 蒸馏**，而非早期工作里方差较大的 token 级 KL 估计——开销更高，但梯度更稳定。为在大规模上可行：（1）教师权重存于集中式分布式存储，按需以 ZeRO 风格分片加载；（2）教师前向只缓存最后一层隐藏状态，logits 在用时通过预测头即时重建；（3）样本按教师索引排序分发，每个 mini-batch 中显存里至多驻留一个教师 head；（4）KL kernel 用 TileLang 自定义实现。

## 参考资料

- Gu et al., 2024（起源）：<https://arxiv.org/abs/2306.13649>
- Lu and Lab, 2025（规模化改进）：<https://arxiv.org/abs/2502.04428>
- DeepSeek-V4 技术报告第 5.1.2 节 + 5.2.2 节（教师调度工程化）。

## 使用此技术的模型

| 模型                                 | 变体 / 细节                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| DeepSeek-V4-Pro                      | 多教师 OPD，整合 >10 个领域专家（数学 / 代码 / Agent / 指令跟随 / ...）。全词表 logit 蒸馏（非 token 级）。集中式 ZeRO 分片教师存储；最后一层隐藏状态缓存 + 即时 logit 重建；样本按教师索引排序分发。取代 DeepSeek-V3.2 在该位置使用的 mixed-RL 阶段。                                                                                                                                                                                                                                                                                                                                                         |
| DeepSeek-V4-Flash                    | OPD 配方与 V4-Pro 完全相同（同一家族的训练流水线）。学生与教师参数预算更小，但工程实现一致——学生为 V4-Flash，教师为 >10 个 V4-Flash 专家。                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Kimi K3                              | **Multi-Teacher On-Policy Distillation（MOPD）** —— 与 DeepSeek-V4 的 OPD 同属一类，但多教师是沿**两个轴**而非一个轴展开：3 个 RL 领域（通用 / 通用智能体 / 编码智能体）× 3 个推理努力等级 {low, high, max} = 9 个专家教师，最终合并进单一发布 checkpoint。对采样到的领域 d 与努力等级 e，逐 token 奖励为 $`\mathrm{clip}(\mathrm{sg}(\log \pi_{\mathrm{teacher}}(y_t) - \log \pi_{\mathrm{student}}(y_t)), -R_{\max}, R_{\max})`$。由于它是同一 RL 框架内的稠密奖励，可直接复用诸如长程任务 partial rollout 之类的基础设施优化。作者也试过更细粒度的 top-k 蒸馏目标，但在收敛速度与最终性能上都没有明显优势。 |
| DeepSeek-V4-Flash-0731               | 沿用预览版的 >10 教师 OPD；0731 重跑后训练时是否使用同一教师集合未披露。另外，附带的 DSpark 草稿本身也是从冻结的目标模型输出分布蒸馏而来。                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| DeepSeek-V4.1-Flash                  | 后训练的最后阶段：覆盖所有领域的全词表 OPD，教师**超过 40 个**（V4 为 >10 个），这些教师可能来自不同的开发阶段，彼此之间以及与学生之间架构都可能不同。以异步方式运行，数据集配比、单数据集并发上限和当前启用的教师都可以在训练中途重新配置。报告强调后训练算法与 V4 相比没有变化，收益归功于数据和环境的规模。                                                                                                                                                                                                                                                                                                 |
| mimo-v2.6-flash-mopd                 | Combine autonomous student rollouts, teacher-prefix single-turn rollouts and SFT-prefix single-turn rollouts. Specialized teachers also mitigate repeated tool calls. [Record](../../data/extracted/mimo-v2.6-flash-mopd.md)                                                                                                                                                                                                                                                                                                                                                                                   |
| mistral-large-4-1t-a52b              | Multiple teachers with different verbosity levels consolidated into high/medium/low effort modes. [Record](../../data/extracted/mistral-large-4-1t-a52b.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| nemotron-3.5-bolt-e2b-bf16           | Further post-train Gemma-4-E2B-it from Bolt E4B teacher on a reward-reprofiled environment blend using NeMo RL and NeMo Gym. [Record](../../data/extracted/nemotron-3.5-bolt-e2b-bf16.md)                                                                                                                                                                                                                                                                                                                                                                                                                      |
| nemotron-3.5-super-vl-120b-a12b-bf16 | RLVR/RLHF 后通过多教师 on-policy distillation 合并专门能力。 [Record](../../data/extracted/nemotron-3.5-super-vl-120b-a12b-bf16.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |

<!-- BEGIN GENERATED: implemented-by-engines (synthesis.index) -->

## 实现此技术的引擎

由 [`data/extracted/engines/`](../../data/extracted/engines/) 中各引擎快照的 `technique_support[]` 自动生成，请勿手工编辑。上方表格记录采用该技术的模型，本表记录实现该技术的引擎。

| 引擎快照                                                           | 角色                       | 实现方式                                                                                                                            | 参数                        | 证据                                                                                                                                                                                                                                                                                    |
| ------------------------------------------------------------------ | -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`veomni-v0.1.12`](../../data/extracted/engines/veomni-v0.1.12.md) | training                   | Chunked top-k forward-KL distillation loss for verl's distillation path, computed without materializing the [T, V] student logits.  | —                           | [verl_topk_distill_integration.md#L4](https://github.com/ByteDance-Seed/VeOmni/blob/fd99abfda9ef4d9d485f0dae14841de88d30963d/docs/design/verl_topk_distill_integration.md#L4)                                                                                                           |
| [`verl-v0.9.0`](../../data/extracted/engines/verl-v0.9.0.md)       | training, rl_post_training | `distillation` config with teacher-based KL losses (k3 default; forward_kl_topk and KL-family modes), usable with async generation. | `distillation.enabled=true` | [distillation.yaml#L14](https://github.com/verl-project/verl/blob/483b8a009ba3a97563edee3a19887e4862b8094a/verl/trainer/config/distillation/distillation.yaml#L14), [opd.md#L1](https://github.com/verl-project/verl/blob/483b8a009ba3a97563edee3a19887e4862b8094a/docs/algo/opd.md#L1) |

<!-- END GENERATED: implemented-by-engines -->

## 相关技术

- [GRPO](./grpo.zh.md) — 在 OPD 之前的按领域 specialist 训练阶段使用；OPD 随后将多个 specialist 合并为一个模型。

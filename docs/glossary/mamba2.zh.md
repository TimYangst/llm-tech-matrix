# Mamba2 状态空间块

> English: [mamba2.md](./mamba2.md)

**Slug:** `mamba2`
**Category:** architecture

状态空间块维护递推状态。Cascade-3 将这类块与 GQA 和 MoE 交错排列；这里不为状态空间更新编造 KV 头数。

## 参考资料

- [Official release configuration](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/382ac0c782af4bf77e1648df08cbfd219b99dcf1/config.json)

## 使用此技术的模型

| Model                           | Variation / details                                                   |
| ------------------------------- | --------------------------------------------------------------------- |
| Nemotron-Labs-Cascade-3-30B-A3B | NVIDIA Labs：Mamba2/GQA/MoE，近百万环境/任务上的 Cascade RL 与 MOPD。 |

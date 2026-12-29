# Mamba2 state-space blocks

> 中文版：[mamba2.zh.md](./mamba2.zh.md)

**Slug:** `mamba2`
**Category:** architecture

State-space blocks maintain recurrent state instead of a full attention KV history. The Cascade-3 hybrid interleaves these blocks with GQA and MoE. Their state update is not treated as an attention variant with invented KV heads.

## Reference materials

- [Official release configuration](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/382ac0c782af4bf77e1648df08cbfd219b99dcf1/config.json)

## Used by

| Model                           | Variation / details                                                               |
| ------------------------------- | --------------------------------------------------------------------------------- |
| Nemotron-Labs-Cascade-3-30B-A3B | NVIDIA Labs: Mamba2/GQA/MoE, Cascade RL and MOPD on nearly 1M environments/tasks. |

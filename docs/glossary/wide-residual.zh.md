# 多路残差流

> English: [wide-residual.md](./wide-residual.md)

**Slug:** `wide-residual`
**Category:** architecture

NemoChonk 配置提供三路残差、写入初始化尺度和保留系数。配置没有披露 Sinkhorn 或双随机约束，因此这里不认定采用 mHC。

## 参考资料

- [Official release configuration](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/params.json)

## 使用此技术的模型

| Model                             | Variation / details                                              |
| --------------------------------- | ---------------------------------------------------------------- |
| NemoChonk-Flash-422B-A24B-Preview | Mistral 5 Flash Preview：GDP + 稀疏 MQA、latent MoE 和三路残差。 |
| NemoChonk-Nano-95B-A7B-Preview    | Mistral 5 Nano Preview：95.2B/6.7B；同一混合架构家族的较小规模。 |

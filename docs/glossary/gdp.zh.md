# GDP 线性注意力

> English: [gdp.md](./gdp.md)

**Slug:** `gdp`
**Category:** attention

NemoChonk 配置中的 GDP 线性注意力分支分别定义 QK/V 头维度、短卷积和三个 Householder 操作。仅凭配置无法确定递推公式，也不能认定与 KDA 等价。

## 参考资料

- [Official release configuration](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/params.json)

## 使用此技术的模型

| Model                             | Variation / details                                              |
| --------------------------------- | ---------------------------------------------------------------- |
| NemoChonk-Flash-422B-A24B-Preview | Mistral 5 Flash Preview：GDP + 稀疏 MQA、latent MoE 和三路残差。 |
| NemoChonk-Nano-95B-A7B-Preview    | Mistral 5 Nano Preview：95.2B/6.7B；同一混合架构家族的较小规模。 |

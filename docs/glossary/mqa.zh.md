# 多查询注意力（MQA）

> English: [mqa.md](./mqa.md)

**Slug:** `mqa`
**Category:** attention

多个查询头共享一个键/值头。NemoChonk 在此结构上叠加按内容选择的稀疏注意力；这与 MLA 的低秩潜在 KV 表示不同。

## 参考资料

- [Official release configuration](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/params.json)

## 使用此技术的模型

| Model                             | Variation / details                                              |
| --------------------------------- | ---------------------------------------------------------------- |
| NemoChonk-Flash-422B-A24B-Preview | Mistral 5 Flash Preview：GDP + 稀疏 MQA、latent MoE 和三路残差。 |
| NemoChonk-Nano-95B-A7B-Preview    | Mistral 5 Nano Preview：95.2B/6.7B；同一混合架构家族的较小规模。 |

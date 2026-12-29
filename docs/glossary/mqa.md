# Multi-Query Attention (MQA)

> 中文版：[mqa.zh.md](./mqa.zh.md)

**Slug:** `mqa`
**Category:** attention

Multiple query heads share one key/value head. NemoChonk combines this topology with content-dependent sparse selection; it is distinct from the low-rank latent KV representation in MLA.

## Reference materials

- [Official release configuration](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/params.json)

## Used by

| Model                             | Variation / details                                                        |
| --------------------------------- | -------------------------------------------------------------------------- |
| NemoChonk-Flash-422B-A24B-Preview | Mistral 5 Flash Preview: GDP + sparse MQA, latent MoE and 3-wide residual. |
| NemoChonk-Nano-95B-A7B-Preview    | Mistral 5 Nano Preview: 95.2B/6.7B; same hybrid family at smaller scale.   |

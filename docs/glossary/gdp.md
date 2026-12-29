# GDP linear attention

> 中文版：[gdp.zh.md](./gdp.zh.md)

**Slug:** `gdp`
**Category:** attention

The NemoChonk params name a GDP linear-attention branch with separate QK/V head dimensions, a short convolution and three Householder operations. The published configuration alone does not specify its recurrence equation or establish equivalence to KDA.

## Reference materials

- [Official release configuration](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/params.json)

## Used by

| Model                             | Variation / details                                                        |
| --------------------------------- | -------------------------------------------------------------------------- |
| NemoChonk-Flash-422B-A24B-Preview | Mistral 5 Flash Preview: GDP + sparse MQA, latent MoE and 3-wide residual. |
| NemoChonk-Nano-95B-A7B-Preview    | Mistral 5 Nano Preview: 95.2B/6.7B; same hybrid family at smaller scale.   |

# Wide residual streams

> 中文版：[wide-residual.zh.md](./wide-residual.zh.md)

**Slug:** `wide-residual`
**Category:** architecture

NemoChonk exposes three residual streams, a write initialization scale and retention controls. No Sinkhorn or doubly-stochastic constraint is disclosed in its params, so this entry does not assert mHC adoption.

## Reference materials

- [Official release configuration](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/params.json)

## Used by

| Model                             | Variation / details                                                        |
| --------------------------------- | -------------------------------------------------------------------------- |
| NemoChonk-Flash-422B-A24B-Preview | Mistral 5 Flash Preview: GDP + sparse MQA, latent MoE and 3-wide residual. |
| NemoChonk-Nano-95B-A7B-Preview    | Mistral 5 Nano Preview: 95.2B/6.7B; same hybrid family at smaller scale.   |

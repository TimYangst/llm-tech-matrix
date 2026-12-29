# Loop Transformer

> 中文版：[loop-transformer.zh.md](./loop-transformer.zh.md)

**Slug:** `loop-transformer`
**Category:** architecture

Reuses the weights of a backbone block across multiple passes. Unique layer count and execution depth are separate quantities; a repeated pass does not create a new parameter set.

## Reference materials

- [Official release configuration](https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json)

## Used by

| Model   | Variation / details                                                                        |
| ------- | ------------------------------------------------------------------------------------------ |
| GLM-5.4 | Loop Transformer: 78 unique layers, 28-layer block executed twice (106 layer evaluations). |

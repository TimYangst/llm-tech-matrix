# 循环 Transformer

> English: [loop-transformer.md](./loop-transformer.md)

**Slug:** `loop-transformer`
**Category:** architecture

在多次计算中复用同一段骨干层的权重。独立层数与执行深度是不同数量；多执行一次不会新增一套参数。

## 参考资料

- [Official release configuration](https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json)

## 使用此技术的模型

| Model   | Variation / details                                                   |
| ------- | --------------------------------------------------------------------- |
| GLM-5.4 | Loop Transformer：78 个独立层，28 层循环段执行两次，共 106 次层计算。 |

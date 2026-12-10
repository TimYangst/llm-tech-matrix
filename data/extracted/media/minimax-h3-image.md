# MiniMax-H3-Image

> 中文版：[minimax-h3-image.zh.md](./minimax-h3-image.zh.md)

*Media schema version: 1*

## Release identity and scope

| Field | Value | Evidence |
|---|---|---|
| Name | MiniMax-H3-Image | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| Family | MiniMax | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| Organization | MiniMax | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| Release date | 2026-11 | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE), [source 2](https://www.minimax.io/blog/minimax-h3-image) |
| Openness | open_weights | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| License | MiniMax-H3-Image Community License Agreement; territory restrictions apply (see pinned LICENSE). | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE) |
| Variant policy | One open checkpoint supports text-to-image generation and reference-image editing. Optional H3-Image-PE is a separate prompt-expander checkpoint. Hosted Context-IR and Highspeed service claims are outside the base checkpoint scope. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |

## Generation

| Field | Value | Evidence |
|---|---|---|
| Input modalities | text; image | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| Output modalities | image | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| Tasks | text-to-image; reference-conditioned-image-generation; image-editing | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| Objective | Distilled diffusion image generation; exact original training objective is undisclosed. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| Scheduler | MiniMaxH3Scheduler, Euler velocity update; pdd_config supplies seven sigma endpoints for six steps. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/scheduler/scheduler_config.json), [source 2](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/pdd_config.json) |
| Sampling | 6 NFEs; guidance_scale=1 (no classifier-free guidance); unsupported step counts and negative prompts are rejected in the documented server recipe. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md), [source 2](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/pdd_config.json) |

## Architecture

| Field | Value | Evidence |
|---|---|---|
| Backbone | Dense single-stream H3 diffusion transformer with the audio branch removed: 50 layers, hidden 5376, FFN 14336. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md), [source 2](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/transformer/config.json) |
| Parameters | 33.1B diffusion transformer; this is not the complete text-encoder/VAE pipeline total. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| Attention | 56 attention heads and 3D multimodal RoPE in the DiT. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md), [source 2](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/transformer/config.json) |
| Conditioning | Unchanged H3 Qwen3-VL text encoder; DiT consumes hidden states from its 50th layer. Reference images also enter through the image VAE; supports up to 16 references. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| VAE | CNN encoder and 24-layer 2D ViT decoder; 16x spatial downsampling, 24 latent channels. A 2x2 latent patch corresponds to 32x32 image pixels. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md), [source 2](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/vae/config.json) |
| Audio codec | [Unknown/Not Disclosed] | — |
| Multimodal coupling | Text and image-condition tokens packed into one stream to predict the target image latent; no audio branch in this checkpoint. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| Implementation | MiniMaxH3ImagePipeline; component configs, per-step fused heads and sampling schedule are released. Native model_index loads the text encoder from the separate MiniMax-H3 repository. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md), [source 2](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/model_index.json) |

## Output

| Field | Value | Evidence |
|---|---|---|
| Resolution | About 4-20 MP working range, usually around 16 MP; examples include 4096x4096 and 6272x2688. Native generation without an upscaler. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| Frame rate | [Unknown/Not Disclosed] | — |
| Duration | [Unknown/Not Disclosed] | — |
| Audio sample rate | [Unknown/Not Disclosed] | — |
| Audio channels | [Unknown/Not Disclosed] | — |
| Formats | PNG | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |

## Training

| Field | Value | Evidence |
|---|---|---|
| Training data | [Unknown/Not Disclosed] | — |
| Pretraining | [Unknown/Not Disclosed] | — |
| Post-training | Vendor describes improvements to data, reinforcement learning, sampling-step reduction and prompt enhancement; checkpoint distilled to six steps. Exact data and optimizer are undisclosed. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md), [source 2](https://www.minimax.io/blog/minimax-h3-image) |

## Precision

| Field | Value | Evidence |
|---|---|---|
| Weight precision | DiT BF16 except embedding/timestep/output layers FP32; image VAE FP32. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| Compute precision | [Unknown/Not Disclosed] | — |
| Quantization | Optional separate H3-Image-PE prompt expander is NVFP4; that does not establish quantization of the base DiT. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |

## Release artifacts and limitations

| Field | Value | Evidence |
|---|---|---|
| Released artifacts | Image DiT and VAE; pdd_fused_heads and pdd_config sampling schedule; Processor/tokenizer; Separate MiniMax-H3 text encoder dependency; Optional separate H3-Image-PE prompt expander | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md), [source 2](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/model_index.json) |
| Hosted pipeline scope | MiniMax API applies H3-Image-Context-IR to expand short multilingual prompts into detailed English descriptions; local H3-Image-PE is offered separately. Hosted Highspeed latency is not a measurement of these base weights. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md) |
| Limitations | Community license has territorial restrictions; open_weights does not assert an unrestricted open-source license.; Released model_index references an unpinned external MiniMax-H3 text encoder; reproducing the whole pipeline requires pinning that dependency separately.; No latency/quality benchmark was run by this project. | [source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE), [source 2](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md), [source 3](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/model_index.json) |

## Open questions

- LICENSE states November 10 release; the vendor blog is dated November 11. Month precision avoids silently choosing one day.
- Total full-pipeline parameter count and detailed training data/optimizer/objective remain undisclosed.
- The text_encoder/config.json present in this repository does not make its text-encoder weights self-contained: model_index explicitly points to MiniMax-H3.

## Sources

- [Source 1](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/README.md)
- [Source 2](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE)
- [Source 3](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/model_index.json)
- [Source 4](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/transformer/config.json)
- [Source 5](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/vae/config.json)
- [Source 6](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/scheduler/scheduler_config.json)
- [Source 7](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/text_encoder/config.json)
- [Source 8](https://huggingface.co/api/models/MiniMaxAI/MiniMax-H3-Image)
- [Source 9](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/pdd_config.json)
- [Source 10](https://www.minimax.io/blog/minimax-h3-image)

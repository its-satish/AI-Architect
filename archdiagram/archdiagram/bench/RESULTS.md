# Creator model benchmark

Date: 2026-11-23 · Ollama 0.40.5 · 8 prompts (01_hybrid_vit, 02_resnet_block, 03_unet_small, 04_lstm_seq2seq, 05_rag_pipeline, b1_vae, b2_swin_gnn, b3_mamba_speech)

Explicit `[shape=]` attributes are stripped, so every component is a real choice. *rule* = keyword rules alone (the fallback); *LLM* = what the model proposed; *final* = what is drawn after the Creator's guards.

| Model | rule | LLM | final | invalid replies | warm s / prompt | load s | on GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen2.5-coder:7b | 94% (76/81) | 93% (75/81) | 94% (76/81) | 0 | 8.8 | 3.3 | 100% of 4.4 GB |
| qwen3.5:9b | 94% (76/81) | 94% (76/81) | 95% (77/81) | 0 | 15.6 | 8.1 | 100% of 5.2 GB |

## Errors after guards (final shape not in gold set)

- **qwen2.5-coder:7b**: `05_rag_pipeline:index.chunk`→token-row, `b2_swin_gnn:gnn.gc1`→conv, `b3_mamba_speech:fe.stft`→slab, `b3_mamba_speech:fe.mag`→slab, `b3_mamba_speech:core.ssm`→image
- **qwen3.5:9b**: `05_rag_pipeline:index.chunk`→token-row, `b2_swin_gnn:gnn.gc1`→conv, `b2_swin_gnn:gnn.gc2`→conv, `b3_mamba_speech:core.ssm`→image

## Labels, style, summary

| Model | labels applied | labels rejected | style = prompt's style_hint | minor layers in summaries |
| --- | --- | --- | --- | --- |
| qwen2.5-coder:7b | 0 | 12 | 1/5 (b1=3d, b2=3d, b3=3d) | 0 |
| qwen3.5:9b | 0 | 6 | 1/5 (b1=3d, b2=3d, b3=3d) | 0 |

*style*: how often the plan's 2D/3D suggestion matches the author's `style_hint` on prompts that set one; in brackets what it suggested for prompts without one (there the suggestion is applied).

## Decision (2026-11-23, user request: Qwen 3.5 vs Qwen 2.5)

Default stays **qwen2.5-coder:7b**. qwen3.5:9b draws one more component right (77 vs 76 of 81, within
noise on 8 prompts) and has fewer rejected label suggestions (6 vs 12, none applied for either), but
takes 1.8× as long per prompt (15.6 s vs 8.8 s), loads 2.5× slower and needs 5.2 GB of the 8 GB GPU.
qwen3.5:9b stays selectable in the model picker. Earlier run (2026-11-18): llama3.1:8b 94% final,
86% LLM, 8.7 s / prompt.

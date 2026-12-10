---
title: Adaptive-Looped-Qwen4-35B-A3B — evaluación
status: investigado, no desplegado
date: 2026-12-10
scope: repo
---

# Adaptive-Looped-Qwen4-35B-A3B (`rapid-mlx`)

Evaluación hecha para decidir si entra en la comparativa. **Conclusión: no se puede servir con
Basalt ni con NInfer; en vLLM sería posible pero exige 35 GB de pesos FP8 y sus cifras son
autoinformadas.** No desplegado.

## Qué es

No publica pesos. Es un **sidecar de 24 MB** (`loop_sidecar.safetensors`, 11,75 M parámetros)
más **plugins fuera de árbol** para vLLM (`vllm.general_plugins`), SGLang
(`SGLANG_EXTERNAL_MODEL_PACKAGE`) y Transformers. Reutiliza `Qwen/Qwen4-35B-A3B-FP8`
(33 shards, ~35 GB) con **0 deriva** de los pesos base.

Mecanismo, según `loop_sidecar.json` (v3):

| Campo | Valor |
|---|---|
| `T_max` / `max_trained_passes` | 3 |
| `mode` | `gated_workspace` |
| núcleo iterado | `core_start 12` … `core_end 28` (16 capas) |
| mezcladores | `mixer_layers [15, 19, 23, 27]`, rank 128 |
| `hc_count` / `hidden_size` | 4 / 2048 |
| condicionamiento | `per_pass_conditioning`, `delta_rms_match` |

Capas efectivas: `24 + 16·T` → **40 con T=1**, 56 con T=2, **72 con T=3**. El KV no crece con
las pasadas: sólo se comitea el ancla de la primera (`commit_p1`, 40 capas de caché en vez de
72). El modo adaptativo decide en L27 con un síndrome sin parámetros de las 4 Hyper-Connections
(`s = 4 − ¼‖Σu_a‖²`); media T̄ ≈ 1,92 general y 2,05–2,19 en matemáticas y código.

## Compatibilidad con este stack

| Motor | ¿Sirve? | Motivo |
|---|---|---|
| Basalt-Ada | **No** | Implementa el grafo de Qwen4 en CUDA propio; un bucle de capas con mezcladores externos y salida temprana en runtime no se expresa en un pack `.basalt` |
| NInfer | **No** | Igual: el grafo y el KV los lleva el motor, sin punto de extensión por capa |
| vLLM (backend beta del proyecto) | **Sí, con trabajo** | El plugin registra `LoopedQwen4ExpForCausalLM` en `ModelRegistry` y se activa con `VLLM_LOOPED_CKPT`. Deps: torch≥2.4, safetensors, hf-hub, numpy |
| llama.cpp | No | Sin soporte de bucles ni sidecar |

Hardware: FP8 de 35B son ~35 GB de pesos → mínimo 2 tarjetas. Las **4500 Ada (sm_89) tienen
FP8 nativo**; las **3090 (sm_86) no**, así que allí iría como w8a16 y más lento. El único sitio
razonable es `sing-mgpu04` con TP=2.

## Coste si se prueba

- Descarga ~35 GB (FP8) + 24 MB de sidecar.
- Cómputo por token: `24 + 16·T` capas → **~1,37× en adaptativo** (T̄ 1,92) y **1,8× en T=3**.
  Referencia medida aquí: Basalt 251 t/s (4090) → ~180-190 adaptativo; 4500 Ada 153 → ~110.
- VRAM: el KV no crece, pero los pesos FP8 (35 GB) parten la ventaja del pack GSQ de 14,5 GB.

## Fiabilidad de las cifras

Repositorio publicado el 2026-12-10, **0 descargas**, 18 likes, un único autor. Los benchmarks
son autoinformados (AIME 83,33 → 87,78; LiveCodeBench 61,67 → 68,33; MMLU-Pro no-STEM
75,42 → 79,58) y no hay replicación independiente. Detalle que resta credibilidad al "más es
mejor": en `GPQA-Diamond` el modo adaptativo (81,31 %) **supera** a T=3 (76,77 %), así que la
profundidad no es monótonamente buena y el "gear" habría que elegirlo por carga.

## Si se prueba, protocolo

Entorno vLLM aparte en `sing-mgpu04` (2× Ada, TP=2), plugin en editable, pesos FP8, y comparar
contra el Basalt actual con: las pruebas de contenido del repo (suma, media, barco, primos) más
dos casos de código, `timings` del motor y t/s. Sin eso, no entra.

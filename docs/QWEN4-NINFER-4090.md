# Qwen4-35B-A3B en una RTX 4090 (NInfer-all 2026-12-07.2)

Medido en este host: 2x RTX 4090 24 GiB (sm_89), Ryzen 9 7950X3D, 187 GiB RAM, PCIe 4.0 x16.
Todo lo de abajo sale de ejecuciones propias de los días 2026-12-07/08; las cifras de terceros
solo aparecen citadas como tales.

## Artefactos

| Fichero | Tamaño | Repo |
|---|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer` | 20,15 GiB | `WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3` |
| `Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer` | 10,73 GiB | `WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3` |
| `Qwen4-35B-A3B-UD-IQ4_XS-dflash2-ninfer-v3.ninfer` | 20,66 GiB | derivado local con `scripts.pods.attach_dflash2` |
| `RadixArk/Qwen4-35B-A3B-Dflash2` (`model.safetensors`, 754 MB) | — | drafter para el injerto |

Imagen: `ghcr.io/iamwavecut/ninfer-all:cuda13.4`, build `2026-12-07.2+1147838`. La build
`2026-11-23.7+c3e6ea1` no conoce Qwen4.

La tabla n-gram no va dentro del artefacto: el artefacto nombra su formato (IQ4_NL aquí), así
que la tabla Q8_0 de 20,27 GiB **no aplica** a este artefacto.

## Configuración final (máxima velocidad a 262.144)

```
--max-context 262144 --kv-capacity 262144
--kv-dtype rk8v4 --kv-resident 81920 --gdn-state-fp16
--max-concurrency 1 --max-pending-requests 8 --prefill-chunk 4096
--ngram-table <tabla IQ4_NL> --ngram-residency ram --ngram-lock --lookup-ngram 15
--vision --vision-residency overlay
--derive-session-keys --auto-long-anchors --device-state-slots 1
```

Arranque 2m05s. VRAM pico 23.935 MiB de 24.564 en el prompt más largo (242 MiB libres en reposo,
con la KV en host). Reparto que reporta el motor: pesos 19,3 GiB, tabla n-gram 10,99 GiB en RAM,
estado 781 MiB, workspace 3.31 GiB, KV sparse 2.244 MiB en host paginado + 701 MiB de bloques en
la GPU (`--kv-resident 81920`; `auto` deja solo 280 MiB y cuesta ~2,4% de decodificación).

## Medido

| Carga | t/s decodificación | t/s prefill | Aceptación draft |
|---|--:|--:|--:|
| 8 prompts reales del proyecto, 1.024 tokens, thinking | 329,4 (287–353) | 1.694 | 0,681 |
| Código estructural, 1.024 tokens | 352,2 | 1.257 | 0,756 |
| AIME con thinking, 1.024 tokens | 346,5 | 1.567 | 0,682 |
| Prompt real de 164.905 tokens | 285,6 | 7.718 | 0,729 |
| Prompt real de 244.548 tokens (techo usable) | 238,8 | 7.126 | 0,589 |
| Segundo turno sobre 35 k de contexto | 311,1 | 740 (51 tokens nuevos, 35.242 cacheados) | — |
| Imagen (640x360, texto + 3 barras) | 328,8 | 1.871 | — |

Escalado de `--kv-resident` a 165 k de contexto (decode): `auto` 279,0 → 65.536 posiciones
283,9 → 81.920 posiciones **285,6**. A 244 k: 234,7 → 238,8. Más allá de 81.920 no cabe
(242 MiB libres con visión activa).

## Techo real de entrada

El motor está configurado a 262.144, pero reserva 16.384 posiciones para el pool de drafts
(MTP + lookup), así que **la entrada útil medida es ~244.500 tokens**: 880.000 caracteres de
texto real (239.120 tokens) se procesan completos; 903.000 caracteres (≈245.4 k tokens) ya no.
Por encima del límite el motor **no devuelve error: recorta y se queda con la cola** del prompt
(la prueba de 940 k caracteres se sirvió con 11.389 tokens y `finish: stop`). Si un cliente manda
más de ~245 k tokens, el modelo solo ve el final. Candidato a `known-issues.md`.

Referencia 1 vs 1 en la misma máquina y con los mismos prompts: Qwen3.8-27B IQ3_S con DFlash2-7
daba **158,5** (8 prompts), **145,0** (código) y **127,9** (165 k de contexto) a 2.607 tok/s de
prefill. Qwen4 queda ~2,1x en decodificación y ~2,4x en prefill con el mismo techo de 262.144.

## Palancas probadas y descartadas

| Palanca | Resultado |
|---|---|
| `--kv-resident all` a 262.144 | **OOM** (`cudaMalloc`) incluso con rk8v4, chunk 512 y sin slots de estado. La KV tiene que quedarse en host. |
| DFlash2 injertado (`--spec dflash2 --draft-tokens 4 --draft-min-p 0.7`) | El injerto es correcto (81 objetos, 91 bindings), pero a 262.144 **no entra**: OOM en `cublasCreate`/`cudaMalloc` con chunk 2048 y con chunk 1024 + `--device-state-slots 0`. Solo cabría bajando cuantización (IQ3_S) o contexto, y ninguna de las dos es aceptable. |
| `--spec mtp --draft-tokens 3` | Peor: 317,2 vs 329,4 en los 8 prompts; 266,5 vs 279,0 a 165 k. Además desactiva las propuestas por n-gram. El automático (2 drafts + lookup) es el bueno. |
| `--prefill-chunk 8192` | El motor lo limita a 4.096: resultados idénticos a 4096 y mismo consumo. 4096 es el máximo efectivo (1.024→6.345 t/s, 2.048→6.644, 4.096→7.670). |
| `--draft-min-p 0.5` sin `--spec` | No-op en modo automático: 328,2 vs 329,4 t/s y aceptación idéntica (0,681 / 0,729). La bandera solo actúa con `--spec` explícito. |
| `--fast-prefill-kernel` | Sin efecto con KV rk8v4: prefill a 165 k 7.670 vs 7.718 t/s, decode 284,8 vs 285,6. |
| `--prefill-cublas` | Sin efecto con `--prefill-chunk 4096` (que ya era el máximo): 350,7 / 332,4 / 285,1 y prefill 7.648, todo dentro del ruido. La doc lo recomienda con chunks grandes, y ya lo estábamos usando. |
| `--adaptive-mtp` | El motor la rechaza sin `--spec` (`--adaptive-mtp requires --spec mtp\|dflash…`), y forzar `--spec` desactiva las propuestas por n-gram. Descartada. |
| Pack de reutilización (`--host-state-slots 32 --progress-anchor-tokens 2048 --context-cache-policy rolling --preserve-thinking`) | Paridad: 333,8 vs 333,1 t/s; segundo turno 1,73 s vs 1,71 s con 35.242 tokens cacheados. La reutilización ya estaba al máximo con `--derive-session-keys --auto-long-anchors`. |
| `--ngram-residency ram-hot` | Exige perfil caliente (`ninfer-ngram-profile`); sin él el arranque falla. Queda `ram` + `--ngram-lock`. |
| tabla Q8_0 en vez de IQ4_NL | No aplica: el artefacto nombra IQ4_NL. |
| `--loop-adapter` (más calidad) | No es palanca de velocidad: en el 3090 del autor baja de 240 a 155 t/s. Solo si se prioriza calidad. |
| `--expert-residency host` (1 M de contexto) | Posible (~124 t/s en 4090 según el autor), pero es lo contrario de máxima velocidad. |
| `max-concurrency 2` a 262.144 | No cabe: el estado y la KV del segundo slot no entran con 682 MiB libres. |

## Halocline 0.5.0 (Basalt en sm_89): 1 vs 1 medido

Mismo host, mismos prompts, greedy, 1.024 tokens, techo 262.144, `--spec 8 --kv int8 --vision dynamic`,
pack **UD-Q6_K_XL** (50,03 GiB, tabla n-gram incluida) servido desde NVMe.

| Carga | NInfer IQ4_XS (actual) | Halocline Q6_K_XL | Ventaja NInfer |
|---|--:|--:|--:|
| 8 prompts reales | 333,1 | 165,6 | 2,01x |
| Código estructural | 350,6 | 154,8 | 2,26x |
| 165 k, decode | 285,6 | 150,1 | 1,90x |
| 244 k, decode | 238,8 | 188,2 | 1,27x |
| 165 k, prefill | 7.718 | 6.205 | 1,24x |
| 244 k, prefill | 7.126 | 7.316 | 0,97x (empate) |
| Segundo turno (35 k cacheados) | 311,1 | 200,8 | 1,55x |
| Imagen 640x360 | 0,40 s | 1,50 s | 3,75x |
| VRAM | 23.941 MiB | 23.575 MiB | — |

Aceptación de drafts: 0,68–0,73 en NInfer (MTP 2 + n-gram) frente a 0,68–0,76 en Halocline (`--spec 8`);
el `hit` de caché de expertos de Halocline es 97–99%.

Lo que cuesta arrancar este motor en este host (todo reproducido):

- El binario exige **glibc 2.43**; la imagen de NInfer (más antigua) lo rechaza. Se ejecuta en
  `ubuntu:26.04` con la libcudart 13 del proyecto montada (`-v …/cuda/lib64:/cuda -e LD_LIBRARY_PATH=/cuda`).
- Necesita **`--ulimit memlock=-1`**: con el límite por defecto (8 MiB) la copia residente de expertos
  falla y el motor lo reporta como `RAM ran out loading (… MiB free)`, que despista. En host no se puede
  subir sin root, así que va en contenedor.
- Con `--mmap-experts` evita la copia residente en RAM; sin él no arranca con 40 GB libres.
- El pack **debe estar en NVMe**: desde el HDD (`sdb`) la tabla n-gram en lecturas de 4 KiB deja el
  motor en **11 tok/s y prefill de 4–14 t/s**; en NVMe, 155–200 tok/s y prefill de 7,3 k.
- El servidor Python del release necesita `jinja2` y compañía en `lib/halocline/.venv` (no viene hecho).

Veredicto: Halocline no compite en velocidad — NInfer gana en todas las cargas, por 1,3x en el peor caso
(244 k) y más de 2x en el uso normal. Su razón de ser es la **calidad**: Q6_K_XL (KLD 0,027 / top-1 93,3%
según su autor) frente a IQ4_XS (0,066 / 89,7%), un pack de 50 GiB que NInfer no puede colocar en una 4090.
Queda como motor de "máxima calidad" para trabajos puntuales, no como sustituto.

## Basalt-Ada (fork de Basalt 0.7.0 para sm_89): 1 vs 1 con el MISMO quant

Compilado aquí (`-DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=qwen4exp`, nvcc 13.4 del proyecto,
`-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK` porque el cccl instalado es 13.3), pack UD-IQ4_XS convertido
desde el GGUF de Unsloth + DFlash2 de RadixArk injertado, servido en contenedor `ubuntu:26.04` con
`--ulimit memlock=-1` y las libs CUDA 12 del sistema montadas (`libcudart`, `libcublas`, `libcublasLt`).

| Carga | NInfer IQ4_XS | Basalt-Ada IQ4_XS | Ventaja |
|---|--:|--:|--:|
| Código estructural | 350,6 | **489,1** | Basalt +39% |
| 8 prompts reales | 333,6 | 343,4 | Basalt +2,9% |
| 165 k, decode | 285,6 | 268,5 | NInfer +6% |
| 244 k, decode | 238,8 | 245,7 | Basalt +2,9% |
| Prefill 165 k | 7.718 | **11.154** | Basalt +45% |
| Prefill 244 k | 7.126 | **11.135** | Basalt +56% |
| Segundo turno (35 k) | 311,1 | 283,7 | NInfer +9,7% |
| Visión 640x360 | 0,40 s | 0,46 s | empate |
| VRAM | 23.941 MiB | **20.251 MiB** | Basalt −3,7 GiB |

Repetido dos veces: 489,1/488,9 en código y 343,4/343,2 en los 8 prompts (estable).
Aceptación de draft de Basalt: 48–54% con DFlash2 y `--spec 8`.

**A/B definitivo: 3 pasadas de los 8 prompts reales por motor, mismo quant.** Las diferencias
quedan muy por encima del ruido de repetición (cada motor varía <0,5% entre pasadas).

| Métrica | NInfer (3 pasadas) | Basalt-Ada (3 pasadas) | Δ |
|---|--:|--:|--:|
| Decode, 8 prompts reales | 333,35 / 333,15 / 333,00 (mediana 333,2) | 343,49 / 344,22 / 344,00 (mediana 344,0) | Basalt +3,2% |
| Decode a 165 k | 285,1 | 267,8 | NInfer +6,5% |
| Decode a 244 k | 238,9 | 244,4 | Basalt +2,3% |
| Prefill a 165 k | 7.646 | 11.158 | Basalt +46% |
| Prefill a 244 k | 7.094 | 11.075 | Basalt +56% |
| TTFT con 165 k | 21,6 s | 14,8 s | Basalt −31% |
| TTFT con 244 k | 34,5 s | 22,1 s | Basalt −36% |

Tiempo de pared por turno (prompt de 244 k + 256 tokens de respuesta): NInfer 35,6 s, Basalt 23,2 s
→ **35% menos**. El 489 tok/s de la prueba de código era un artefacto de un prompt corto con 80% de
aceptación; con el juego real de prompts el decode es prácticamente empate y la ventaja de Basalt
está en el prefill, que es lo que domina en conversaciones largas.

Lectura: con el mismo quant, Basalt-Ada gana donde duele en uso agéntico (prefill +45–56% y salida
estructurada cuando la aceptación es alta) y empata en el resto, perdiendo solo en prosa a 165 k y en
el segundo turno. Además deja 3,7 GiB de VRAM libres. Frente a Halocline (mismo linaje) es un 55%
más rápido: los kernels Ada de este fork sí marcan diferencia.

Coste operativo a cambio: compilar desde fuente, contenedor con memlock ilimitado, libs CUDA 12
montadas y el pack en NVMe. No es una imagen mantenida como la de NInfer.

## Publicación (2026-12-08)

Ambos motores están publicados en `llm-server` como modelos distintos, cada uno en su GPU:

| Modelo | Motor | GPU | Contexto | Decode (8 prompts reales, por `:11436`) |
|---|---|--:|--:|--:|
| `Qwen4-35B-A3B-Basalt` | Basalt-Ada IQ4_XS | 0 | 262.144 | 342,9 tok/s |
| `Qwen4-35B-A3B-UD-IQ4_XS` | NInfer IQ4_XS | 1 | 262.144 | 336,2 tok/s |

Medido por el path público, coincide con la medición directa (344 / 333): el gateway no distorsiona.

Cómo se elige el motor: **por el artefacto**. `ninfer-server` hace `exec basalt-server "$@"` cuando
el `--artifact` acaba en `.basalt`, antes de parsear argumentos (si se hace después, `"$@"` ya está
consumido y el shim recibe la línea vacía). Así el catálogo no necesita un backend nuevo: ambos son
"familia contenedor" con el mismo contrato `--port/--artifact/--gpu` + flags.

Trampa de despliegue: `llm-server` **no ejecuta el código del repo** sino la copia instalada en
`~/.local/opt/llm-server/python/llamacpp_stack/` (`LLM_SERVER_PYTHONPATH` del env). Parchear solo el
repo no cambia el render; hay que replicar el cambio en la copia instalada o `llm-server update`
seguirá generando el comando antiguo.

## Notas de integración

- `ninfer-server` (wrapper de `~/.local/bin`) reescribe rutas anfitrión de flags extra a su
  ubicación en el contenedor (`/models/...` o montaje `/auxN`), necesario para `--ngram-table`
  declarada en el catálogo. Sin eso, el flag apunta a una ruta que no existe dentro del contenedor.
- El gateway publica `api_ctx_factor 0.5`; el motor sirve 262.144, el cliente ve 131.072.
- Los drafts por n-gram (copiar texto) solo existen sin `--spec` explícito.

## Fuentes

- `iamwavecut/ninfer-all` · `docs/qwen4-35b-a3b.md` (tablas de 3090/4090/5090, DFlash2, loop adapter).
- `WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3` y `WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3` (tarjetas y comando de conversión).
- `RadixArk/Qwen4-35B-A3B-Dflash2` (drafter) y `scripts/pods/attach_dflash2.py` del repo de NInfer.
- `jesdga95/basalt` (Basalt 0.7.0): exige compute capability 12.0; no arranca en sm_89.

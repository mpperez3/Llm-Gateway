---
memory_file: events
version: 1
updated: 2026-12-17
load: on_demand
scope: repo
---
# Memoria de eventos

Cronología de lo que pasó, lo que se decidió y lo que se midió. **Más reciente arriba.**
Formato: `fecha · evento · resultado · evidencia`.

Este fichero es un log, no un documento: se añade, no se reescribe. Mantener ≤ 60 entradas;
al pasar de ahí, mover las más antiguas a `events-<año>.md`.

## 2026-12

- **2026-12-17 (failover por salud implementado en la federación del gateway)** · `federation.probe_peer` guarda `loaded`; nueva `failover_decision()`; en `_handle_openai_chat_completions`, si el modelo local no está cargado según `get_loaded_model_ids()` y la decisión normal no derivó, se deriva a un peer que YA tiene el modelo cargado (evento `federation_evaluated` con `failover:true`, `reason:local_not_loaded`) y se lanza `warm_route_via_llamaswap` en un hilo para recargar local (evento `federation_failover_warm_started`). Verificado en vivo a las 11:07 UTC con contenedores locales parados: petición servida por rig con `local_not_loaded`; contenedor local recargado en ~40 s. Tests: `tests/test_federation_failover.py` (14 pass con test_federation.py); suite completa 1749 passed / 6 skipped. Instalado en ~/.local/opt/llm-server/python; reiniciado solo llm-server-manager. Además: spill ya no deriva prompts >40k al rig (`max_prompt_tokens_to_spill: 40000`, `slots: 4`, `peer_prefill_tps: 2500`); EXL3 sigue en el catálogo (decisión del usuario). Pendiente: identificar el proceso que a las 10:54 y 11:03 UTC manda pares de peticiones `max_tokens=128` a `qwen3.8-27b-EXL3` (vigilante `ss -tnp :11435` activo).


- **2026-12-17 (queja de clientes '60s waiting for first stream chunk' a las 11:29: spill de prompts enormes al rig)** · Un request de 146.826 tokens llegó a las 10:28:34 UTC, se derivó a `rig` (1 slot, prefill medido ~2,5k t/s → 58 s de prefill solo) y tardó 181 s en total; los siguientes spills (52k y 29k) hicieron cola en el único slot del rig → los clientes superaron su watchdog de 60 s. La fórmula de federación decidía derivar porque `spill_cost = prompt/3400 + 15 = 58,2 s < local_wait = 60 s` (el grupo declaraba `slots: 1` aunque local tiene 4 carriles: 2 réplicas × max_running 2). Arreglado en `conf.json` (backup `.bak-fed-spill-*`): `slots: 4`, `max_prompt_tokens_to_spill: 40000` (los prompts largos se quedan en local: 146k → prefill ~15 s a 10k t/s), `peer_prefill_tps: 2500` (medido real del rig), `prefer: [rig, ada41]` (antes solo rig). Aviso: los spills a un peer con 1 slot siguen pudiendo encolar; con el tope de 40k el prefill del peer es ≤16 s. Federación local revisada: rechazos 39 (todos 09:34-09:45 UTC durante rebuild del rig), 2 fallos (reinicios míos); `spill_routed` se registra al *terminar* la respuesta, no al derivar.


- **2026-12-17 (federación revisada; .41 despierto; pin EXL3 en Hermes local quitado)** · Federación: 54 `spill_routed` hoy; los 39 `spill_rejected_by_peer` (34×400, 4×503, 1×500) son TODOS de 09:34-09:45 UTC (mientras el rig estaba roto por el MTP/conversión) y los 2 `spill_failed` (broken pipe 10:44, write timeout 11:01) coinciden con mis reinicios del router del rig; desde 10:15 UTC ningún rechazo y el rig sirve spills de 86-100k (86-91 t/s). `ada41` y `rig` responden con ctx 1.032.192. El .41 reinició (uptime 24 h; RAM 219 GB libres) y ya corre la receta de local en sus 2 GPUs (ctx 1.048.576, nvfp4, kv-resident 131072, max_running 2, spec 6, ablate, ctx_size 1.032.192, 22,3 GiB/GPU); respuesta corta OK a 76-88 t/s, pero a las 10:21 UTC tenía peticiones largas en cola de 4-5 min de un cliente `python-requests`. Pin EXL3: `~/.hermes/config.yaml` → custom_providers → 'Local (127.0.0.1:11435)' tenía `model: qwen3.8-27b-EXL3`; cambiado a `Qwen4-35B-A3B-Basalt` (backup .bak-exl3pin-*); no había tráfico ni modelo EXL3 cargado hoy (0 peticiones). Requiere restart de Hermes.


- **2026-12-17 (misma receta en el rig: 1M ctx con kv nvfp4 + kv-resident 131072)** · Replicada la receta de local en el Basalt-Ampere del rig: `max_context 1048576`, `kv nvfp4`, `kv_resident 131072`, `max_running 1` (con `max_running 2` + DFlash2 el arranque falla: `dflash2: the weights do not fit on the device`), `ple_io ram`, `spec 8`, `vision dynamic`, `ctx_size 1032192` (publicado). Carga 34,2 GiB en 89-91 s (`cuda0=13,0 GiB ram=0,9 n-gram=20,3`), `kv 0.8/2.3GiB cuda0 elastic ceiling=1048576`, VRAM GPU0 19,8-20,9 GiB de 24,5. Probado prompt de **298.354 tokens** vía router: 200 OK, prefill 2.528 t/s (118 s), finish stop. Tráfico real: `pp=378715 2479t/s tg=115 113t/s acc=80%`, `pp=298354 tg=2 40,8t/s` (2 tokens). Federación local: peer rig ctx 1.032.192. El `error: dflash2: the weights do not fit on the device` y el `share cuda0` de un reinicio doble son inocuos si se vuelve a `max_running 1`.

- **2026-12-17 (Basalt-Ampere en el rig .50; Qwen4 GSQ-RCO IQ3_XXS sustituye a NInfer)** · Motor `dunkman/Basalt-Ampere` v0.7.2-ampere.1 (fork sm_86) nativo en `~/llm-tests/basalt-ampere` (tarball de release + `.venv` con requirements). El wrapper `~/.local/bin/ninfer-server` despacha `*.basalt` a `basalt serve` y deja NInfer para el resto (backup `ninfer-server.bak-pre-basalt`). Pack convertido **en el rig** desde el GGUF de ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (shard1 + ngram Q8_0 verificados contra sha256 de HF) con `--compat-bf16` (hc8, obligatorio en sm_86) + `--mmproj` BF16; el MTP de `mtp_fetch.py` NO vale (descarga Qwen3.8-Flash-Next, 320×10240 ≠ 256×8192 de Qwen4 → `mtp: no 8-bit copy of attn_hyper_connection...`), así que se injertó DFlash2 de RadixArk (790 MB) con `--drafter ... --into`. `--ple-io ram` obligatorio: con `direct` prefill 2,3k / decode 71 t/s; con `ram` (tabla n-gram 20,3 GiB en RAM) prefill 3,1k / decode **208-234 t/s**. Catálogo rig: `Qwen4-35B-A3B-Basalt` (retirado `Qwen4-35B-A3B-UD-IQ4_XS` NInfer), `ctx_size 245760`, `max_context 262144`, kv int8, spec 8, vision dynamic, max_running 1; `api_ctx_factor 0.5→1.0`. Carga: 34,2 GiB en 99 s (cuda0 13,0 + ram 0,9 + n-gram 20,3 GiB); VRAM GPU0 18,9/24,5 GiB. **Antes** NInfer: ctx 263.168, decode ~227-267 t/s. **Después** Basalt-Ampere: ctx motor 262.144 / publicado 245.760, decode 208-234 t/s. Federación local: peer rig → `Qwen4-35B-A3B-Basalt` / 245.760, ada41 → 1.032.192; ya derivó 1 petición (10:27, 144,3k tok).

- **2026-12-16 (curva decode vs contexto, protocolo limpio; max_context se queda en 1.048.576)** · Medido con 1 slot, mismo prompt sintético (aceptación 100 %), 80 tokens de salida, thinking off y verificando en `/slots` que no hay otra petición durante el decode (si la hay se repite). Decode tok/s: 1.988→318; 15.891→467; 65.081→475; 130.161→410; 260.318→412; 390.478→390; 520.636→365; 650.793→377; 780.950→339; 911.108→348; 1.015.870→314. Prefill 11,7k→8,5k tok/s (TTFT 120 s a 1M). No hay caída abrupta: la curva baja ~34 % de forma gradual de 65k a 1M. Los valores contradictorios previos (65 tok/s a 1M, 4,6 tok/s) eran artefactos: 65 salió de una respuesta de 2 tokens y de aceptación de drafter ~60 % (prosa) frente a 100 % (lista 1..60); 4,6 fue solape con tráfico real (2 slots en la misma GPU). Se revierte el 262.144 que se había puesto por error y quedan local y .41 en `max_context=1048576`, `ctx_size=1032192`.

- **2026-12-15 (incidente 02:15, sin pérdida propia)** · Un cliente reportó «fallback desde las 02:15». El stack local **no** cayó: manager y router activos desde el 14-dic 09:26 con `NRestarts=0`, sin OOM ni Xid; el router seguía vivo en el hueco (sus monitores de performance a las 02:14:54, 02:25:09 y 02:35:29). Entre las **02:07:50 y las 02:38:43** entraron **cero** peticiones (0 eventos en `api-requests.log`; última antes `finish_reason=tool_calls`, reanuda con `replica_cache_warm_failed`). Único fallo objetivo en la ventana: red saliente (Telegram `ConnectError` 02:07:45, `Bad Gateway` 02:12:44, `ReadTimeout` 02:13:10). Hermes está con `provider: opencode-go`, `fallback_providers: []`; ni `agent.log` ni `state.db` guardan el aviso. El gateway no registra IP de cliente en `openai_chat_request` (sólo `request_id`), así que no se puede saber quién llamó.
- **2026-12-10 (evaluación)** · `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B` investigado y **no adoptado**: sidecar de 24 MB (11,75 M params) que itera las capas 12..28 hasta 3 pasadas (40/56/72 efectivas) sobre `Qwen/Qwen4-35B-A3B-FP8` (33 shards, ~35 GB). Inservible en Basalt/NInfer (el bucle no se expresa en un pack); en vLLM sería posible (`vllm.general_plugins` + `VLLM_LOOPED_CKPT`) pero exige pesos FP8 y sólo cabe en las Ada con TP=2. Coste ~1,37× por token en adaptativo (T̄ 1,92). Cifras autoinformadas, 0 descargas. Detalle: `docs/ADAPTIVE-LOOPED-QWEN4.md`.
- **2026-12-10 (despliegue remoto)** · Basalt + pack GSQ desplegados en `sing-mgpu04` (2× RTX 4500 Ada, 24 GB, sm_89): pack copiado (29.993.269.083 B, sha256 `bf3734c5…` idéntico al local y al del hub), motor en `~/llm-tests/basalt-ada` y wrapper `ninfer-server` reescrito para **podman rootless sin CDI** (el host no tiene docker ni sudo; el GPU entra por bind-mount de `/dev/nvidia*` + librerías del driver). Publicado `Qwen4-35B-A3B-Basalt` con **ctx 376.832**, 14,9 GB en la GPU 0, `every expert is resident`, KV elástico 0,5/4,1 GiB. **Medido allí (bloque `timings`, caché fría con nonce)**: 2,7k → prefill 4.525 / decode 166 t/s; 48k → prefill 4.963 / decode 106 t/s; carga en frío 100 s (la primera cifra de 63 t/s era ruido de arranque, no del motor). Frente al 4090 local (9,2-9,7k / 238-251) encaja con el hardware: la 4500 Ada tiene ~la mitad de cómputo y 432 GB/s frente a 1.008. · Trampa: el venv del árbol apunta a `/home/martin/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu` (sin la versión de parche), así que hay que montar ese prefijo dentro del contenedor y crear el alias del directorio; si no, `cannot run /b/.venv/bin/python`.
- **2026-12-10 (réplicas y warmup)** · Réplicas reactivadas (`replicas.enabled: true`, `max: 1`, y por modelo en Basalt `vram_mib: 16000`): se crean 23 rutas `__replica_0` y se verificó que la de Basalt carga en la GPU 1 y responde 200. El **warm-up del router deja de fijar un modelo al arrancar**: pasa a `router_warmup.enabled` (por defecto **off**) y registra `router_warmup_skipped`; tras reiniciar, las dos tarjetas quedan a 18 MiB hasta que llega una petición. Evidencia: `config.yaml` (ruta `__replica_0`), `nvidia-smi`, log de peticiones.
- **2026-12-10** · Promocionado el pack **GSQ-RCO IQ3_XXS** (27,93 GiB, sha256 verificado) a producción: `ctx` 393.216 (publica **376.832**, +35 %), KV `k8v4`, `spec 6`, visión. Pesos en tarjeta 14,8 GB frente a 20,2 del IQ4_XS. Verificado en producción: 80k → prefill 9.758 / decode 238; aguja a **339k tokens** con documento real → prefill 9.175 / decode 251,5 y código recuperado; visión transcribe la tabla y calcula bien la media; **0/4 bucles** en prosa, código, JSON y CoT. Evidencia: `post_promote.py`, logs `/tmp/basalt-pre.log`. · El 'acantilado a 300k' anterior era un contenedor huérfano ocupando 14,8 GB de la GPU 1: con la tarjeta limpia la colocación dice `every expert is resident` y no hay caída.
- **2026-12-09 (noche, 3)** · Basalt en producción pasa a `--kv k8v4` con ctx 294.912 (publica 278.528) y `--spec 6`. Medido en la GPU 1 a 80k tokens: k8v4 decodifica 250 t/s (int8: 241) y la aguja a 80k se recupera; barrido de especulación: spec6 251,6 · spec8 243,7 · spec0 160,8 · spec6+relaxed 234,1 → la especulación vale +56 % y el pack prefiere 6 drafts con drafter DFly2/DSpark. Evidencia: `spec_sweep.json`, `k8v4_check.py`.
- **2026-12-09 (noche, 2)** · Corregido el 503 "first request owns the load" que hacía saltar a los clientes a otro modelo: el gateway espera la carga (60 s) en vez de rechazar. Aplicado `--fit-max-tokens` y `--answer-room auto` en Basalt (verificado: 107.871 tokens de prompt con `max_tokens` 200.000 → 200 OK) y **revertido** `--reasoning-budget-tokens` global, que convertía "Di OK" en 111,6 s. Palanca de contexto medida: KV `k8v4` sube a 294.912 y con visión en CPU o `q4_0` llega a 393.216; `--parallel` descartado (no cabe con visión a 262k); `--model-cache-mib` no aplica porque el ciclo de vida lo lleva llama-swap.
- **2026-12-09 (noche)** · A/B riguroso Basalt vs Nefon (3 repeticiones, caché fría forzada con nonce, alternancia A/B, telemetría de GPU: ambos a ~2.700 MHz y 60 °C). Medianas a 80k tokens: Basalt decode 241,4 t/s y prefill 11.174; Nefon base 187,1 y 9.163; Nefon+photon 161,5 y **37.616**. Resultado: Basalt gana decodificación en todas las bandas (+10/+23/+29 %); photon multiplica el prefill ×4,1 pero cuesta −14 % de decode. Evidencia: `/mnt/workvol2/nefon/ab_base2.json`, `ab_photon.json`.
- **2026-12-09 (tarde)** · Visión con EXL3 verificada: Nefon **no tiene** torre de visión (cero código, cero flags), pero `exllamav3` v1.7.1 sí (`Qwen4MoeVLModel` + torre Qwen3.5-VL). Probado con el pack abliterado EXL3 4bpw en GPU 1: transcribe bien nuestra tabla de notas. Rendimiento medido en 4090: exllamav3 decodifica 173-179 t/s y prefill 1,6k t/s a 9,8k; Nefon 187-223 y 4,2k; Basalt 157-313 y 6,6-10,2k. Evidencia: `/mnt/workvol2/nefon/bench_exl3.json`, logs en `/tmp/exl3vision.log` y `/tmp/exl3bench.log`. · Resultado: EXL3+visión es viable, como motor secundario en GPU 1; no mejora a Basalt en prefill.
- **2026-12-09** · Se prueba Nefon (`catonooka/nefon`) + pack Heretic-Abliterated EXL3 4.0bpw
  en la GPU 1 con el servicio en mantenimiento (Qwen4-35B-A3B-Basalt público en GPU 0).
  Resultado: compila (sm_89, CUDA 13.4) y carga limpio (23,4 GiB de arena, 470 k tokens de KV,
  128 shards n-gram, ~7 min), decodifica ~220 tok/s, pero **la salida es degenerada en todos los
  modos** (greedy, temp 0,6, thinking off/low, chat y Anthropic, arena grande y pequeña, con y
  sin prefix ring) y el motor **no soporta visión**. Descartado. Evidencia: logs en
  `/mnt/workvol2/nefon/serve4.log` y `serve5.log`, binario en
  `/mnt/workvol2/nefon/nefon/nefon/build/nefon-serve`.
- **2026-12-08 (tarde)** · Se publica Qwen4 con dos motores en paralelo: Basalt-Ada IQ4_XS en GPU 0
  y NInfer IQ4_XS en GPU 1, ambos a 262.144, tras medir 3 pasadas por motor. · Resultado: Basalt gana
  prefill (11,1k vs 7,1k t/s) y TTFT (−31/−36%), decode empatado (344 vs 333); 342,9 y 336,2 tok/s por
  el path público. · Evidencia: `docs/QWEN4-NINFER-4090.md`, `ab-results.jsonl`.
- **2026-12-08** · Llega Qwen4-35B-A3B y se busca su mejor configuración en una sola 4090. ·
  Resultado: `docs/QWEN4-NINFER-4090.md` con la config medida (UD-IQ4_XS 20,15 GiB, tabla
  n-gram IQ4_NL en RAM, MTP 2 drafts + lookup 15, KV rk8v4, 262.144, `prefill-chunk 4096`):
  **329 t/s** en 8 prompts reales y **279 t/s** con 165 k de contexto, frente a 158 y 128 del
  27B actual. Descartados por OOM a 262 K: `--kv-resident all` y el drafter DFlash2 injertado.
  3 drafts MTP es peor que 2. · Evidencia: `qwen4-bench-results.jsonl`.

## 2026-11

- **2026-11-12** · Se crea este sistema de memoria y las skills del proyecto a partir del
  análisis de 45 conversaciones (353 sesiones, 27 279 comandos). · Resultado: AGENTS.md pasa a
  router, memoria en `.opencode/memory/`, skills consolidadas en `.opencode/skills/`.
- **2026-11-10** · Comparativa NInfer vs AutoRound y revisión de config PCI tras reboot. ·
  Resultado: routing sticky por réplica; NInfer sirve rutas calientes tras arrancar
  llama-swap. · Evidencia: commits `b8daa09`, `5f2c7b6`, `2bf3634`.
- **2026-11-02** · Respuesta cortada en cliente; captura `#57` del guard. · Resultado: se
  documenta el corte por frame mixto vLLM y se separa en dos deltas.

## 2026-10

- **2026-10-31** · Una respuesta salió en chino (síntoma de calidad). · Resultado: se guarda el
  prompt completo como fixture de regresión antes de la respuesta.

- **2026-10-28** · Se aplica el parche 5 de vLLM + canario de stream. · Resultado: decisiones
  sobre speculative decoding y `--kv-cache-dtype auto` documentadas.
- **2026-10-26** · Tuning de kernel/receta y despliegue vLLM; paridad de `max_tokens` y
  reasoning con buun. · Resultado: `docs/VLLM-BETA.md` + parches con fuente.
- **2026-10-25** · Cambios de kernel: ¿mejoran la velocidad? · Resultado: se fija "máximo
  contexto siempre (264K)" y el protocolo de medición con prompts reales.
- **2026-10-20** · Se cargó una réplica con el modelo base activo habiendo un modelo en
  desuso. · Resultado: `prefer_base_over_replica` y política de eviction revisadas.
- **2026-10-19** · Regresión: EXL3 se quedó sin réplicas tras el cambio de política. ·
  Resultado: política general de GPUs, sin reglas por modelo. · Evidencia: `.omo/notepads/`.
- **2026-10-09** · Hermes solo detectaba un modelo. · Resultado: era configuración, no código;
  el contexto se reporta crudo (262144), sin reducir.
- **2026-10-05** · Tests con modelo real pasan a `stories260K` versionado. · Resultado: suite
  sin dependencia de un 27B.
- **2026-10-04** · Investigación de reutilización de KV cache en Qwen3.5 híbrido. · Resultado:
  `docs/kv-cache-reuse-hybrid-qwen35.md` (checkpoints, LCP, `preserve_thinking`).
- **2026-10-03** · El tool-repair rompía thinking y respuestas; se diseñó el placement runtime.
  · Resultado: repair por flag, streaming sin buffer; `docs/runtime-placement-policy.md`.
- **2026-10-01** · Se implementa mmproj lazy y se compara DFlash2 vs MTP. · Resultado: MTP
  viable; DFlash2 OOM en 24 GB. · Evidencia: `docs/DFLASH-SPEC.md`.
## 2026-09

- **2026-09-30** · Compatibilidad de `qwen3.8-27b-EXL3` con `mmproj`. · Resultado: se parchea
  buun para cargar mmproj nativo y se arranca la línea DFlash.

- **2026-09-29** · Limpieza de caché de Hugging Face y backups de migración. · Resultado:
  modelos ya presentes en `models/` no se re-descargan.
- **2026-09-16** · Migración `heimdall-gateway → llm-server` muy defectuosa (modelos, certs,
  token, binarios no portados). · Resultado: lista de errores convertida en invariantes 8–15 y
  en `known-issues.md`. **No debe repetirse.**
- **2026-09-15** · Renombrado a `llm-server` con alias deprecado. · Resultado: migración
  copy-if-missing + units nuevas.
- **2026-09-14** · Retirada de exllama legacy en favor de buun; barrido VBR/TCQ a 262K. ·
  Resultado: `cache_quant 4` y `grid_size` como palancas reales; el resto era ruido.
- **2026-09-13** · Respuestas malformadas de exllama (`useruser`, líneas en blanco). ·
  Resultado: fixtures de regresión + separación content/tool; kvarn8 revertido a kvarn4 por OOM.
- **2026-09-11** · Dedup de requests idénticas, rotación de logs y refactor del CLI monolito. ·
  Resultado: singleflight TTL 600 s, log diario por tamaño, `cli/` modular. · Evidencia:
  `.omo/plans/dedup-inflight-cache.md`, `.omo/plans/log-rotation-crash-diag.md`.
- **2026-09-09** · Con `parallel 2` no se procesaban dos queries simultáneas. · Resultado:
  causa en `ctx_size`/límite de concurrencia; probado con 10 peticiones concurrentes.
- **2026-09-04** · Cambio de `qwen3.8-27b-q4_1` a EXL3 3.5bpw; fallos de requests tras las
  23:00 por jinja/afinidad. · Resultado: backend exllamav3, jinja y logs corregidos.
- **2026-09-01** · beellama respondía 200 directo pero 500 vía gateway. · Resultado: ruteo y
  `PATH` del wrapper; concurrencia verificada.

## 2026-08 y anteriores

- **2026-08-31** · Se añade comando de update para dependencias registradas (llama.cpp,
  llama-swap, vLLM) y guía de instalación para LLMs. · Evidencia: `docs/LLM_INSTALL.md`.
- **2026-06-18** · `stream disconnected before completion` en el cliente. · Resultado:
  flattening de tools solo existía en el superserver; clientes en `:11434` no lo recibían.
- **2026-06-15** · Pérdida de configuración al reinstalar (`llama_server_defaults`, `idle_ttl`,
  `api_key`). · Resultado: merge no destructivo, `#` en JSON, error con línea. **Origen de los
  invariantes 8–12.**

## Protocolo

Añadir una entrada cuando: se despliega un cambio, se mide algo que contradice una creencia, se
corrige un incidente, o el usuario expresa una restricción nueva. Una línea, con evidencia
(commit, doc, log, sesión). No borrar entradas: mover a `events-<año>.md`.

---
memory_file: known_issues
version: 1
updated: 2026-12-10
load: on_demand
scope: repo
---
# Trampas conocidas

Errores ya cometidos en este proyecto (por agentes o por el código) con su causa y la acción
correcta. **Léelo antes de depurar cualquiera de estos síntomas.** Si repites uno de estos
errores, es un fallo del agente, no del usuario.

## Errores de agente (los que más veces han pasado)

| Síntoma | Causa | Qué hacer |
|---|---|---|
| El usuario dice "mentira", "no es cierto" | Se afirmó un estado sin comprobarlo (modelo cargado, paralelismo real, VRAM libre) | Verifica con `nvidia-smi`, `curl /v1/models`, `/api/replicas` y una request real antes de afirmar |
| Se cambió la config en vez de medir | Petición de benchmark interpretada como petición de tuning | Si piden comparación, **no toques producción**; mide y presenta tabla |
| Comparación inválida | Distinto quant, distinto `max_tokens`, draft desactivado, prompt sintético | Ver invariantes 16–19 y skill `llm-server-perf-bench` |
| Compilación/reinstalación innecesaria | No se comprobó si el componente ya estaba instalado | `llm-server info`, `--dry-run`, opción skip |
| Se rompió código para desactivar algo | Se ignoró que existía una flag | Buscar la clave en `config-keys --format json` primero |
| Fix aplicado solo en `:11435` | El cliente iba directo a `:11436` | Aplicar en ambos entry points o en el guard |
| Respuestas largas e incomprensibles | Explicación sin conclusión | Conclusión primero, detalle después, y solo si se pide |
| Se paró a medio trabajo | Se pidió confirmación ya dada | Terminar, verificar, reportar |
| Trabajo hecho en el host equivocado | Confusión local vs remoto | Confirmar host antes de tocar nada |
| Se citó un componente inexistente ("el guard") | Se inventó arquitectura | Verificar en `config.yaml`/código antes de nombrar componentes |
| Una skill nunca se dispara | Estaba en `skills/` (raíz) o duplicada en otra ruta | La única ubicación escaneada es `.opencode/skills/<n>/SKILL.md`; las copias viejas van a `.agents/skills/_archive/` |
| Memoria nueva no aparece en `git status` | `/.opencode/` estaba ignorado entero | Ya hay excepción para `.opencode/memory/` y `.opencode/skills/`; no la quites |

## Fallos técnicos recurrentes

| Síntoma | Causa | Qué hacer |
|---|---|---|
| Clientes: "Response Stopped — Repetition Detected" esporádico | El modelo entra en bucle de razonamiento. Nuestro guardián propio está **desactivado a propósito** (`LLM_SERVER_REPETITION_GUARD=0` en `llm-server.env`), así que el único freno es el del cliente Hermes: 16k caracteres y descarta el turno entero | **Decisión: el guardián NO se activa.** Es una mitigación, no la causa. La causa se ataca en el motor (`--thinking-loop-tokens`, presupuesto de razonamiento) y el guardián del cliente sigue siendo el último recurso |
| Parchear `_cli_impl.py` y que no surta efecto | El paquete re-exporta la implementación dividida: `resolve_request_reasoning_budget`, `render_llamaswap_config`, `_server_supports_or_unknown`, etc. viven también en `cli/*.py`, y esa es la que corre | Comprobar con `f.__code__.co_filename` antes de dar un cambio por hecho; el test tiene que parchear el módulo activo (`llamacpp_stack.cli.server_commands`), no `_cli_impl` |
| Captura con `content: ""` y `finish_reason: ""` (parece respuesta truncada) | El cliente cerró el stream (`Broken pipe`) y la rama de corte no guardaba lo que el motor ya había emitido | Arreglado: al cortar se parsea el buffer SSE y se conserva el contenido parcial con `finish_reason: "stream_interrupted"` (+ evento `openai_chat_stream_partial_kept`). Reproducible con `tools/stream_cut_client.py` |
| llama-swap **v280** no arranca: `config cannot use both 'groups' and 'matrix'` | `experimental.multi_instance_groups` añade `groups` y el render añade `matrix`; v280 lo prohíbe | Se descarta `groups` cuando hay `matrix` (en `refresh_multi_instance_groups` y tras cada `data["matrix"] = ...`). El matrix describe los mismos emparejamientos |
| Rig `sing-gpus-1`: `cudaErrorNoDevice` al arrancar NInfer | `/etc/environment` deja `CUDA_VISIBLE_DEVICES` **vacía**, y una variable vacía oculta todas las tarjetas | El wrapper debe hacer `unset CUDA_VISIBLE_DEVICES` cuando está vacía (no basta con exportarla) |
| Rig `sing-gpus-1`: `ptxas error: Feature 'mma with FP8 floating point type' requires .target sm_89 or higher` al compilar Basalt para sm_86 | Los expertos de Qwen4 en Basalt usan MMA **FP8** (`fp8_tma`, `model_qwen4exp_hc_fp8_mix`), que no existe en Ampere: la 3090 es sm_86 | Basalt no puede correr en 3090, y no es configurable (el propio `cmake/target_arch.cmake` sólo admite 89/120/121). En el rig se usa NInfer (263.168 ctx, 227-267 t/s); Basalt vive en las Ada (4090 y 4500 Ada) |
| Rig `sing-gpus-1`: `v3 component geometry is not registered as an executable target` | El build nativo de NInfer (26-nov) es anterior a los packs `.ninfer` v3 | Recompilar `iamwavecut/ninfer-all` para sm_86 (hecho: `~/ninfer-all/build/apps/ninfer-serve`); el fork `ternary-bonsai` no entiende v3 |
| llama-swap **v280** no arranca: `model X alias must not equal its own model ID` | v280 valida que `aliases` no repita el id del modelo; 3 entradas legacy del catálogo lo tenían y el render lo copiaba | Filtro al emitir (dos sitios: `_cli_impl.py` y `cli/replica.py`) **y** limpiar el catálogo (`aliases = [a for a in aliases if a != model_id]`). El id ya es seleccionable; el alias sobraba |
| 502 al cargar un modelo | Crash en load: OOM, ctx excesivo, draft incompatible, mmproj | Buscar `bundle_ref` en el JSON 502 y `*_with_bundle` en `api-requests.log.<fecha>[.partN]`; `llm-server logs --lines 200 --journal` |
| 500 `failed to start command 'vllm-server ...'` | El `PATH` de llama-swap no incluye `~/.local/bin` | `tr '\0' '\n' < /proc/$(pgrep -f llama-swap)/environ \| grep ^PATH=`; el wrapper debe exportar `bin_dir` |
| `429 overloaded` | `LLM_SERVER_MAX_CONCURRENT_PER_MODEL` alcanzado | No es un fallo del motor; revisar límite o réplicas |
| `503 model_loading` | Otro modelo cargando en un set de GPUs en conflicto | Esperar; el primer load gana. No forzar |
| `503` con víctima ocupada | El load evictaría un modelo con requests en vuelo | Esperar o cambiar placement; no matar el proceso |
| Modelo a 0,27 t/s | Offload a CPU por `tensor_split` < 1 o swap | Revisar `CUDA_VISIBLE_DEVICES`, `--tensor-split`, `nvidia-smi` |
| `cache = -1` / `cached_tokens` ausente | No hay prefix cache real | Es correcto en EXL3/buun/vLLM sin cache; no inventar el dato |
| Sin `slot print_timing` en journal | Solo llama-server lo emite | En EXL3/buun/vLLM usar `timings` del body y `/api/metrics/activity` |
| Contexto pequeño en el cliente | Metadata cacheada en el cliente | `curl /v1/models \| jq`; refrescar el cliente |
| Modelo desaparece tras migrar | Migración `heimdall-gateway → llm-server` incompleta | Revisar `catalog.json` nuevo y backups `*.pre-llm-server-migration-*` |
| Config corrupta o clave borrada | JSON inválido o merge incorrecto | `config-migrate` es idempotente y no sobrescribe; revisar `#` comments |
| Dos modelos se desalojan en bucle | Ambos necesitan la misma GPU | Asignación por render, largest-first round-robin; ver `docs/runtime-placement-policy.md` |
| KV cache reprocesa ~30k en un turno de 3k | `preserve_thinking=false` + plantilla posicional Qwen3.5 | Ver `docs/kv-cache-reuse-hybrid-qwen35.md` (checkpoints, LCP) |
| `llama-swap` descarga todos los modelos | Se escribió `config.yaml` en runtime | Nunca escribir runtime config; publicar rutas alternativas |
| El editor muestra `heimdall-gateway` en docs/skills | Nomenclatura antigua | El nombre actual es `llm-server`; `heimdall-gateway` solo como alias deprecado en código de compatibilidad |
| NInfer recorta el prompt sin avisar | Supera la entrada útil: `max-context` menos el pool de drafts (16.384). Con Qwen4 a 262.144 eso deja ~245 k tokens de entrada | Medir `prompt_n` en el `timings` de la respuesta; si es menor que lo enviado, el motor se quedó con la cola. Trocear o resumir antes de enviar |
| Un cambio de código no llega al servicio | `llm-server` importa la copia instalada en `~/.local/opt/llm-server/python/llamacpp_stack/` (`LLM_SERVER_PYTHONPATH`), no el repo | Parchea la copia instalada (o reinstala) y verifica con `llm-server update` + `grep` en `config.yaml` |
| Un arreglo en `cli/gateway.py` no tiene efecto en `:11436` | El guard está implementado **dos veces**: `cli/gateway.py` y `_cli_impl.py` (el CLI despacha al segundo) | Parchea ambos, o comprueba con un evento de log que la ruta nueva se ejecuta antes de dar el fix por bueno |
| Nefon (`catonooka/nefon`) es intermitente, no roto | Con el mismo binario y los mismos pesos: 12/12 coherentes en el pack stock y 12/12 en el abliterado, pero en ejecuciones anteriores ambos devolvieron repeticiones sin sentido en la primera respuesta. Deficiencias reproducibles: prefill 5,9k t/s a 80k (Basalt 10,2k), sin deltas SSE en varias peticiones (respuesta entera de golpe), el thinking por defecto se come `max_tokens` y deja `content` vacío, y **no tiene visión**. A favor: 470k tokens de KV en una tarjeta y prefix cache real (77,8k cacheados, 0,3 s). Medido 2026-12-09 en 4090/sm_89, CUDA 13.4 |
| Compilar exllamav3 (JIT CUDA) en esta máquina falla con "CUDA compiler and CUDA toolkit headers are incompatible" | CCCL 3.4 hace una comprobación rota para CUDA 13.x (compara 13 con 4) y el build además muere con SIGKILL dentro del scope de memoria de Hermes | Exportar `NVCC_PREPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK`, `CUDA_HOME=<venv>/lib/python3.12/site-packages/nvidia/cu13` (toolkit de pip, 13.4), PATH con el `ninja` del venv de llm-server, y lanzar el build bajo `systemd-run --user -p MemoryMax=90%` || Comparar motores con TTFT o con deltas SSE da números falsos | El TTFT incluye arranque de stream y primer token (daba 5,9k t/s donde el motor reporta 10,1k), y la caché de prefijo dispara el `prompt_per_second` a 276k en la segunda repetición | Usar el bloque `timings` del motor en ambos lados y **forzar caché fría con un nonce único por petición**; Nefon y Basalt exponen `prompt_per_second`/`predicted_per_second` || Poner `--reasoning-budget-tokens` en Basalt como valor global hunde la latencia | El flag es el presupuesto por defecto: el motor piensa hasta ese tope aunque el cliente pida `max_tokens: 8`, y termina con `end=length` y `content` vacío (aviso en su log: "max tokens reached while thinking, no answer"). Medido: "Di OK" pasó de 0,05 s a **111,6 s** con presupuesto 14.336 | Dejar que el cliente o el gateway manden el budget por petición; en el motor solo `--answer-room auto` y `--fit-max-tokens` || El cliente recibe `503 Model is loading; the first request owns the load` y salta a otro modelo | Nuestro gateway rechazaba al instante cualquier petición concurrente mientras otro dueño cargaba el modelo, y un cliente de agente interpreta ese 503 como proveedor caído. La carga en frío real (contenedor incluido) es de **30-43 s**, no 12 | El gateway ahora **espera** hasta `LLM_SERVER_LOAD_WAIT_S` (60 s) sondeando `/health` y sirve en cuanto el modelo está listo; verificado con 3 peticiones concurrentes en frío: 3 OK, cero 503 || Un pack GGUF de terceros convertido a `.basalt` no arranca: "verify: blk.N.attn_k.weight is not served natively" | GSQ-RCO (ISTA-DASLab) guarda `attn_k`/`attn_v` en **BF16**, y los kernels de verify de Basalt solo sirven ahí tipos cuantizados (el pack Unsloth oficial los tiene en Q8_0). Pasan `--spec 0`, `--no-capture`, `--no-pool` y `--expert-profile-save` y todos mueren en el mismo punto | Antes de convertir, requantizar `attn_k`/`attn_v` BF16 a Q8_0; el resto del reparto GSQ por tensor (expertos a IQ3_XXS) sí se conserva y es lo que da 100,2 % de calidad con 13,0 GiB de pesos || Descargas grandes de HF quedan corruptas con aria2 `-x8` | aria2 sale con código **7 o 22** (errores HTTP del Hub por exceso de conexiones) y deja el fichero con el tamaño correcto pero lleno de ceros; el motor lo detecta como `'utf-32-be' codec can't decode ... truncated data` y el sha256 no cuadra. Pasó con el pack NVFP4 oficial y con el GSQ de la comunidad | Bajar con `hf download` (valida hash por fichero y reintenta) o aria2 con `-x2 -s2 -m10 --retry-wait 5`; **siempre** verificar sha256 contra la API del Hub antes de probar un pack || Basalt decodifica a ~85 t/s y el log dice "an expert format the kernels do not cover" | El planificador dimensiona con la VRAM libre **en el momento de cargar**: si queda un contenedor anterior ocupando la tarjeta (o se reinicia sin esperar la liberación), manda ~7 GiB de expertos a la RAM del host y el rendimiento no se recupera hasta recargar | Comprobar `placed ram` < 2 GiB y `every expert is resident` en el log; si no, parar el contenedor y recargar con la tarjeta libre. Guarda automática: `tools/basalt_guard.py` + `basalt-guard.timer` (cada 5 min) |
## Reglas de diagnóstico

- Primero el dato, luego la hipótesis. Un log o un `curl`, no una teoría.
- Ante discrepancia entre lo que dice el agente y lo que dice el sistema, gana el sistema.
- Si dos intentos fallan, para y replantea con evidencia nueva; no hagas cambios aleatorios.

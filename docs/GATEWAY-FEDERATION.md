---
title: Federación entre gateways (derivación por carga)
status: implementado (`off|observe|on`)
date: 2026-12-10
scope: repo
---

# Derivar tráfico a otros gateways bajo carga

Idea: si el gateway local está saturado, mandar peticiones a un peer con capacidad libre (el
rig); si no hay peer, comportarse como ahora. **El problema real no es el enrutado, es la caché
KV**: una petición derivada llega a un nodo con la caché fría y paga el prompt entero otra vez.

## Regla de decisión

Derivar sólo si se cumple:

```
wait_local + service_local  >  spill_cost + service_peer
```

con `spill_cost ≈ prompt_tokens / peer_prefill_rate` (prefill en frío del peer).

Esto resuelve la mayor parte del conflicto sola: a 4-5k t/s de prefill en el rig, un prompt de
200k cuesta ~50 s de prefill, así que **nunca** se deriva; uno de 8k cuesta ~2 s y sí puede
compensar. La derivación queda limitada de facto a peticiones cortas, que son justo las que no
tienen caché que perder.

## Cómo se concilia con el calentamiento de KV

1. **Afinidad de prefijo.** Hash del prefijo (system prompt + primeros N tokens) → nodo que lo
   tiene caliente. Si el prefijo coincide con local, **no se deriva nunca**: es un hit, y
   moverlo lo destruye.
2. **Derivar sólo lo frío y corto.** Sin prefijo conocido y por debajo de un umbral (empezar en
   16k tokens). Ahí el re-prefill son segundos, no minutos.
3. **No se replica el KV, se replica el peso.** El KV depende del contenido; lo único
   precalentable de verdad es la carga del modelo. Con `ttl` alto y el modelo residente, el
   peer no paga arranque (50 s en el rig).
4. **Sesión pegada al nodo.** Un agente con conversación larga se fija a su nodo mientras viva
   la sesión: ahí es donde el KV reuse paga de verdad. La afinidad manda sobre la carga; mover
   una sesión viva es siempre peor que esperar.
5. **Equivalencia declarada.** Sólo se deriva dentro de un grupo explícito (`qwen4-tier`), y con
   una salvedad que hay que escribir: el rig sirve NInfer IQ4_XS y `sing-mgpu04` Basalt GSQ.
   Misma familia, **cuantización y motor distintos → salidas no idénticas**. Por eso el grupo es
   opt-in por modelo, con orden de preferencia, no un pool plano.

## Señales

| Ámbito | Señal | De dónde |
|---|---|---|
| Local | cola, latencia EMA de decode, slots ocupados | contadores del gateway (`api-requests.log`, estado de réplicas) |
| Peer | modelo cargado, latencia EMA, slots libres | `/health` + `/v1/models` + un `/api/capacity` nuevo (barato) |

Un ping de 1 token para medir al peer es caro y contamina su caché: si no hay `/api/capacity`,
mejor no derivar (modo conservador).

## Modos

- `off` (por defecto): nada cambia.
- `observe`: registra `spill_would_route` con el coste estimado y el nodo elegido, sin derivar.
- `on`: deriva según la regla anterior.

**Empezar en `observe`**  Como en el resto del proyecto, no se afirma que la derivación mejora
nada hasta medirlo: en `observe` se cuenta cuántas peticiones habrían cruzado el umbral y con qué
coste estimado.

## Configuración (`conf.json`)

```json
"federation": {
  "mode": "observe",
  "high_water_requests": 2,
  "low_water_requests": 1,
  "max_prompt_tokens_to_spill": 16000,
  "local_prefill_tps": 4500.0,
  "avg_service_s": 30.0,
  "groups": [{
    "id": "qwen4-tier",
    "models": ["Qwen4-35B-A3B-Basalt", "Qwen4-35B-A3B-UD-IQ4_XS"],
    "slots": 1,
    "prefer": ["ada41", "rig"],
    "peers": [
      {"name": "ada41", "url": "http://192.168.110.41:11436",
       "context_length": 376832, "models": ["Qwen4-35B-A3B-Basalt"]},
      {"name": "rig", "url": "http://192.168.110.50:11436",
       "context_length": 263168, "models": ["Qwen4-35B-A3B-UD-IQ4_XS"]}
    ]
  }]
}
```

Implementado en `llamacpp_stack/cli/federation.py` y enganchado en
`_handle_openai_chat_completions` (registra `spill_would_route` en modo `observe`; no mueve
tráfico). Probado: tres peticiones simultáneas producen el evento con `would_route_to`,
`local_wait_s` y `spill_cost_s`.

**El rig no es alcanzable hoy como peer**: su guard escucha en `127.0.0.1:11436`, no en la LAN.
Para usarlo hay que exponerlo (y `:11436` no tiene auth) o, mejor, un túnel SSH local →
`rig:11436` y apuntar `url` al túnel.


## Qué hace `on` (implementado)

Si la decisión sale con peer, la petición se reenvía a `<url>/v1/chat/completions` del peer y su
respuesta se relaya al cliente: JSON en no-stream, y los bytes SSE tal cual en streaming. Se
registra `spill_routed` con peer, bytes y coste estimado. Si el peer contesta distinto de 200 o
falla, se registra `spill_rejected_by_peer`/`spill_failed` y **la petición sigue por el camino
local** — nunca se genera dos veces.

Cada evaluación deja `federation_evaluated` (razón, carga, espera, coste) para poder responder
"¿por qué no cruzó esta?". Un fallo de la propia federación deja `federation_eval_error` en vez
de desaparecer en un `except: pass`.

Verificado end-to-end: con `high_water_requests=1` y dos peticiones seguidas, la segunda salió
`spill_routed` hacia `ada41` (687 bytes) y el camino local no se tocó. El camino de streaming
está escrito pero **no se ha observado disparado** todavía: en las pruebas la concurrencia no
llegó a superar el umbral.


## Peers en producción (2026-12-13)

| peer | url | ventana | modelos que sirve |
|---|---|---|---|
| `ada41` (sing-mgpu04, 2× Ada) | `http://192.168.110.41:11436` | 376.832 | `Qwen4-35B-A3B-Basalt` |
| `rig` (sing-gpus-1, 7× 3090) | `http://127.0.0.1:18050` → túnel SSH a `:11436` | 263.168 | `Qwen4-35B-A3B-UD-IQ4_XS` |

El rig escucha en `127.0.0.1` a propósito (su `:11436` no tiene auth), así que se alcanza con
`llm-server-rig-tunnel.service` (unidad de usuario, `ssh -NT -L 127.0.0.1:18050:127.0.0.1:11436`).

**El filtro de modelo es por el modelo pedido**: una petición de `Basalt` sólo puede ir a
`ada41`; una de `UD-IQ4_XS` sólo al `rig`. Comparar con lo que el peer publica (en vez de con lo
que pide el cliente) dejaba pasar Basalt a un nodo con otra cuantización y otro motor.

Verificado: dos peticiones concurrentes de `UD-IQ4_XS` → `spill_routed peer=rig` (838 y 813 bytes,
~50 s por la carga en frío del rig).


## Fallo a mitad de un spill (2026-12-13)

Un peer que muere **después** de enviar cabeceras no puede caer al camino local: ya hay una
respuesta de 200 en vuelo y una segunda escritura en la misma conexión deja al cliente con un
stream cerrado limpiamente y **sin `finish_reason`** — exactamente el síntoma que reporta un
cliente como "Response truncated". Ahora, si el relay falla tras empezar, se emite un evento de
error SSE y `data: [DONE]`, y la petición no se reintenta en local.

Los streams derivados **no pasan por `openai_chat_total`**, así que no aparecían en el recuento
de cierres: por eso el síntoma no se veía en el log. Se registran como `spill_routed` (con bytes)
o `spill_failed` (ahora con `after_start`).


## Por qué no derivaba con carga real (2026-12-13)

`max_prompt_tokens_to_spill` valía **16.000** y el tráfico real de agentes lleva 15-18k tokens de
prompt por turno: **945 de 1.483** decisiones morían en `prompt_too_long_to_repfill` sin llegar a
mirar la cola local (que esperaba 60-240 s). El tope fijo no protegía de nada — el límite real es
el contexto del peer, que ya se comprueba peer a peer.

Ahora `max_prompt_tokens_to_spill: 0` (sin tope) y el coste de derivar es honesto:
`prompt_tokens / peer_prefill_tps + peer_switch_penalty_s` (3.400 t/s y 15 s por defecto) frente a
la espera local estimada. Verificado con 3 peticiones concurrentes de 18k tokens: las 3 salieron
`spill_routed peer=rig` (coste 19,4 s frente a 120-180 s de espera local).


## Cómo se ve (llama-swap no lo enseña)

La decisión de derivar es del gateway (`:11435`) y una petición derivada **nunca llega** al router,
así que la página de Activity de llama-swap no la puede mostrar: sólo ve sus propios procesos.
Tampoco hay federación en el guard de `:11436`, de modo que quien entra por ahí (Hermes, web UI) no
se deriva nunca.

    llm-server federation              # peers, salud, ctx, modelos, resumen de la ventana
    llm-server federation log --since 6h   # cada derivación con coste vs espera local
    llm-server federation all --since 1d

Salida real:

    Grupo qwen4-tier · slots 1 · prefer: rig
      peer     estado            ctx  modelos
      ada41    responde       376832  Qwen4-35B-A3B-Basalt (fuera de prefer)
      rig      responde       263168  Qwen4-35B-A3B-UD-IQ4_XS

    Ultimas 8h: derivadas 58 · rechazadas 42 · fallidas 3 · evaluaciones 1597
      motivos: no_eligible_peer 573, below_high_water 213, ...
        13 17:03:44  Qwen4-35B-A3B-UD-IQ4_XS -> rig  coste 19.4s vs espera 120s


## Panel web

`http://127.0.0.1:11435/federation` (y también `:11436/federation`, proxado por el guard) muestra:

- contadores de la ventana: derivadas, rechazadas por el peer, fallidas, evaluaciones (con selector 30m/2h/8h/2d);
- peers con salud, **latencia real** (`ttl_s=0`, sin caché), contexto y modelos, marcando cuál está en `prefer`;
- barras con el motivo por el que no se derivó (`no_eligible_peer`, `below_high_water`, ...);
- tabla de actividad: hora, modelo, peer, prompt, coste estimado frente a la espera local y resultado
  (derivada / simulación / rechazada / fallida).

Se refresca cada 3 s contra `/federation/api?since=…` (mismo JSON que consume el panel). El HTML y el
JSON los sirve el **gateway**; el guard de `:11436` sólo los proxya, porque llama-swap no tiene esa ruta.


## La carga que se medía no era la del equipo

`local_inflight` salía de `REPLICA_ROUTER_STATE`: sólo contaba peticiones que habían entrado por
el gateway (`:11435`). El tráfico de Hermes y de la web UI entra por el **router** (`:11436`) y no
pasa por ahí, así que la federación veía carga 0 con los motores saturados y no derivaba nada.

Ahora el guard cuenta las peticiones de generación vivas y las publica en `GET /guard/load`;
el gateway usa `max(su contador, /guard/load)`. Verificado: 3 streams por `:11436` →
`/guard/load {"total": 3}`, y la siguiente petición por `:11435` decidió con `load: 3`.

El panel enseña esa carga viva (con su pico) y el umbral, que es lo que explica por qué una
petición concreta cruzó o no el `high_water`.

## Anti-patrones

- Round-robin entre nodos: rompe la caché y multiplica el prefill.
- Derivar un stream ya iniciado: el cliente no puede reanudar y paga doble.
- Derivar entre motores/cuantizaciones sin declararlo: cambia la respuesta sin avisar.
- Medir la carga por CPU del host en vez de por cola del motor: la primera no predice la segunda.

## Failover por salud (el modelo local no está cargado)

Regla añadida el 2026-12-17: si el modelo local está **frío o cargando** (no aparece como
`status.value == "loaded"` en el `/v1/models` de llama-swap) y existe un peer del grupo de
federación que **ya lo tiene cargado**, la petición se deriva a ese peer en lugar de esperar la
carga local (40-100 s, que rompe el watchdog de 60 s de los clientes) o recibir un 503.

- `federation.probe_peer` guarda ahora `loaded` (ids con `status.value == "loaded"`).
- `federation.failover_decision(cfg, model, payload)` elige el peer caliente (respeta contexto y
  lista de modelos; ignora umbrales de carga y el tope `max_prompt_tokens_to_spill`).
- El gateway, tras la evaluación normal (`evaluate_request`, por carga), comprueba
  `get_loaded_model_ids(host, public_port)`; si el modelo local no está cargado y la evaluación
  normal no derivó, usa `failover_decision` (evento `federation_evaluated` con
  `"failover": true, "reason": "local_not_loaded"`) y reutiliza el mismo camino de spill
  (`spill_routed`).
- Tras derivar, un hilo lanza `warm_route_via_llamaswap(modelo)` para recargar el modelo local en
  segundo plano (evento `federation_failover_warm_started`) mientras el peer atiende.
- No aplica a modelos fuera de los grupos de federación; un peer frío (`unloaded`) nunca se elige.

Probado en vivo (2026-12-17 11:07 UTC): con los contenedores locales parados, una petición a
`Qwen4-35B-A3B-Basalt` por `:11435` salió `local_not_loaded` → `rig` y el hilo de recalentado
levantó el contenedor local en ~40 s. Tests: `tests/test_federation_failover.py`.


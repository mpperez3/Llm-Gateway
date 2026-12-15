# Cross-host spill: claves, portones y receta de verificación

Detalle para cuando haya que configurar o depurar la derivación entre nodos. Las reglas duras
están en el SKILL.md; aquí está la forma exacta de la configuración y cómo se prueba en vivo.

## Claves (bloque `federation` de `conf.json`)

| Clave | Para qué | Notas |
|---|---|---|
| `mode` | `off` / `observe` / `on` | `observe` registra `spill_would_route` con coste y peer elegido y no mueve nada |
| `high_water_requests` / `low_water_requests` | umbral de carga en vuelo por modelo | 2 / 1 en producción; con 1 el equipo deriva casi siempre |
| `max_prompt_tokens_to_spill` | tope de prompt para derivar | **0 = sin tope**; un número rechaza el tráfico real de agentes |
| `peer_prefill_tps` | velocidad de prefill del peer | 3.400 en las Ada; si falta cae a `local_prefill_tps` |
| `peer_switch_penalty_s` | coste fijo de cambiar de nodo | 15 s; representa la carga en frío del peer |
| `avg_service_s` | duración media de una petición | con `slots`, da la espera local estimada |
| `groups[].id` | agrupación por tier de modelo | un grupo por modelo equivalente |
| `groups[].slots` | carriles del motor local | `max_concurrency` real de la ruta |
| `groups[].prefer` | orden y **quién participa** | un peer declarado fuera de `prefer` no se intenta |
| `groups[].peers[].name` / `url` | destino | `url` puede ser un túnel SSH local |
| `groups[].peers[].context_length` | ventana del peer | filtro duro: `prompt + max_tokens <= ctx` |
| `groups[].peers[].models` | modelos que sirve **ese** peer | se compara con el modelo pedido, no con lo que el peer publica |

## Orden de decisión (lo que se evalúa, en orden)

1. `mode` activo y el modelo pertenece a algún grupo.
2. `local_inflight >= high_water_requests` (`max` del contador del gateway y `/guard/load`).
3. Tope de prompt (debe ser 0 o no existir).
4. Por peer: responde (`/v1/models`), cabe la ventana, sirve **el modelo pedido**, está en `prefer`.
5. Coste `prompt/peer_prefill_tps + peer_switch_penalty_s` contra la espera local; se deriva si el
   coste es menor. Sin peer elegible, local.

## Vocabulario de motivos (campo `reason`)

`not_overloaded`, `below_high_water`, `prompt_too_long_to_repfill`, `no_eligible_peer`,
`spill_cost_exceeds_wait`, `would_spill`. Un histograma con todo el peso en `no_eligible_peer`
suele significar que el peer declarado no sirve el modelo pedido; con el peso en
`below_high_water`, que el umbral no se alcanza porque la carga se está midiendo en otro sitio.

## Verificación en vivo (la única que vale)

```bash
# 1. ¿el gateway ve la carga del router?
curl -s http://127.0.0.1:11436/guard/load        # {"total": 3, "peak": 3}

# 2. dispara el camino real: N streams por el puerto que usan los clientes
#    (aquí N = high_water + 1) y una petición de más por el gateway
# 3. lee la decisión, no la configuración
NEW=$(ls -t ~/.local/state/llm-server/api-requests.log* | head -1)
grep -h 'federation_evaluated\|spill_routed\|spill_failed' "$NEW" | tail -5 |
  python3 -c 'import json,sys
for l in sys.stdin:
    d=json.loads(l); print(d.get("kind"), d.get("reason"), "load=", d.get("load"), "peer=", d.get("peer"))'
```

Esperado: `load` igual al número de streams vivos y después `spill_routed` con su peer y sus bytes.
Si `load` sale 0 con los motores ocupados, el contador está mirando el punto de entrada equivocado.

## Prueba de contenido tras cambiar el presupuesto o el nodo

Un spill o un techo nuevo no debe degradar la respuesta: tres preguntas con respuesta única
(porcentaje, media, número de primos) y comparar con el valor exacto. Si fallan, el cambio tocó
calidad, no solo latencia.

## Panel y CLI

```bash
llm-server federation                  # peers, salud, ctx, modelos + resumen de la ventana
llm-server federation log --since 8h   # cada derivación con coste frente a espera local
curl -s 'http://127.0.0.1:11435/federation/api?since=8h' | jq '.counts, .reasons'
```

Los `.partN` rotan cada pocos minutos: para una ventana histórica hay que recorrerlos del más
reciente al más antiguo **cortando por mtime**, nunca cogiendo "los N últimos".

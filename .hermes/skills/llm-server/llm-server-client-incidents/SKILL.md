---
name: llm-server-client-incidents
description: "Client reports outage, cut or loop: rebuild the timeline."
version: 1.0.0
author: Hermes Agent
license: MIT
metadata:
  hermes:
    tags: [llm-server, incident, forensics, gateway, llama-swap]
    related_skills: [llm-server-ops-triage, llm-server-request-forensics, llm-server-perf-bench]
---

# "El servicio no funciona" — forense de incidencias reportadas por clientes

## When to Use

- Un cliente (persona u otro agente) dice que el servicio estaba **unreachable** a una hora
  concreta, que la respuesta se **cortó**, que le salió **"repetition detected"**, o que no ve
  un modelo.
- Sospechas que el fallo no es tuyo y necesitas demostrarlo con datos antes de tocar código.
- Vas a **parchear** el gateway o el guard y quieres comprobar que el cambio es el que corre.

Cuando el aviso llega como síntoma de cliente ("unreachable a las 10:30", "response stopped",
"respuesta truncada", "no ve el modelo") el fallo puede estar en cuatro sitios: el gateway
(`:11435`), el router/guard (`:11436`), el motor, o **el propio cliente**. Este es el orden que
lo separa sin adivinar. Para la tabla síntoma→causa de 502/503/429 y el mapa de logs, la skill
del proyecto `llm-server-ops-triage` manda; aquí está lo que esa no cubre.

## 1. Fijar la hora y el huso antes de mirar nada

Los logs del gateway son **UTC**; el journal y el usuario hablan en **hora local**; un host
remoto puede estar en otra. Convierte la queja una vez y escribe la ventana UTC.

```bash
date -u '+ahora UTC %F %T'; journalctl --user -u llm-server-router --no-pager | tail -1
```

Un desfase de una hora (o de un día) hace que analices el incidente equivocado y llegues a una
conclusión falsa con datos reales.

## 2. ¿Cayeron nuestros procesos?

```bash
systemctl --user show llm-server-manager llm-server-router -p ActiveEnterTimestamp -p NRestarts --value
```

`NRestarts=0` y arranque antiguo ⇒ **nadie se cayó**; el problema es de admisión, de carga o del
cliente. Ahorra media hora de sospechas sobre crashes.

## 3. Fijar el fichero de log activo (no el symlink)

```bash
NEW=$(ls -t ~/.local/state/llm-server/api-requests.log* | head -1); echo "$NEW"
grep -h '"kind": "openai_chat_request"' "$NEW" | tail -3
```

`api-requests.log` es un symlink que tras una rotación sigue apuntando al fichero viejo.
Greppear el nombre a secas devuelve silencio y te hace creer que el gateway no ejecutó nada
mientras el `.partN` nuevo tiene decenas de miles de eventos. **Fija el fichero primero.**

Para una **ventana histórica** ("qué pasó a las 16:00") no vale coger "los N ficheros más
recientes": los `.partN` rotan cada pocos minutos y N=6 puede cubrir sólo los últimos diez. Hay que
recorrer del más reciente al más antiguo **cortando por fecha** de modificación, no por número de
ficheros, o el informe sale sin los eventos que buscabas.

## 4. Volumen por minuto: la forma del hueco

Un hueco de minutos con **cero** eventos en el gateway y en el journal del router significa que
no llegó ninguna petición, ni siquiera rechazada: mira al cliente y a la red. Un hueco con
eventos de error o de carga significa que sí llegaron y se rechazaron: mira motor y placement.

```bash
python3 - <<'PY'
import glob, json, collections
c = collections.Counter()
for f in sorted(glob.glob("api-requests.log.*")):
    for line in open(f, errors="replace"):
        if '"ts"' not in line: continue
        try: d = json.loads(line)
        except Exception: continue
        c[d.get("ts", "")[11:16]] += 1
for m in sorted(c): print(m, c[m])
PY
```

**El censo de cierres no incluye los streams derivados.** Contar `openai_chat_total` con
`finish_reason` vacío puede dar cero y parecer la prueba de que todo cerró bien: los streams que
salieron a un peer **no escriben ese evento** (solo `spill_routed` con sus bytes, o `spill_failed`).
Antes de concluir que el cliente se equivoca, cruza `spill_routed` (`stream: true`) y
`spill_failed` de la ventana. Un peer que muere a mitad deja al cliente con un corte limpio y sin
`finish_reason`, que es justo el síntoma que se está investigando.

## 5. ¿Se paró el motor y recargó en frío?

La causa más frecuente de "unreachable" con el proceso vivo es una **recarga en frío** de
12-15 GiB a ~200 MiB/s: 60-75 s en los que todo lo demás recibe `503 model_loading`.

```bash
journalctl --user -u llm-server-router --since "<inicio>" --until "<fin>" --no-pager \
  | grep -iE '\[server\] (stopped|starting engine)|loading weights|matrix: model'
```

Y comprueba el techo de espera: `LLM_SERVER_LOAD_WAIT_S` debe superar la carga en frío medida
(240 s), no los 60 s por defecto. Si es menor, el cliente recibe 503 justo cuando el modelo
estaba cargando — un fallo de configuración con forma de caída.

**Por qué se paró**: dos modelos de 13-15 GiB no caben en 24 GiB. Si cada modelo tiene rutas
`__gpuN`/`__replica_N` en las dos tarjetas (reparto de réplicas), basta pedir el otro modelo para
expulsar el que estaba sirviendo. Diagnóstico en un comando:

```bash
for m in "Modelo-A:" "Modelo-B:"; do echo "== $m"; grep -A3 "^  $m" config.yaml | grep -oE 'CUDA_VISIBLE_DEVICES=[0-9,]+'; done
```

Un modelo grande por tarjeta, sin variantes cruzadas. Las réplicas globales (`replicas.enabled`)
son las que introducen el cruce.

## 6. ¿Es el presupuesto de pensamiento? (bucles y respuestas cortadas)

Si el cliente ve "repetition detected" o la respuesta se corta sin contenido visible, mira el
presupuesto que el motor está dando al razonamiento:

```bash
journalctl --user -u llm-server-router --since "-2h" --no-pager \
  | grep -oE 'thinking budget [0-9]+ tokens' | sort -n | uniq -c | tail -5
```

Cifras de cientos de miles de tokens significan cuerda libre: el modelo divaga y repite, y solo
lo corta el cliente. Un `thinking_budget_tokens: 0` del cliente significa **sin presupuesto**
para el motor, y con `answer-room auto` sobre una ventana grande eso son ~medio contexto. Se
arregla en el motor (techo explícito en los dos puntos de entrada), no activando el guardián de
repetición del gateway: eso cambia quién corta el turno, no la causa. Semántica completa y
fórmulas de `answer-room`: `references/thinking-budget-semantics.md`.

## 7. Si el cliente tiene log, míralo

El gateway no guarda IP de cliente. Cuando el cliente es un host tuyo (otro Hermes, un agente),
su log cierra el caso y evita especular:

```bash
ssh <host> "grep -E '<fecha> <hora>' ~/.hermes/logs/agent.log ~/.hermes/logs/errors.log | grep -iE 'timeout|refused|fallback|5[0-9][0-9]'"
```

Si ahí no hay nada y en el gateway tampoco, el fallo no fue nuestro: dilo así, sin inventar la
causa. Mejor "no llegó ninguna petición" que una hipótesis sin evidencia.

## 8. Al reparar: comprobar en qué copia del módulo vive el código

El paquete contiene implementaciones **duplicadas** y no hay una regla única de qué copia corre:
depende del símbolo. Parchear la copia equivocada no falla — simplemente no hace nada — y se va la
sesión persiguiendo el fantasma.

- Símbolos que resuelven desde `cli/`: `resolve_request_reasoning_budget`,
  `render_llamaswap_config`, `_server_supports_or_unknown` (`cli/server_commands`).
- Símbolos que resuelven desde `_cli_impl.py`: el **handler HTTP del guard** de `:11436` y el
  **builder de argparse** del CLI. Están copiados en `cli/gateway.py` y `cli/parser.py`, y editar
  esas copias no cambia nada: la ruta sigue devolviendo 404 y el subcomando sigue sin existir.

Verifica por comportamiento, no leyendo el fichero que acabas de editar:

```bash
# función: ¿qué fichero es el que corre?
python - <<'PY'
import inspect, llamacpp_stack._cli_impl as impl
print(inspect.getsource(impl.resolve_request_reasoning_budget).co_filename)
PY
# ruta HTTP y subcomando: se prueban de verdad
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:11436/<ruta-nueva>
llm-server <subcomando> --help >/dev/null && echo 'el subcomando existe'
```

Si la prueba no cambia, aplica el parche en la otra copia y repite. Y recuerda que lo que corre es
la instalación (`~/.local/opt/llm-server/python/llamacpp_stack/`), no el checkout: copia el fichero
y reinicia el unit antes de dar nada por hecho.

Añadir un subcomando nuevo son **tres** ediciones, no una: registrar en `_cli_impl.py` (el que
manda), registrar en `cli/parser.py` (por coherencia y tests) y regenerar el snapshot de ayuda
borrando `tests/__snapshots__/help.txt` y volviendo a correr el test, que lo recrea.

En los tests, parchea el módulo activo (`llamacpp_stack.cli.server_commands`), no `_cli_impl`:
si no, el test pasa en verde sin probar el cambio.

## 9. Salida esperada

Cinco líneas: ventana UTC, si los procesos estaban vivos, qué hizo el motor (parada/recarga),
qué llegó del cliente, y causa + arreglo aplicado con la verificación. Si el dato no existe, se
dice que no existe.

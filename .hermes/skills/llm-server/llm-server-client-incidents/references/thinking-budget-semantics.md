# Presupuesto de pensamiento: semántica y trampas

Notas para cuando un modelo divaga, repite o contesta con `finish_reason=length` sin contenido
visible. Aplican a los motores estilo Basalt/NInfer, que aceptan el presupuesto por petición.

## Quién manda (orden de precedencia)

1. `reasoning_budget_tokens` de la petición.
2. `thinking_budget_tokens` de la petición.
3. `reasoning_budget` / `reasoning-budget-tokens` de la entrada del catálogo.
4. `thinking.budget_tokens` (forma Anthropic).
5. Si no hay nada: `answer-room` decide cuánto se reserva para la respuesta y el resto es cuerda
   de razonamiento.

## `answer-room` (el que regala la cuerda)

- `auto`: reserva `min(max(512, cap//4), cap//2)`. Con un `cap` grande (ventana de 300-400k) eso
  es **medio contexto de razonamiento**: ~150-200k tokens.
- Un número `N`: reserva fija; el razonamiento queda en `cap - N`. Con un `N` mayor o igual que
  el cap, el modelo piensa **1 token** (deja de razonar por completo).
- `0`: no reserva nada → razonamiento máximo posible.

Consecuencia práctica: `auto` no es conservador, es el modo más generoso con el razonamiento.
Si el objetivo es acotar la divagación, **no** se toca `answer-room`; se pone techo explícito.

## La trampa: `0` significa "sin límite"

Muchos clientes mandan `thinking_budget_tokens: 0` queriendo decir "sin restricción mía". El
motor lo interpreta como "sin presupuesto de pensamiento", que es justo lo contrario de lo que
necesita el servidor: cuerda ilimitada. El síntoma aparece lejos, como una respuesta que se cortó
o un "repetition detected" del cliente.

Comprobación, una línea:

```bash
journalctl --user -u llm-server-router --since "-2h" --no-pager \
  | grep -oE 'thinking budget [0-9]+ tokens' | sort -n | uniq -c | tail -5
```

Si la mediana pasa de 100.000 tokens, ese es el problema, no el guardián de repetición.

## Regla del gateway

Un presupuesto `0` o ausente se sustituye por `thinking_budget_max_tokens` (8.192 por defecto) en
**los dos** puntos de entrada: el gateway (`:11435`) y el guard del router (`:11436`), porque hay
clientes que entran por el segundo y no pasan por el primero. Un presupuesto explícito > 0 del
cliente se respeta; `reasoning_budget_tokens` sigue teniendo prioridad.

Verificación de que el cambio llega al motor: el evento `thinking_budget_capped` en el log del
gateway y, sobre todo, que el motor reporte una cifra acotada (`thinking budget 3.072 tokens`) en
lugar de la de `auto`.

## Cuidado con los topes que parecen inocuos

- Un `answer-room` numérico mayor que `max_tokens` deja el razonamiento en 1 token: respuestas
  rápidas y tontas. Si el modelo deja de razonar de golpe, mira ese número antes que el modelo.
- Bajar el presupuesto demasiado degrada tareas de matemáticas y código. Referencia medida: el
  p90 de razonamiento en turnos correctos ronda los 10.000 caracteres (~2.500 tokens), así que
  un techo de 8.192 tokens deja 3× de margen sobre lo normal.
- Un presupuesto no arregla un bucle: solo acorta la cuerda. Si el mismo prompt sigue repitiendo
  con techo, el problema está en lo que se le pide, no en el límite.

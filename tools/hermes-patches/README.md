# Parches locales de Hermes Agent

`hermes update` trae el código de `~/.hermes/hermes-agent` desde upstream y **descarta las
ediciones locales**. Los parches de este directorio se guardan como `git diff` contra el
commit base anotado abajo, y `apply.sh` los reaplica de forma idempotente.

## Después de cada `hermes update`

```bash
./tools/hermes-patches/apply.sh          # aplica lo que falte
./tools/hermes-patches/apply.sh --check  # solo informa (exit 1 si falta alguno)
```

Y reinicia el gateway o la sesión: los módulos se importan una vez por proceso, así que un
parche en `agent/` no surte efecto hasta el siguiente arranque.

Si un parche deja de aplicar limpio (`--3way` falla), es que upstream movió el código:
hay que rehacer el diff a mano y actualizar el fichero `.patch` y su marcador en `apply.sh`.

## create-in-project.patch

**Problema:** `skills.create_in_project: true` existía en `config.yaml` pero **no en el
código** — `grep -rn create_in_project ~/.hermes/hermes-agent` devolvía cero. Las skills se
escribían siempre en `~/.hermes/skills/` (o en `skills.create_dir`), nunca en el repo, y la
clave daba la falsa impresión de lo contrario.

**Parche:** `agent/skill_utils.py::get_skill_create_dir()` resuelve ahora en este orden:

1. `skills.create_dir` (dir compartido explícito; gana sobre todo lo demás)
2. `skills.create_in_project: true` → `<raíz-del-proyecto>/.hermes/skills`
3. `None` → almacén del perfil (`~/.hermes/skills`)

El paso 2 solo se aplica si la raíz está en `skills.trusted_project_dirs`, la misma puerta
que usa el cargador de skills de proyecto: nunca escribe en un checkout no confiado.

**Base:** `2e0157dd930` (2026-12-10). **Verificación:** `tests/tools/test_skill_create_dir.py`
(16 tests) y comprobación manual del destino real de una skill nueva.

**Config que lo acompaña** (no la toca el parche):

```yaml
skills:
  create_in_project: true
  trusted_project_dirs:
    - <ruta absoluta del repo>
```

Con eso, una skill creada trabajando en el repo aparece en `<repo>/.hermes/skills/` y
`hermes skills trust .` la cuenta como de proyecto (precedencia sobre las globales).

## Nota sobre directorios de skills

Hermes escanea `<repo>/.hermes/skills/` y `<repo>/.agents/skills/`. Las skills que viven en
`<repo>/.opencode/skills/` (convención de OpenCode) **no** las ve; en este repo están
enlazadas desde `.agents/skills/` para que ambos agentes las compartan.

#!/usr/bin/env bash
# Instala y arranca las unidades systemd de usuario de LLM Server en sing-gpus-1.
#
# El host no tenía NINGUNA unidad (los servicios se lanzaban a mano con setsid y no
# sobrevivían a un reinicio). Esto genera el par mínimo —manager (:11435) y router (:11436)—
# apuntando a los wrappers que el instalador ya dejó en ~/.local/bin, y los deja habilitados.
#
# Uso: install_rig_units.sh [--dry-run]
set -euo pipefail

DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1

UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"

write_unit() {
  local name="$1" desc="$2" exec="$3"
  local path="$UNIT_DIR/$name"
  echo "--- $path"
  cat >"$path" <<EOF
[Unit]
Description=$desc
After=network-online.target

[Service]
Type=simple
ExecStart=$HOME/.local/bin/$exec
Restart=on-failure
RestartSec=10
# El motor reserva VRAM grande: si el OOM killer entra, que no se lleve el router.
OOMScoreAdjust=-200

[Install]
WantedBy=default.target
EOF
}

write_unit "llm-server-manager.service" "LLM Server manager (gateway :11435)" "llm-server-manager-start"
write_unit "llm-server-router.service" "LLM Server router (llama-swap + guard :11436)" "llm-server-router-start"

if [[ "$DRY" == "1" ]]; then
  echo "dry-run: unidades escritas, sin recargar systemd"
  exit 0
fi

systemctl --user daemon-reload
systemctl --user enable --now llm-server-manager.service llm-server-router.service
sleep 8
for u in llm-server-manager llm-server-router; do
  printf '%s: %s\n' "$u" "$(systemctl --user is-active "$u.service")"
done
curl -s -m 5 -o /dev/null -w "router :11436 -> %{http_code}\n" http://127.0.0.1:11436/v1/models || true

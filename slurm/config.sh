# Sourced by the slurm/ scripts: read settings from config.json (see config.example.json).
# Needs PROJECT_DIR set. CONFIG overrides the file location.
#
#   cfg slurm.account ""          # value of a dotted key, or the default if unset
#   cfg_path hf_home .hf_home     # same, relative paths resolved against PROJECT_DIR

CONFIG="${CONFIG:-$PROJECT_DIR/config.json}"

cfg() {
    python3 - "$CONFIG" "$1" "${2-}" <<'PY'
import json, os, sys
path, key, default = sys.argv[1:4]
value = json.load(open(path)) if os.path.exists(path) else {}
for part in key.split("."):
    value = value.get(part) if isinstance(value, dict) else None
if value is None or value == "":
    value = default
print(value)
PY
}

cfg_path() {
    local value
    value="$(cfg "$1" "${2-}")"
    value="${value/#\~/$HOME}"
    case "$value" in
        ""|/*) echo "$value" ;;
        *) echo "$PROJECT_DIR/$value" ;;
    esac
}

# Source from bash. Prefer a project-specific environment when one exists.
_be2_activate() {
    local root design src venv path
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || return 1
    design="${DESIGN_ROOT:-$(dirname "$root")}"
    src="${BIOEMU2_ROOT:-$design/bioemu2}/src"
    venv="${BE2_VENV:-$root/reproducibility/.venv}"
    if [[ -z ${BE2_VENV:-} && ! -f "$venv/bin/activate" ]]; then
        venv="$design/.venv"
    fi
    if [[ ! -f "$src/bioemu2/__init__.py" || ! -f "$venv/bin/activate" ]]; then
        printf 'Check BIOEMU2_ROOT (%s) and BE2_VENV (%s)\n' "${src%/src}" "$venv" >&2
        return 1
    fi
    source "$venv/bin/activate" || return 1
    for path in "$src" "$root/src"; do
        [[ -d "$path" ]] || continue
        case ":${PYTHONPATH:-}:" in
            *":$path:"*) ;;
            *) export PYTHONPATH="$path${PYTHONPATH:+:$PYTHONPATH}" ;;
        esac
    done

    # Reuse the locked preview offline, keeping config.yaml beside the snapshot link.
    if [[ -z ${BE2_CHECKPOINT+x} ]]; then
        local cache revision preview
        cache="${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}"
        revision="$(awk '$1 == "revision" {print $3; exit}' "$root/reproducibility/UPSTREAM.lock")"
        preview="$cache/models--microsoft--bioemu2/snapshots/$revision/checkpoints/bioemu2-preview"
        if [[ -f "$preview/checkpoint.ckpt" && -f "$preview/config.yaml" ]]; then
            export BE2_CHECKPOINT="$preview/checkpoint.ckpt"
        fi
    fi
}
if ! _be2_activate; then
    unset -f _be2_activate
    return 1
fi
unset -f _be2_activate

#!/usr/bin/env bash
# Atomic Android APK Release Publisher for Tide Town.
# Parses real APK metadata via `aapt2 dump badging`, computes SHA-256 and byte size,
# atomically publishes `<releases-dir>/tide-town-v<versionName>-b<versionCode>.apk`
# and `<releases-dir>/android-latest.json`, prunes older APKs, and prints the JSON summary.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOBILE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
ENV_FILE="${RP_TOWN_ENV_FILE:-/etc/rp-town/rp-town.env}"

read_env_file_key() {
    local env_file="$1"
    local target_key="$2"
    [[ -r "$env_file" ]] || return 1
    local line key val found=0 result=""
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        line="${line#"${line%%[![:space:]]*}"}"
        [[ -z "$line" || "$line" == \#* ]] && continue
        if [[ "$line" == export[[:space:]]* ]]; then
            line="${line#export}"
            line="${line#"${line%%[![:space:]]*}"}"
        fi
        [[ "$line" == *=* ]] || continue
        key="${line%%=*}"
        key="${key%"${key##*[![:space:]]}"}"
        [[ "$key" == "$target_key" ]] || continue
        val="${line#*=}"
        val="${val#"${val%%[![:space:]]*}"}"
        val="${val%"${val##*[![:space:]]}"}"
        if [[ ${#val} -ge 2 ]]; then
            if [[ "$val" == \"*\" ]]; then
                val="${val:1:${#val}-2}"
            elif [[ "$val" == \'*\' ]]; then
                val="${val:1:${#val}-2}"
            fi
        fi
        result="$val"
        found=1
    done < "$env_file"
    if (( found == 1 )) && [[ -n "$result" ]]; then
        printf '%s\n' "$result"
        return 0
    fi
    return 1
}

resolve_default_releases_dir() {
    if [[ -n "${RP_TOWN_RELEASES_DIR:-}" ]]; then
        printf '%s\n' "${RP_TOWN_RELEASES_DIR%/}"
        return 0
    fi
    if [[ -n "${RP_TOWN_DATA_DIR:-}" ]]; then
        printf '%s/releases\n' "${RP_TOWN_DATA_DIR%/}"
        return 0
    fi
    local env_releases_dir env_data_dir
    env_releases_dir="$(read_env_file_key "$ENV_FILE" "RP_TOWN_RELEASES_DIR" || true)"
    if [[ -n "$env_releases_dir" ]]; then
        printf '%s\n' "${env_releases_dir%/}"
        return 0
    fi
    env_data_dir="$(read_env_file_key "$ENV_FILE" "RP_TOWN_DATA_DIR" || true)"
    if [[ -n "$env_data_dir" ]]; then
        printf '%s/releases\n' "${env_data_dir%/}"
        return 0
    fi
    printf '%s/data/releases\n' "$REPO_DIR"
}

DEFAULT_APK="$MOBILE_DIR/android/app/build/outputs/apk/debug/app-debug.apk"
DEFAULT_RELEASES_DIR="$(resolve_default_releases_dir)"
DEFAULT_KEEP="2"

APK_PATH="$DEFAULT_APK"
RELEASES_DIR="$DEFAULT_RELEASES_DIR"
CHANGELOG=""
KEEP="$DEFAULT_KEEP"

usage() {
    cat <<EOF
Usage: $0 [options]

Options:
  --apk <path>            Source APK path (default: $DEFAULT_APK)
  --releases-dir <dir>    Target releases directory (default: $DEFAULT_RELEASES_DIR)
  --changelog <text>      Release changelog text (default: empty)
  --keep <n>              Number of newest .apk files to retain (default: $DEFAULT_KEEP, >= 1)
  -h, --help              Show this help message
EOF
}

require_value() {
    if [[ $# -lt 2 || -z "${2+x}" ]]; then
        echo "[ERROR] Option '$1' requires a value" >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --apk)
            require_value "$@"
            APK_PATH="$2"
            shift 2
            ;;
        --apk=*)
            APK_PATH="${1#*=}"
            shift
            ;;
        --releases-dir)
            require_value "$@"
            RELEASES_DIR="$2"
            shift 2
            ;;
        --releases-dir=*)
            RELEASES_DIR="${1#*=}"
            shift
            ;;
        --changelog)
            require_value "$@"
            CHANGELOG="$2"
            shift 2
            ;;
        --changelog=*)
            CHANGELOG="${1#*=}"
            shift
            ;;
        --keep)
            require_value "$@"
            KEEP="$2"
            shift 2
            ;;
        --keep=*)
            KEEP="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ ! "$KEEP" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] --keep must be a positive integer (>= 1), got: $KEEP" >&2
    exit 1
fi

if [[ -z "$RELEASES_DIR" ]]; then
    echo "[ERROR] --releases-dir must not be empty" >&2
    exit 1
fi

if [[ ! -f "$APK_PATH" || ! -s "$APK_PATH" ]]; then
    echo "[ERROR] APK file not found or empty: $APK_PATH" >&2
    exit 1
fi

for cmd in python3 sha256sum stat; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "[ERROR] Required tool not found in PATH: $cmd" >&2
        exit 1
    fi
done

resolve_android_home() {
    if [[ -n "${ANDROID_HOME:-}" ]]; then
        printf '%s\n' "$ANDROID_HOME"
        return 0
    fi
    if [[ -n "${ANDROID_SDK_ROOT:-}" ]]; then
        printf '%s\n' "$ANDROID_SDK_ROOT"
        return 0
    fi
    local local_props="$MOBILE_DIR/android/local.properties"
    if [[ -r "$local_props" ]]; then
        local sdk_dir
        sdk_dir="$(read_env_file_key "$local_props" "sdk.dir" || true)"
        if [[ -n "$sdk_dir" && -d "$sdk_dir" ]]; then
            printf '%s\n' "$sdk_dir"
            return 0
        fi
    fi
    if [[ -d "${HOME:-}/Android/Sdk" ]]; then
        printf '%s/Android/Sdk\n' "$HOME"
        return 0
    fi
    if [[ -d "/opt/android-sdk" ]]; then
        printf '/opt/android-sdk\n'
        return 0
    fi
    printf '\n'
}

ANDROID_HOME="$(resolve_android_home)"

find_aapt2() {
    if [[ -n "$ANDROID_HOME" ]]; then
        if [[ -x "$ANDROID_HOME/build-tools/36.0.0/aapt2" ]]; then
            echo "$ANDROID_HOME/build-tools/36.0.0/aapt2"
            return 0
        fi
        local candidate
        candidate="$(ls -1 "$ANDROID_HOME"/build-tools/*/aapt2 2>/dev/null | sort -V | tail -n 1 || true)"
        if [[ -n "$candidate" && -x "$candidate" ]]; then
            echo "$candidate"
            return 0
        fi
    fi
    if command -v aapt2 >/dev/null 2>&1; then
        command -v aapt2
        return 0
    fi
    return 1
}

AAPT2_BIN="$(find_aapt2)" || {
    echo "[ERROR] aapt2 binary not found (checked \$ANDROID_HOME/build-tools and PATH)" >&2
    exit 1
}

BADGING_OUT="$("$AAPT2_BIN" dump badging "$APK_PATH")"

PARSED_META="$(python3 - "$BADGING_OUT" <<'PYEOF'
import re
import sys

badging = sys.argv[1]
pkg_line = None
for line in badging.splitlines():
    if line.startswith("package:"):
        pkg_line = line
        break

if not pkg_line:
    print("[ERROR] Failed to locate 'package:' line in aapt2 dump badging output", file=sys.stderr)
    sys.exit(1)

name_m = re.search(r"name='([^']+)'", pkg_line)
code_m = re.search(r"versionCode='(\d+)'", pkg_line)
ver_m = re.search(r"versionName='([^']+)'", pkg_line)

if not name_m or not code_m or not ver_m:
    print(f"[ERROR] Incomplete package metadata in aapt2 output: {pkg_line}", file=sys.stderr)
    sys.exit(1)

app_id = name_m.group(1).strip()
version_code = int(code_m.group(1))
version_name = ver_m.group(1).strip()

if not app_id or version_code <= 0 or not version_name:
    print(
        f"[ERROR] Invalid parsed APK metadata: app_id={app_id!r}, version_code={version_code}, version_name={version_name!r}",
        file=sys.stderr,
    )
    sys.exit(1)

file_name = f"tide-town-v{version_name}-b{version_code}.apk"
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.apk", file_name):
    print(
        f"[ERROR] Derived APK file_name violates safe release naming policy: {file_name!r}",
        file=sys.stderr,
    )
    sys.exit(1)

print(app_id)
print(version_code)
print(version_name)
print(file_name)
PYEOF
)"

mapfile -t META_LINES <<< "$PARSED_META"
if [[ "${#META_LINES[@]}" -ne 4 ]]; then
    echo "[ERROR] Unexpected parsed metadata line count (${#META_LINES[@]})" >&2
    exit 1
fi

APPLICATION_ID="${META_LINES[0]}"
VERSION_CODE="${META_LINES[1]}"
VERSION_NAME="${META_LINES[2]}"
FILE_NAME="${META_LINES[3]}"

SHA256="$(sha256sum "$APK_PATH" | awk '{print tolower($1)}')"
if [[ ! "$SHA256" =~ ^[0-9a-f]{64}$ ]]; then
    echo "[ERROR] Computed invalid SHA-256 digest: $SHA256" >&2
    exit 1
fi

SIZE_BYTES="$(stat -c%s "$APK_PATH")"
if [[ ! "$SIZE_BYTES" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] Invalid APK byte size: $SIZE_BYTES" >&2
    exit 1
fi

BUILT_AT="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

umask 077
mkdir -p "$RELEASES_DIR"
chmod 700 "$RELEASES_DIR"

TARGET_APK="$RELEASES_DIR/$FILE_NAME"
LATEST_JSON="$RELEASES_DIR/android-latest.json"
TMP_APK="$RELEASES_DIR/.${FILE_NAME}.tmp.$$"
TMP_JSON="$RELEASES_DIR/.android-latest.json.tmp.$$"

cleanup() {
    rm -f -- "$TMP_APK" "$TMP_JSON"
}
trap cleanup EXIT

cp -- "$APK_PATH" "$TMP_APK"
chmod 600 "$TMP_APK"

COPIED_SIZE="$(stat -c%s "$TMP_APK")"
if [[ "$COPIED_SIZE" != "$SIZE_BYTES" ]]; then
    echo "[ERROR] Staged APK size mismatch ($COPIED_SIZE != $SIZE_BYTES)" >&2
    exit 1
fi

# Atomic publish order: stage APK into place BEFORE updating android-latest.json.
mv -f -- "$TMP_APK" "$TARGET_APK"
chmod 600 "$TARGET_APK"

python3 - \
    "$TMP_JSON" \
    "$APPLICATION_ID" \
    "$VERSION_CODE" \
    "$VERSION_NAME" \
    "$FILE_NAME" \
    "$SIZE_BYTES" \
    "$SHA256" \
    "$BUILT_AT" \
    "$CHANGELOG" <<'PYEOF'
import json
import sys

out_path = sys.argv[1]
payload = {
    "platform": "android",
    "application_id": sys.argv[2],
    "version_code": int(sys.argv[3]),
    "version_name": sys.argv[4],
    "file_name": sys.argv[5],
    "size_bytes": int(sys.argv[6]),
    "sha256": sys.argv[7],
    "built_at": sys.argv[8],
    "changelog": sys.argv[9],
}

with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(payload, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
PYEOF

chmod 600 "$TMP_JSON"
mv -f -- "$TMP_JSON" "$LATEST_JSON"
chmod 600 "$LATEST_JSON"

python3 - "$RELEASES_DIR" "$FILE_NAME" "$KEEP" <<'PYEOF'
import os
import sys

releases_dir = sys.argv[1]
current_file = sys.argv[2]
keep = int(sys.argv[3])

candidates = []
for entry in os.scandir(releases_dir):
    if not entry.is_file(follow_symlinks=False):
        continue
    if entry.name.startswith(".") or not entry.name.endswith(".apk"):
        continue
    if entry.name == current_file:
        continue
    st = entry.stat(follow_symlinks=False)
    candidates.append((st.st_mtime_ns, entry.name, entry.path))

candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
to_prune = candidates[max(0, keep - 1):]
for _, name, path in to_prune:
    try:
        os.unlink(path)
        print(f"[INFO] Pruned old release APK: {name}", file=sys.stderr)
    except OSError as exc:
        print(f"[WARN] Failed to prune old APK {name}: {exc}", file=sys.stderr)
PYEOF

echo "[OK] Published $TARGET_APK ($SIZE_BYTES bytes) -> $LATEST_JSON" >&2
cat "$LATEST_JSON"

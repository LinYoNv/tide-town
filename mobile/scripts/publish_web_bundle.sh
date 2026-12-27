#!/usr/bin/env bash
# Atomic Web Bundle OTA Publisher for Tide Town.
# Parses the Vite main entry script (`index-*.js`) from `<dist>/index.html`,
# deterministically archives `<dist>` using Python stdlib `zipfile` (zero external `zip` binary),
# computes SHA-256 and byte size, atomically publishes `<releases-dir>/tide-town-<bundle_id>.zip`
# and `<releases-dir>/web-latest.json`, prunes older web bundle zips, and prints the JSON summary.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOBILE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
VERSION_PROPS="$MOBILE_DIR/android/version.properties"
CONFIG_PY="$REPO_DIR/backend/app/config.py"
CHANGELOG_MD="$REPO_DIR/CHANGELOG.md"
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

DEFAULT_DIST="$REPO_DIR/frontend/dist"
DEFAULT_RELEASES_DIR="$(resolve_default_releases_dir)"
DEFAULT_KEEP="2"

DIST_DIR="$DEFAULT_DIST"
RELEASES_DIR="$DEFAULT_RELEASES_DIR"
MIN_NATIVE_CODE=""
APP_VERSION=""
CHANGELOG=""
CHANGELOG_EXPLICIT=0
KEEP="$DEFAULT_KEEP"

usage() {
    cat <<EOF
Usage: $0 [options]

Options:
  --dist <dir>               Built frontend dist directory (default: $DEFAULT_DIST)
  --releases-dir <dir>       Target releases directory (default: $DEFAULT_RELEASES_DIR)
  --app-version <ver>        App semantic version written to web-latest.json (default: APP_VERSION from backend/app/config.py)
  --min-native-code <n>      Minimum Android native versionCode (default: VERSION_CODE from mobile/android/version.properties)
  --changelog <text>         Release changelog text (default: auto-extracted summary from CHANGELOG.md)
  --keep <n>                 Number of newest web bundle .zip files to retain (default: $DEFAULT_KEEP, >= 1)
  -h, --help                 Show this help message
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
        --dist)
            require_value "$@"
            DIST_DIR="$2"
            shift 2
            ;;
        --dist=*)
            DIST_DIR="${1#*=}"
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
        --min-native-code)
            require_value "$@"
            MIN_NATIVE_CODE="$2"
            shift 2
            ;;
        --min-native-code=*)
            MIN_NATIVE_CODE="${1#*=}"
            shift
            ;;
        --app-version)
            require_value "$@"
            APP_VERSION="$2"
            shift 2
            ;;
        --app-version=*)
            APP_VERSION="${1#*=}"
            shift
            ;;
        --changelog)
            require_value "$@"
            CHANGELOG="$2"
            CHANGELOG_EXPLICIT=1
            shift 2
            ;;
        --changelog=*)
            CHANGELOG="${1#*=}"
            CHANGELOG_EXPLICIT=1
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

if [[ ! -d "$DIST_DIR" ]]; then
    echo "[ERROR] Frontend dist directory not found: $DIST_DIR" >&2
    exit 1
fi

if [[ ! -f "$DIST_DIR/index.html" || ! -s "$DIST_DIR/index.html" ]]; then
    echo "[ERROR] Missing or empty index.html in dist directory: $DIST_DIR/index.html" >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] Required tool not found in PATH: python3" >&2
    exit 1
fi

if [[ -z "$MIN_NATIVE_CODE" ]]; then
    if [[ ! -f "$VERSION_PROPS" ]]; then
        echo "[ERROR] --min-native-code omitted and version.properties not found: $VERSION_PROPS" >&2
        exit 1
    fi
    MIN_NATIVE_CODE="$(python3 - "$VERSION_PROPS" <<'PYEOF'
import re
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    for line in fh:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = re.fullmatch(r"VERSION_CODE\s*=\s*([1-9][0-9]*)", stripped)
        if m:
            print(m.group(1))
            sys.exit(0)

print("[ERROR] Failed to parse positive VERSION_CODE from version.properties", file=sys.stderr)
sys.exit(1)
PYEOF
)"
fi

MIN_NATIVE_CODE="${MIN_NATIVE_CODE%$'\r'}"
if [[ ! "$MIN_NATIVE_CODE" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] --min-native-code must be a positive integer (>= 1), got: $MIN_NATIVE_CODE" >&2
    exit 1
fi

if [[ -z "$APP_VERSION" ]]; then
    if [[ ! -f "$CONFIG_PY" ]]; then
        echo "[ERROR] --app-version omitted and config.py not found: $CONFIG_PY" >&2
        exit 1
    fi
    APP_VERSION="$(python3 - "$CONFIG_PY" <<'PYEOF'
import re
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    for line in fh:
        m = re.match(r"""^\s*APP_VERSION\s*(?::\s*str\s*)?=\s*["']([^"'\r\n]+)["']""", line)
        if m:
            ver = m.group(1).strip()
            if ver:
                print(ver)
                sys.exit(0)

print("[ERROR] Failed to parse APP_VERSION from backend/app/config.py", file=sys.stderr)
sys.exit(1)
PYEOF
)"
fi

APP_VERSION="${APP_VERSION%$'\r'}"
APP_VERSION="$(python3 - "$APP_VERSION" <<'PYEOF'
import re
import sys

raw = sys.argv[1]
ver = raw.strip().lstrip("vV").strip()
if not ver or not re.fullmatch(r"[\x20-\x7e]{1,64}", ver):
    print(f"[ERROR] Invalid --app-version (must be 1..64 printable ASCII chars): {raw!r}", file=sys.stderr)
    sys.exit(1)
print(ver)
PYEOF
)"

if (( CHANGELOG_EXPLICIT == 0 )) || [[ -z "${CHANGELOG//[[:space:]]/}" ]]; then
    CHANGELOG="$(python3 - "$CHANGELOG_MD" "$APP_VERSION" <<'PYEOF'
import re
import sys

changelog_path = sys.argv[1]
target_version = sys.argv[2].strip().lstrip("vV")
MAX_CHARS = 580


def fallback() -> str:
    return f"v{target_version} 界面热更新"


try:
    with open(changelog_path, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
except OSError as exc:
    print(
        f"[WARN] Could not read {changelog_path} ({exc}); using fallback changelog summary",
        file=sys.stderr,
    )
    print(fallback())
    sys.exit(0)

section_re = re.compile(r"^##\s+\[([^\]]+)\](?:\s*-\s*(\d{4}-\d{2}-\d{2}))?")
sections: list[tuple[str, str, list[str]]] = []
cur_ver = ""
cur_date = ""
cur_lines: list[str] | None = None

for line in lines:
    m = section_re.match(line.strip())
    if m:
        if cur_lines is not None:
            sections.append((cur_ver, cur_date, cur_lines))
        ver_label = m.group(1).strip()
        if ver_label.lower() == "unreleased":
            cur_lines = None
            cur_ver = ""
            cur_date = ""
        else:
            cur_ver = ver_label.lstrip("vV")
            cur_date = (m.group(2) or "").strip()
            cur_lines = []
    elif cur_lines is not None:
        if line.strip() == "---":
            sections.append((cur_ver, cur_date, cur_lines))
            cur_lines = None
            cur_ver = ""
            cur_date = ""
        else:
            cur_lines.append(line)

if cur_lines is not None:
    sections.append((cur_ver, cur_date, cur_lines))

chosen = next((sec for sec in sections if sec[0] == target_version), None)
if chosen is None:
    print(
        f"[WARN] Release section [{target_version}] not found in {changelog_path}; using fallback changelog summary",
        file=sys.stderr,
    )
    print(fallback())
    sys.exit(0)

sec_ver, sec_date, sec_lines = chosen
header = f"v{sec_ver}（{sec_date}）" if sec_date else f"v{sec_ver}"


def simplify_group(raw_title: str) -> str:
    t = raw_title.strip()
    low = t.lower()
    if low.startswith("added") or "新增" in t:
        return "新增"
    if low.startswith("changed") or "演进" in t or "优化" in t:
        return "优化"
    if low.startswith("fixed") or "修复" in t:
        return "修复"
    return re.sub(r"[`*]", "", t).strip() or "更新"


def clean_text(text: str) -> str:
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.rstrip("：:；;。.")


groups: list[tuple[str, list[str]]] = []
current_items: list[str] | None = None

for line in sec_lines:
    if line.startswith("### "):
        current_items = []
        groups.append((simplify_group(line[4:]), current_items))
        continue
    m_bullet = re.match(r"^[-*]\s+(.+)$", line)
    if m_bullet:
        body = m_bullet.group(1).strip()
        m_bold = re.match(r"^\*\*(.+?)\*\*", body)
        if m_bold:
            title = clean_text(m_bold.group(1))
        else:
            clause = re.split(r"[：:。]", body, maxsplit=1)[0]
            title = clean_text(clause)[:48]
        if title:
            if current_items is None:
                current_items = []
                groups.append(("更新", current_items))
            current_items.append(title)

full_lines: list[str] = [header]
for label, items in groups:
    if not items:
        continue
    full_lines.append(f"【{label}】")
    for item in items:
        full_lines.append(f"· {item}")

if len(full_lines) == 1:
    print(fallback())
    sys.exit(0)

full_text = "\n".join(full_lines)
if len(full_text) <= MAX_CHARS:
    print(full_text)
    sys.exit(0)

footer = "· 更多细节见完整 CHANGELOG.md"
budget = MAX_CHARS - len(footer) - 1
packed: list[str] = [header]
truncated = False

for label, items in groups:
    if not items:
        continue
    group_hdr = f"【{label}】"
    first_bullet = f"· {items[0]}"
    if len("\n".join(packed + [group_hdr, first_bullet])) > budget:
        truncated = True
        break
    packed.append(group_hdr)
    for item in items:
        bullet = f"· {item}"
        if len("\n".join(packed + [bullet])) > budget:
            truncated = True
            break
        packed.append(bullet)
    if truncated:
        break

if truncated:
    packed.append(footer)

print("\n".join(packed) if len(packed) > 1 else fallback())
PYEOF
)"
fi

UTC_DATE="$(date -u +"%Y%m%d")"
BUILT_AT="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

umask 077
mkdir -p "$RELEASES_DIR"
chmod 700 "$RELEASES_DIR"

TMP_ZIP="$RELEASES_DIR/.web-bundle.tmp.$$.zip"
TMP_JSON="$RELEASES_DIR/.web-latest.json.tmp.$$"
LATEST_JSON="$RELEASES_DIR/web-latest.json"

cleanup() {
    rm -f -- "$TMP_ZIP" "$TMP_JSON"
}
trap cleanup EXIT

BUNDLE_META="$(python3 - "$DIST_DIR" "$TMP_ZIP" "$UTC_DATE" <<'PYEOF'
import hashlib
import os
import re
import sys
import zipfile

dist_dir = os.path.realpath(sys.argv[1])
tmp_zip = sys.argv[2]
utc_date = sys.argv[3]

index_path = os.path.join(dist_dir, "index.html")
with open(index_path, "r", encoding="utf-8") as fh:
    index_html = fh.read()

entry_script = None
script_tags = re.findall(r"<script\b[^>]*>", index_html, flags=re.IGNORECASE)
for prefer_module in (True, False):
    for tag in script_tags:
        is_module = bool(re.search(r"""\btype\s*=\s*["']module["']""", tag, flags=re.IGNORECASE))
        if prefer_module and not is_module:
            continue
        m = re.search(r"""\bsrc\s*=\s*["'](?:\.?/)?assets/(index-[A-Za-z0-9_-]{1,64}\.js)["']""", tag)
        if m:
            entry_script = m.group(1)
            break
    if entry_script:
        break

if not entry_script or not re.fullmatch(r"index-[A-Za-z0-9_-]{1,64}\.js", entry_script):
    print(f"[ERROR] Failed to locate main Vite entry script (index-*.js) in {index_path}", file=sys.stderr)
    sys.exit(1)

entry_file = os.path.join(dist_dir, "assets", entry_script)
if not os.path.isfile(entry_file) or os.path.getsize(entry_file) <= 0:
    print(f"[ERROR] Entry script referenced in index.html is missing or empty: {entry_file}", file=sys.stderr)
    sys.exit(1)

MAX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
MAX_ENTRIES = 2048

rel_files: list[tuple[str, str]] = []
for root, dirs, files in os.walk(dist_dir, followlinks=False):
    dirs.sort()
    files.sort()
    for d in list(dirs):
        full_d = os.path.join(root, d)
        if os.path.islink(full_d):
            print(f"[ERROR] Refusing symlink directory in dist: {full_d}", file=sys.stderr)
            sys.exit(1)
    for fname in files:
        full_f = os.path.join(root, fname)
        if os.path.islink(full_f):
            print(f"[ERROR] Refusing symlink file in dist: {full_f}", file=sys.stderr)
            sys.exit(1)
        real_f = os.path.realpath(full_f)
        if not (real_f == dist_dir or real_f.startswith(dist_dir + os.sep)):
            print(f"[ERROR] File escapes dist root: {full_f}", file=sys.stderr)
            sys.exit(1)
        rel = os.path.relpath(full_f, dist_dir).replace(os.sep, "/")
        if (
            not rel
            or rel.startswith("/")
            or "\\" in rel
            or ":" in rel
            or any(seg in ("", ".", "..") for seg in rel.split("/"))
            or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in rel)
        ):
            print(f"[ERROR] Unsafe archive relative path in dist: {rel!r}", file=sys.stderr)
            sys.exit(1)
        rel_files.append((rel, full_f))

rel_files.sort(key=lambda item: item[0])
if not rel_files:
    print(f"[ERROR] No files found under dist directory: {dist_dir}", file=sys.stderr)
    sys.exit(1)
if len(rel_files) > MAX_ENTRIES:
    print(f"[ERROR] Dist file count ({len(rel_files)}) exceeds limit ({MAX_ENTRIES})", file=sys.stderr)
    sys.exit(1)

total_uncompressed = 0
with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
    for rel, full_f in rel_files:
        with open(full_f, "rb") as fh:
            data = fh.read()
        total_uncompressed += len(data)
        if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
            print(
                f"[ERROR] Total uncompressed dist size exceeds {MAX_UNCOMPRESSED_BYTES} bytes",
                file=sys.stderr,
            )
            sys.exit(1)
        zi = zipfile.ZipInfo(filename=rel, date_time=(2024, 1, 1, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.create_system = 3
        zi.external_attr = 0o644 << 16
        zf.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

digest = hashlib.sha256()
size_bytes = 0
with open(tmp_zip, "rb") as fh:
    while True:
        chunk = fh.read(65536)
        if not chunk:
            break
        digest.update(chunk)
        size_bytes += len(chunk)

sha256_hex = digest.hexdigest().lower()
if not re.fullmatch(r"[0-9a-f]{64}", sha256_hex) or size_bytes <= 0:
    print(f"[ERROR] Invalid archive digest or size: sha256={sha256_hex}, size={size_bytes}", file=sys.stderr)
    sys.exit(1)

bundle_id = f"web-{utc_date}-{sha256_hex[:12]}"
file_name = f"tide-town-{bundle_id}.zip"

if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{2,64}", bundle_id):
    print(f"[ERROR] Derived bundle_id violates safe contract: {bundle_id!r}", file=sys.stderr)
    sys.exit(1)
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.zip", file_name):
    print(f"[ERROR] Derived file_name violates safe contract: {file_name!r}", file=sys.stderr)
    sys.exit(1)

print(bundle_id)
print(entry_script)
print(file_name)
print(size_bytes)
print(sha256_hex)
PYEOF
)"

mapfile -t META_LINES <<< "$BUNDLE_META"
if [[ "${#META_LINES[@]}" -ne 5 ]]; then
    echo "[ERROR] Unexpected bundle metadata line count (${#META_LINES[@]})" >&2
    exit 1
fi

BUNDLE_ID="${META_LINES[0]%$'\r'}"
ENTRY_SCRIPT="${META_LINES[1]%$'\r'}"
FILE_NAME="${META_LINES[2]%$'\r'}"
SIZE_BYTES="${META_LINES[3]%$'\r'}"
SHA256="${META_LINES[4]%$'\r'}"

TARGET_ZIP="$RELEASES_DIR/$FILE_NAME"

# Atomic publish order: move zip archive into place BEFORE updating web-latest.json.
chmod 600 "$TMP_ZIP"
mv -f -- "$TMP_ZIP" "$TARGET_ZIP"
chmod 600 "$TARGET_ZIP"

python3 - \
    "$TMP_JSON" \
    "$APP_VERSION" \
    "$BUNDLE_ID" \
    "$ENTRY_SCRIPT" \
    "$FILE_NAME" \
    "$SIZE_BYTES" \
    "$SHA256" \
    "$MIN_NATIVE_CODE" \
    "$BUILT_AT" \
    "$CHANGELOG" <<'PYEOF'
import json
import sys

out_path = sys.argv[1]
payload = {
    "platform": "web",
    "app_version": sys.argv[2],
    "bundle_id": sys.argv[3],
    "entry_script": sys.argv[4],
    "file_name": sys.argv[5],
    "size_bytes": int(sys.argv[6]),
    "sha256": sys.argv[7],
    "min_native_version_code": int(sys.argv[8]),
    "built_at": sys.argv[9],
    "changelog": sys.argv[10],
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
    if entry.name.startswith("."):
        continue
    if not (entry.name.startswith("tide-town-web-") and entry.name.endswith(".zip")):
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
        print(f"[INFO] Pruned old web bundle: {name}", file=sys.stderr)
    except OSError as exc:
        print(f"[WARN] Failed to prune old web bundle {name}: {exc}", file=sys.stderr)
PYEOF

echo "[OK] Published $TARGET_ZIP (v$APP_VERSION, $SIZE_BYTES bytes, entry=$ENTRY_SCRIPT) -> $LATEST_JSON" >&2
cat "$LATEST_JSON"

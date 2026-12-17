#!/usr/bin/env bash
# =============================================================================
# Tide Town (潮汐小镇) — Online Consistent SQLite + Master Secret + Media Backup
# =============================================================================
# Uses Python's sqlite3.Connection.backup() API (safe while WAL server is live)
# to snapshot rp_town.db, verifies PRAGMA integrity_check, bundles app.secret
# (chmod 600) + SHA-256 manifest into an atomic rp-town-backup-<TS>.tar.gz,
# packages persistent media asset directories (map-assets, wardrobe-assets,
# generated-images, uploads, character-assets, user-assets; excludes rebuildable audio/
# cache) into a matching-timestamp media-<TS>.tar.gz + .sha256 sidecar, and
# prunes old archives to strictly retain only the latest N backups (default: 5).
#
# Usage:
#   backup.sh [--data-dir DIR] [--backup-dir DIR] [--keep N] [--python BIN]
#
# Environment overrides (precedence: CLI > process env > $RP_TOWN_ENV_FILE > repo default):
#   RP_TOWN_ENV_FILE    (default: /etc/rp-town/rp-town.env; non-secret path keys only)
#   RP_TOWN_DATA_DIR    (default: $RP_TOWN_ENV_FILE or <repo>/data)
#   RP_TOWN_BACKUP_DIR  (default: $RP_TOWN_ENV_FILE or <repo>/backups)
#   RP_TOWN_BACKUP_KEEP (default: 5)
#   RP_TOWN_PYTHON      (default: auto-detected .venv/bin/python or python3)
# =============================================================================

set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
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

# Safely extract ONLY non-secret path overrides from $ENV_FILE
# (never source the file or inspect/print any secrets).
# Precedence: CLI flags > process environment > $ENV_FILE > repo defaults.
ENV_DATA_DIR="$(read_env_file_key "$ENV_FILE" "RP_TOWN_DATA_DIR" || true)"
ENV_BACKUP_DIR="$(read_env_file_key "$ENV_FILE" "RP_TOWN_BACKUP_DIR" || true)"

DATA_DIR="${RP_TOWN_DATA_DIR:-${ENV_DATA_DIR:-${REPO_DIR}/data}}"
BACKUP_DIR="${RP_TOWN_BACKUP_DIR:-${ENV_BACKUP_DIR:-${REPO_DIR}/backups}}"
KEEP_COUNT="${RP_TOWN_BACKUP_KEEP:-5}"
PYTHON_BIN="${RP_TOWN_PYTHON:-}"

usage() {
  cat <<'EOF'
Usage: backup.sh [options]

Options:
  --data-dir DIR     Source data directory containing rp_town.db & app.secret
                     (default: $RP_TOWN_DATA_DIR, /etc/rp-town/rp-town.env, or <repo>/data)
  --backup-dir DIR   Destination directory for .tar.gz archives
                     (default: $RP_TOWN_BACKUP_DIR, /etc/rp-town/rp-town.env, or <repo>/backups)
  --keep N           Number of most recent backups to retain (default: 5)
  --python BIN       Python interpreter to use for sqlite3 online backup
  -h, --help         Show this help message
EOF
}

log() {
  printf '[backup %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

die() {
  printf '[backup ERROR] %s\n' "$*" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir)
      [[ $# -ge 2 ]] || die "--data-dir requires a value"
      DATA_DIR="$2"
      shift 2
      ;;
    --backup-dir)
      [[ $# -ge 2 ]] || die "--backup-dir requires a value"
      BACKUP_DIR="$2"
      shift 2
      ;;
    --keep)
      [[ $# -ge 2 ]] || die "--keep requires a value"
      KEEP_COUNT="$2"
      shift 2
      ;;
    --python)
      [[ $# -ge 2 ]] || die "--python requires a value"
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown argument: $1 (use --help)"
      ;;
  esac
done

[[ -n "$DATA_DIR" ]] || die "Data directory path must not be empty"
[[ -n "$BACKUP_DIR" ]] || die "Backup directory path must not be empty"
[[ "$DATA_DIR" != "/" ]] && DATA_DIR="${DATA_DIR%/}"
[[ "$BACKUP_DIR" != "/" ]] && BACKUP_DIR="${BACKUP_DIR%/}"

if [[ ! "$KEEP_COUNT" =~ ^[1-9][0-9]*$ ]]; then
  die "--keep must be a positive integer, got: ${KEEP_COUNT}"
fi

if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "${REPO_DIR}/backend/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_DIR}/backend/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    die "No usable Python interpreter found"
  fi
fi
[[ -x "$PYTHON_BIN" ]] || die "Python binary is not executable: ${PYTHON_BIN}"

SRC_DB="${DATA_DIR}/rp_town.db"
SRC_SECRET="${DATA_DIR}/app.secret"

[[ -f "$SRC_DB" ]] || die "Source SQLite database not found: ${SRC_DB}"
[[ -r "$SRC_DB" ]] || die "Source SQLite database is not readable: ${SRC_DB}"
[[ -f "$SRC_SECRET" ]] || die "Master secret file not found (refusing incomplete backup): ${SRC_SECRET}"
[[ -s "$SRC_SECRET" ]] || die "Master secret file is empty: ${SRC_SECRET}"

mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"

STAGING_DIR="$(mktemp -d "${TMPDIR:-/tmp}/rp-town-backup-stage.XXXXXX")"
chmod 700 "$STAGING_DIR"
TMP_ARCHIVE=""
TMP_MEDIA_ARCHIVE=""
TMP_MEDIA_SHA=""

cleanup() {
  rm -rf "$STAGING_DIR"
  if [[ -n "$TMP_ARCHIVE" && -f "$TMP_ARCHIVE" ]]; then
    rm -f "$TMP_ARCHIVE"
  fi
  if [[ -n "$TMP_MEDIA_ARCHIVE" && -f "$TMP_MEDIA_ARCHIVE" ]]; then
    rm -f "$TMP_MEDIA_ARCHIVE"
  fi
  if [[ -n "$TMP_MEDIA_SHA" && -f "$TMP_MEDIA_SHA" ]]; then
    rm -f "$TMP_MEDIA_SHA"
  fi
}
trap cleanup EXIT

log "Starting online SQLite + media backup from ${DATA_DIR} -> ${BACKUP_DIR} (keep=${KEEP_COUNT})"

# Monotonic nanosecond UTC timestamp shared by DB archive and media archive
TS="$(date -u +%Y%m%dT%H%M%S_%NZ)"
STAMP="${TS}"
SEQ=0
while [[ -e "${BACKUP_DIR}/rp-town-backup-${STAMP}.tar.gz" || -e "${BACKUP_DIR}/media-${STAMP}.tar.gz" ]]; do
  SEQ=$((SEQ + 1))
  STAMP="${TS}_${SEQ}"
done

FINAL_ARCHIVE="${BACKUP_DIR}/rp-town-backup-${STAMP}.tar.gz"
FINAL_MEDIA_ARCHIVE="${BACKUP_DIR}/media-${STAMP}.tar.gz"
FINAL_MEDIA_SHA="${FINAL_MEDIA_ARCHIVE}.sha256"
MEDIA_ARCHIVE_BASENAME="media-${STAMP}.tar.gz"

# Step 1: Online consistent SQLite snapshot + integrity_check + master secret FIRST.
# Taking the SQLite snapshot BEFORE archiving media guarantees that any media file
# referenced by the snapshotted DB was already written on disk and will be captured
# in the subsequent media tar (preventing dangling DB references from mid-backup uploads).
"$PYTHON_BIN" - "$SRC_DB" "$SRC_SECRET" "$STAGING_DIR" <<'PYEOF'
import base64
import os
import sqlite3
import sys
from pathlib import Path

src_db = Path(sys.argv[1])
src_secret = Path(sys.argv[2])
staging_dir = Path(sys.argv[3])

dst_db = staging_dir / "rp_town.db"
dst_secret = staging_dir / "app.secret"


def write_bytes_strict(path: Path, data: bytes, mode: int = 0o600) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    fd = os.open(str(path), flags, mode)
    try:
        view = memoryview(data)
        written = 0
        total = len(view)
        while written < total:
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(f"Short write to {path}: {written}/{total}")
            written += n
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(path, mode)


# 1. Online consistent SQLite backup (safe in WAL mode while server is active)
src_conn = sqlite3.connect(str(src_db), timeout=30.0)
dst_conn = sqlite3.connect(str(dst_db))
try:
    src_conn.backup(dst_conn)
    dst_conn.commit()
finally:
    dst_conn.close()
    src_conn.close()

os.chmod(dst_db, 0o600)

# 2. Verify snapshot integrity immediately before archiving media
check_conn = sqlite3.connect(str(dst_db))
try:
    rows = check_conn.execute("PRAGMA integrity_check;").fetchall()
finally:
    check_conn.close()

if rows != [("ok",)]:
    raise SystemExit(f"SQLite integrity_check failed on snapshot: {rows!r}")

# 3. Validate and copy master secret with strict 0600 permissions (never print content)
secret_bytes = src_secret.read_bytes()
valid_secret = len(secret_bytes) == 32
if not valid_secret:
    try:
        decoded = base64.urlsafe_b64decode(secret_bytes.strip() + b"===")
        valid_secret = len(decoded) == 32
    except Exception:
        valid_secret = False
if not valid_secret:
    raise SystemExit(f"Master secret at {src_secret} has unexpected format/length")

write_bytes_strict(dst_secret, secret_bytes, 0o600)
PYEOF

# Step 2: Package persistent media directories AFTER DB snapshot (explicitly excluding rebuildable audio/ cache)
MEDIA_CANDIDATE_DIRS=("map-assets" "wardrobe-assets" "generated-images" "uploads" "character-assets" "user-assets")
PRESENT_MEDIA_DIRS=()
for mdir in "${MEDIA_CANDIDATE_DIRS[@]}"; do
  if [[ -d "${DATA_DIR}/${mdir}" ]]; then
    PRESENT_MEDIA_DIRS+=("$mdir")
  fi
done

MEDIA_DIRS_CSV=""
if (( ${#PRESENT_MEDIA_DIRS[@]} > 0 )); then
  TMP_MEDIA_ARCHIVE="${BACKUP_DIR}/.${MEDIA_ARCHIVE_BASENAME}.tmp.$$.tar.gz"
  TMP_MEDIA_SHA="${BACKUP_DIR}/.${MEDIA_ARCHIVE_BASENAME}.sha256.tmp.$$"
  tar -czf "$TMP_MEDIA_ARCHIVE" -C "$DATA_DIR" "${PRESENT_MEDIA_DIRS[@]}"
  chmod 600 "$TMP_MEDIA_ARCHIVE"
  tar -tzf "$TMP_MEDIA_ARCHIVE" >/dev/null
  MEDIA_DIRS_CSV="$(IFS=,; echo "${PRESENT_MEDIA_DIRS[*]}")"
fi

# Step 3: Compute SHA-256 sidecar & write checksum manifest (metadata only, zero plaintext secrets)
"$PYTHON_BIN" - "$STAGING_DIR" "$TMP_MEDIA_ARCHIVE" "$MEDIA_ARCHIVE_BASENAME" "$MEDIA_DIRS_CSV" "$TMP_MEDIA_SHA" <<'PYEOF'
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

staging_dir = Path(sys.argv[1])
tmp_media_arg = sys.argv[2]
media_basename = sys.argv[3]
media_dirs_csv = sys.argv[4]
tmp_media_sha_arg = sys.argv[5]

dst_db = staging_dir / "rp_town.db"
dst_secret = staging_dir / "app.secret"
manifest_path = staging_dir / "backup_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_bytes_strict(path: Path, data: bytes, mode: int = 0o600) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    fd = os.open(str(path), flags, mode)
    try:
        view = memoryview(data)
        written = 0
        total = len(view)
        while written < total:
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(f"Short write to {path}: {written}/{total}")
            written += n
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(path, mode)


# 4. Compute optional media archive SHA-256 and write .sha256 sidecar
media_meta = None
if tmp_media_arg:
    media_path = Path(tmp_media_arg)
    media_sha = sha256_file(media_path)
    media_size = media_path.stat().st_size
    media_dirs = [d for d in media_dirs_csv.split(",") if d]
    media_meta = {
        "filename": media_basename,
        "bytes": media_size,
        "sha256": media_sha,
        "dirs": media_dirs,
    }
    if tmp_media_sha_arg:
        sha_line = f"{media_sha}  {media_basename}\n".encode("utf-8")
        write_bytes_strict(Path(tmp_media_sha_arg), sha_line, 0o600)

# 5. Write checksum manifest (metadata only, zero plaintext secrets)
manifest = {
    "format_version": 2,
    "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "integrity_check": "ok",
    "files": {
        "rp_town.db": {
            "bytes": dst_db.stat().st_size,
            "sha256": sha256_file(dst_db),
        },
        "app.secret": {
            "bytes": dst_secret.stat().st_size,
            "sha256": sha256_file(dst_secret),
        },
    },
    "media_archive": media_meta,
}
manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
write_bytes_strict(manifest_path, manifest_bytes, 0o600)
PYEOF

TMP_ARCHIVE="${BACKUP_DIR}/.rp-town-backup-${STAMP}.tmp.$$.tar.gz"
tar -czf "$TMP_ARCHIVE" -C "$STAGING_DIR" rp_town.db app.secret backup_manifest.json
chmod 600 "$TMP_ARCHIVE"

# Verify archive readability before atomic commit
tar -tzf "$TMP_ARCHIVE" >/dev/null

# Commit media archive + sha256 sidecar first so manifest reference is immediately valid
MEDIA_LOG="media=none"
if [[ -n "$TMP_MEDIA_ARCHIVE" ]]; then
  mv -f "$TMP_MEDIA_ARCHIVE" "$FINAL_MEDIA_ARCHIVE"
  TMP_MEDIA_ARCHIVE=""
  chmod 600 "$FINAL_MEDIA_ARCHIVE"
  if [[ -n "$TMP_MEDIA_SHA" && -f "$TMP_MEDIA_SHA" ]]; then
    mv -f "$TMP_MEDIA_SHA" "$FINAL_MEDIA_SHA"
    TMP_MEDIA_SHA=""
    chmod 600 "$FINAL_MEDIA_SHA"
  fi
  MEDIA_SIZE="$(stat -c %s "$FINAL_MEDIA_ARCHIVE")"
  MEDIA_LOG="media=${FINAL_MEDIA_ARCHIVE} (${MEDIA_SIZE} bytes, dirs=${MEDIA_DIRS_CSV})"
fi

mv -f "$TMP_ARCHIVE" "$FINAL_ARCHIVE"
TMP_ARCHIVE=""
chmod 600 "$FINAL_ARCHIVE"

# Prune older DB+secret archives strictly matching our prefix, retaining newest KEEP_COUNT
mapfile -t ALL_BACKUPS < <(
  find "$BACKUP_DIR" -maxdepth 1 -type f -name 'rp-town-backup-*.tar.gz' -printf '%f\n' \
    | LC_ALL=C sort -r
)

PRUNED=0
TOTAL="${#ALL_BACKUPS[@]}"
if (( TOTAL > KEEP_COUNT )); then
  for (( idx = KEEP_COUNT; idx < TOTAL; idx++ )); do
    rm -f -- "${BACKUP_DIR}/${ALL_BACKUPS[$idx]}"
    PRUNED=$((PRUNED + 1))
  done
fi

# Synchronized rotation for media-*.tar.gz and their .sha256 sidecars
mapfile -t ALL_MEDIA_BACKUPS < <(
  find "$BACKUP_DIR" -maxdepth 1 -type f -name 'media-*.tar.gz' -printf '%f\n' \
    | LC_ALL=C sort -r
)

MEDIA_PRUNED=0
MEDIA_TOTAL="${#ALL_MEDIA_BACKUPS[@]}"
if (( MEDIA_TOTAL > KEEP_COUNT )); then
  for (( idx = KEEP_COUNT; idx < MEDIA_TOTAL; idx++ )); do
    rm -f -- "${BACKUP_DIR}/${ALL_MEDIA_BACKUPS[$idx]}" "${BACKUP_DIR}/${ALL_MEDIA_BACKUPS[$idx]}.sha256"
    MEDIA_PRUNED=$((MEDIA_PRUNED + 1))
  done
fi

# Clean any orphaned media-*.tar.gz.sha256 sidecar files
while IFS= read -r sha_file; do
  [[ -n "$sha_file" ]] || continue
  tar_file="${sha_file%.sha256}"
  if [[ ! -f "$tar_file" ]]; then
    rm -f -- "$sha_file"
  fi
done < <(find "$BACKUP_DIR" -maxdepth 1 -type f -name 'media-*.tar.gz.sha256')

REMAINING=$((TOTAL - PRUNED))
MEDIA_REMAINING=$((MEDIA_TOTAL - MEDIA_PRUNED))
ARCHIVE_SIZE="$(stat -c %s "$FINAL_ARCHIVE")"
log "Backup complete: ${FINAL_ARCHIVE} (${ARCHIVE_SIZE} bytes, integrity_check=ok, pruned=${PRUNED}, retained=${REMAINING}/${KEEP_COUNT}; ${MEDIA_LOG}, media_pruned=${MEDIA_PRUNED}, media_retained=${MEDIA_REMAINING}/${KEEP_COUNT})"

#!/usr/bin/env bash
# =============================================================================
# Tide Town (潮汐小镇) — Safe Archive + Media Restore & Integrity Verification
# =============================================================================
# Safely validates archive members (rejects path traversal / symlinks /
# unexpected files), verifies SHA-256 manifest + companion media-*.tar.gz
# checksums + SQLite PRAGMA integrity_check + master key format in a private
# staging directory, installs rp_town.db & app.secret (600) plus media asset
# directories (700), cleans stale WAL/SHM files, and re-verifies in place.
#
# Usage:
#   restore.sh --archive FILE [--media-archive FILE | --db-only] [--target-dir DIR] [--force] [--python BIN]
#   restore.sh FILE [--media-archive FILE | --db-only] [--target-dir DIR] [--force] [--python BIN]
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
# Precedence: CLI flags > process environment > $ENV_FILE > repo default.
ENV_DATA_DIR="$(read_env_file_key "$ENV_FILE" "RP_TOWN_DATA_DIR" || true)"

ARCHIVE_PATH=""
MEDIA_ARCHIVE_PATH=""
TARGET_DIR="${RP_TOWN_DATA_DIR:-${ENV_DATA_DIR:-${REPO_DIR}/data}}"
FORCE=0
DB_ONLY=0
PYTHON_BIN="${RP_TOWN_PYTHON:-}"

usage() {
  cat <<'EOF'
Usage: restore.sh [options] [ARCHIVE_FILE]

Options:
  --archive FILE        Path to rp-town-backup-*.tar.gz archive (required)
  --media-archive FILE  Optional explicit path to media-*.tar.gz archive
                        (auto-discovered next to --archive if omitted; required
                        whenever backup_manifest.json declares one unless --db-only)
  --db-only             Restore only rp_town.db + app.secret, explicitly skipping
                        any companion media-*.tar.gz archive declared in manifest
                        (cannot be combined with --media-archive)
  --target-dir DIR      Target data directory to restore into
                        (default: $RP_TOWN_DATA_DIR, /etc/rp-town/rp-town.env, or <repo>/data)
  --force               Overwrite existing rp_town.db / app.secret / media dirs
  --python BIN          Python interpreter to use for verification
  -h, --help            Show this help message
EOF
}

log() {
  printf '[restore %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

die() {
  printf '[restore ERROR] %s\n' "$*" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --archive)
      [[ $# -ge 2 ]] || die "--archive requires a value"
      ARCHIVE_PATH="$2"
      shift 2
      ;;
    --media-archive)
      [[ $# -ge 2 ]] || die "--media-archive requires a value"
      MEDIA_ARCHIVE_PATH="$2"
      shift 2
      ;;
    --target-dir)
      [[ $# -ge 2 ]] || die "--target-dir requires a value"
      TARGET_DIR="$2"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --db-only)
      DB_ONLY=1
      shift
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
    -*)
      die "Unknown option: $1 (use --help)"
      ;;
    *)
      if [[ -z "$ARCHIVE_PATH" ]]; then
        ARCHIVE_PATH="$1"
        shift
      else
        die "Unexpected extra argument: $1"
      fi
      ;;
  esac
done

[[ -n "$TARGET_DIR" ]] || die "Target directory path must not be empty"
[[ "$TARGET_DIR" != "/" ]] && TARGET_DIR="${TARGET_DIR%/}"

[[ -n "$ARCHIVE_PATH" ]] || die "Backup archive path is required (use --archive FILE or --help)"
[[ -f "$ARCHIVE_PATH" ]] || die "Backup archive not found: ${ARCHIVE_PATH}"
[[ -r "$ARCHIVE_PATH" ]] || die "Backup archive is not readable: ${ARCHIVE_PATH}"

if (( DB_ONLY == 1 )) && [[ -n "$MEDIA_ARCHIVE_PATH" ]]; then
  die "--db-only cannot be combined with --media-archive"
fi

if [[ -n "$MEDIA_ARCHIVE_PATH" ]]; then
  [[ -f "$MEDIA_ARCHIVE_PATH" ]] || die "Media archive not found: ${MEDIA_ARCHIVE_PATH}"
  [[ -r "$MEDIA_ARCHIVE_PATH" ]] || die "Media archive is not readable: ${MEDIA_ARCHIVE_PATH}"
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

# Prevent restoring into an active production data dir while rp-town.service is running.
# Dynamically inspects systemd unit Environment (and optional EnvironmentFile override)
# instead of hardcoding any host-specific path; degrades cleanly on non-systemd hosts.
canonicalize_path() {
  local raw_path="$1"
  if command -v realpath >/dev/null 2>&1; then
    realpath -m "$raw_path" 2>/dev/null || printf '%s\n' "$raw_path"
  else
    printf '%s\n' "$raw_path"
  fi
}

CANON_TARGET="$(canonicalize_path "$TARGET_DIR")"
if command -v systemctl >/dev/null 2>&1; then
  if systemctl is-active --quiet rp-town.service 2>/dev/null; then
    ACTIVE_PROD_DIRS=()
    SYSTEMD_ENV_RAW="$(systemctl show -p Environment rp-town.service 2>/dev/null || true)"
    if [[ -n "$SYSTEMD_ENV_RAW" ]]; then
      SYSTEMD_DATA_DIR="$("$PYTHON_BIN" - "$SYSTEMD_ENV_RAW" <<'PYEOF'
import shlex
import sys

raw = sys.argv[1].strip()
if raw.startswith("Environment="):
    raw = raw[len("Environment="):]
try:
    tokens = shlex.split(raw)
except ValueError:
    tokens = raw.split()
val = ""
for tok in tokens:
    if tok.startswith("RP_TOWN_DATA_DIR="):
        val = tok.split("=", 1)[1].strip()
if val:
    print(val)
PYEOF
      )"
      if [[ -n "$SYSTEMD_DATA_DIR" ]]; then
        ACTIVE_PROD_DIRS+=("$SYSTEMD_DATA_DIR")
      fi
    fi
    ENV_FILE_DATA_DIR="${ENV_DATA_DIR}"
    if [[ -n "$ENV_FILE_DATA_DIR" ]]; then
      ACTIVE_PROD_DIRS+=("$ENV_FILE_DATA_DIR")
    fi
    if (( ${#ACTIVE_PROD_DIRS[@]} == 0 )); then
      log "WARN: rp-town.service is active, but RP_TOWN_DATA_DIR could not be determined via systemctl; ensure ${CANON_TARGET} is not in use."
    else
      for prod_dir in "${ACTIVE_PROD_DIRS[@]}"; do
        CANON_PROD="$(canonicalize_path "$prod_dir")"
        if [[ "$CANON_TARGET" == "$CANON_PROD" ]]; then
          die "rp-town.service is currently active on ${CANON_PROD}; stop it first (systemctl stop rp-town.service) before restoring."
        fi
      done
    fi
  fi
else
  log "Non-systemd environment detected (systemctl unavailable); skipping active rp-town.service guard — ensure no backend process is writing to ${CANON_TARGET}."
fi

# Guard against accidental overwrite unless --force is explicitly passed
if (( FORCE == 0 )); then
  if [[ -e "${TARGET_DIR}/rp_town.db" || -e "${TARGET_DIR}/app.secret" ]]; then
    die "Target directory already contains rp_town.db or app.secret: ${TARGET_DIR} (pass --force to overwrite)"
  fi
fi

STAGING_DIR="$(mktemp -d "${TMPDIR:-/tmp}/rp-town-restore-stage.XXXXXX")"
chmod 700 "$STAGING_DIR"

cleanup() {
  rm -rf "$STAGING_DIR"
}
trap cleanup EXIT

log "Validating and staging archive ${ARCHIVE_PATH}"

# Safe extraction + manifest SHA-256 + companion media archive SHA-256 & safe staging
# + SQLite integrity_check + master key validation
"$PYTHON_BIN" - "$ARCHIVE_PATH" "$STAGING_DIR" "$MEDIA_ARCHIVE_PATH" "$DB_ONLY" <<'PYEOF'
import base64
import hashlib
import json
import os
import sqlite3
import sys
import tarfile
from pathlib import Path, PurePosixPath

archive_path = Path(sys.argv[1])
staging_dir = Path(sys.argv[2])
explicit_media_arg = sys.argv[3]
db_only = len(sys.argv) > 4 and sys.argv[4] == "1"
allowed_names = {"rp_town.db", "app.secret", "backup_manifest.json"}
allowed_media_roots = {
    "map-assets",
    "wardrobe-assets",
    "generated-images",
    "uploads",
    "character-assets",
    "user-assets",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_stream_strict(src_fh, dst_path: Path, mode: int = 0o600) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    fd = os.open(str(dst_path), flags, mode)
    try:
        while True:
            chunk = src_fh.read(1024 * 1024)
            if not chunk:
                break
            view = memoryview(chunk)
            written = 0
            total = len(view)
            while written < total:
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError(f"Short write to {dst_path}: {written}/{total}")
                written += n
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(dst_path, mode)


with tarfile.open(archive_path, mode="r:gz") as tf:
    members = tf.getmembers()
    if not members:
        raise SystemExit("Archive is empty")

    extracted = set()
    for member in members:
        raw_name = member.name
        norm_name = raw_name[2:] if raw_name.startswith("./") else raw_name
        if (
            raw_name.startswith("/")
            or ".." in Path(norm_name).parts
            or "/" in norm_name
            or norm_name not in allowed_names
        ):
            raise SystemExit(f"Unsafe or unexpected archive entry rejected: {raw_name!r}")
        if not member.isfile():
            raise SystemExit(f"Non-regular archive entry rejected: {raw_name!r}")

        src_fh = tf.extractfile(member)
        if src_fh is None:
            raise SystemExit(f"Failed to read archive entry: {raw_name!r}")
        write_stream_strict(src_fh, staging_dir / norm_name, 0o600)
        extracted.add(norm_name)

staged_db = staging_dir / "rp_town.db"
staged_secret = staging_dir / "app.secret"
staged_manifest = staging_dir / "backup_manifest.json"

if not staged_db.is_file() or staged_db.stat().st_size == 0:
    raise SystemExit("Archive missing non-empty rp_town.db")
if not staged_secret.is_file() or staged_secret.stat().st_size == 0:
    raise SystemExit("Archive missing non-empty app.secret")

# Validate master key format (32 raw bytes or base64url encoding of 32 bytes)
secret_bytes = staged_secret.read_bytes()
valid_secret = len(secret_bytes) == 32
if not valid_secret:
    try:
        decoded = base64.urlsafe_b64decode(secret_bytes.strip() + b"===")
        valid_secret = len(decoded) == 32
    except Exception:
        valid_secret = False
if not valid_secret:
    raise SystemExit("Staged app.secret has invalid master key format/length")

# Verify checksums if backup_manifest.json is present
manifest = {}
if staged_manifest.is_file():
    manifest = json.loads(staged_manifest.read_text(encoding="utf-8"))
    files_meta = manifest.get("files", {})
    for fname, path in (("rp_town.db", staged_db), ("app.secret", staged_secret)):
        expected_sha = files_meta.get(fname, {}).get("sha256")
        if expected_sha:
            actual_sha = sha256_file(path)
            if actual_sha != expected_sha:
                raise SystemExit(f"SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual_sha}")

# Verify SQLite integrity on staged DB
conn = sqlite3.connect(str(staged_db))
try:
    rows = conn.execute("PRAGMA integrity_check;").fetchall()
finally:
    conn.close()
if rows != [("ok",)]:
    raise SystemExit(f"SQLite integrity_check failed on staged DB: {rows!r}")

# Resolve companion media-*.tar.gz archive (fail closed if manifest declares one that is missing,
# unless the operator explicitly opted into --db-only).
media_archive_path = None
manifest_media = manifest.get("media_archive") if isinstance(manifest.get("media_archive"), dict) else None
declared_media_name = str(manifest_media.get("filename") or "").strip() if manifest_media else ""

if db_only:
    if declared_media_name:
        print(
            f"[restore WARN] --db-only specified; skipping companion media archive declared in manifest: {declared_media_name}",
            file=sys.stderr,
        )
elif explicit_media_arg:
    media_archive_path = Path(explicit_media_arg)
else:
    archive_dir = archive_path.parent
    if declared_media_name:
        if (
            "/" in declared_media_name
            or "\\" in declared_media_name
            or declared_media_name in (".", "..")
            or Path(declared_media_name).name != declared_media_name
        ):
            raise SystemExit(f"Unsafe media_archive filename in backup_manifest.json: {declared_media_name!r}")
        cand = archive_dir / declared_media_name
        if not cand.is_file():
            raise SystemExit(
                f"Manifest declares companion media archive {declared_media_name!r}, "
                f"but it was not found at {cand}. "
                f"Place {declared_media_name} next to {archive_path.name}, pass --media-archive FILE, "
                f"or pass --db-only to explicitly restore only the database and master secret."
            )
        media_archive_path = cand
    else:
        base_name = archive_path.name
        if base_name.startswith("rp-town-backup-") and base_name.endswith(".tar.gz"):
            stamp = base_name[len("rp-town-backup-") : -len(".tar.gz")]
            cand = archive_dir / f"media-{stamp}.tar.gz"
            if cand.is_file():
                media_archive_path = cand

restored_media_dirs = set()
restored_media_files = 0
if media_archive_path is not None:
    actual_media_sha = sha256_file(media_archive_path)
    if (
        manifest_media
        and manifest_media.get("sha256")
        and manifest_media.get("filename") == media_archive_path.name
    ):
        expected_manifest_sha = str(manifest_media["sha256"]).strip().lower()
        if actual_media_sha != expected_manifest_sha:
            raise SystemExit(
                f"SHA-256 mismatch for media archive {media_archive_path.name} vs manifest: "
                f"expected {expected_manifest_sha}, got {actual_media_sha}"
            )
    sidecar_sha = Path(f"{media_archive_path}.sha256")
    if sidecar_sha.is_file():
        first_line = sidecar_sha.read_text(encoding="utf-8").strip().splitlines()
        if not first_line:
            raise SystemExit(f"Empty media checksum sidecar: {sidecar_sha}")
        expected_sidecar_sha = first_line[0].split()[0].strip().lower()
        if actual_media_sha != expected_sidecar_sha:
            raise SystemExit(
                f"SHA-256 mismatch for media archive {media_archive_path.name} vs sidecar: "
                f"expected {expected_sidecar_sha}, got {actual_media_sha}"
            )

    media_stage = staging_dir / "media"
    media_stage.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(media_stage, 0o700)

    with tarfile.open(media_archive_path, mode="r:gz") as mtf:
        for member in mtf.getmembers():
            raw_name = member.name
            if raw_name.startswith("/") or raw_name.startswith("\\") or "\x00" in raw_name:
                raise SystemExit(f"Unsafe absolute media archive entry rejected: {raw_name!r}")
            posix = PurePosixPath(raw_name)
            parts = [p for p in posix.parts if p not in ("", ".")]
            if not parts:
                continue
            if any(p == ".." for p in parts):
                raise SystemExit(f"Path traversal media archive entry rejected: {raw_name!r}")
            top_dir = parts[0]
            if top_dir not in allowed_media_roots:
                raise SystemExit(f"Unexpected media archive root rejected: {raw_name!r}")
            if member.issym() or member.islnk() or not (member.isdir() or member.isfile()):
                raise SystemExit(f"Unsafe non-regular media archive entry rejected: {raw_name!r}")

            dst_path = (media_stage.joinpath(*parts)).resolve()
            media_stage_resolved = media_stage.resolve()
            if dst_path != media_stage_resolved and media_stage_resolved not in dst_path.parents:
                raise SystemExit(f"Escaping media archive entry rejected: {raw_name!r}")

            restored_media_dirs.add(top_dir)
            if member.isdir():
                dst_path.mkdir(mode=0o700, parents=True, exist_ok=True)
                os.chmod(dst_path, 0o700)
            else:
                dst_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                os.chmod(dst_path.parent, 0o700)
                src_fh = mtf.extractfile(member)
                if src_fh is None:
                    raise SystemExit(f"Failed to read media archive entry: {raw_name!r}")
                write_stream_strict(src_fh, dst_path, 0o600)
                restored_media_files += 1

meta_out = {
    "media_archive": str(media_archive_path) if media_archive_path is not None else "",
    "media_dirs": sorted(restored_media_dirs),
    "media_files": restored_media_files,
}
(staging_dir / "restore_meta.json").write_text(
    json.dumps(meta_out, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
PYEOF

# Prepare target directory and all standard + private media subdirs with 700 permissions
ALL_DATA_SUBDIRS=("audio" "uploads" "map-assets" "wardrobe-assets" "generated-images" "character-assets" "user-assets")
mkdir -p "$TARGET_DIR"
chmod 700 "$TARGET_DIR"
for sub in "${ALL_DATA_SUBDIRS[@]}"; do
  mkdir -p "${TARGET_DIR}/${sub}"
  chmod 700 "${TARGET_DIR}/${sub}"
done

# Remove stale WAL/SHM sidecars so SQLite never replays old WAL frames over restored DB
rm -f "${TARGET_DIR}/rp_town.db-wal" "${TARGET_DIR}/rp_town.db-shm"

# Atomic copy into target directory with strict 600 permissions
TMP_DB="${TARGET_DIR}/.rp_town.db.restore.$$"
TMP_SECRET="${TARGET_DIR}/.app.secret.restore.$$"
cp -f "${STAGING_DIR}/rp_town.db" "$TMP_DB"
cp -f "${STAGING_DIR}/app.secret" "$TMP_SECRET"
chmod 600 "$TMP_DB" "$TMP_SECRET"
mv -f "$TMP_DB" "${TARGET_DIR}/rp_town.db"
mv -f "$TMP_SECRET" "${TARGET_DIR}/app.secret"
chmod 600 "${TARGET_DIR}/rp_town.db" "${TARGET_DIR}/app.secret"

# Install staged media directories (if a companion media archive was verified & extracted)
if (( DB_ONLY == 1 )); then
  RESTORED_MEDIA_SUMMARY="media=skipped(--db-only)"
else
  RESTORED_MEDIA_SUMMARY="media=none"
fi
if [[ -d "${STAGING_DIR}/media" ]]; then
  RESTORED_DIRS=()
  for mdir in "map-assets" "wardrobe-assets" "generated-images" "uploads" "character-assets" "user-assets"; do
    if [[ -d "${STAGING_DIR}/media/${mdir}" ]]; then
      TMP_MDIR="${TARGET_DIR}/.${mdir}.restore.$$"
      OLD_MDIR="${TARGET_DIR}/.${mdir}.old.$$"
      rm -rf "$TMP_MDIR" "$OLD_MDIR"
      cp -a "${STAGING_DIR}/media/${mdir}" "$TMP_MDIR"
      find "$TMP_MDIR" -type d -exec chmod 700 {} +
      find "$TMP_MDIR" -type f -exec chmod 600 {} +
      if [[ -e "${TARGET_DIR}/${mdir}" ]]; then
        mv "${TARGET_DIR}/${mdir}" "$OLD_MDIR"
      fi
      mv "$TMP_MDIR" "${TARGET_DIR}/${mdir}"
      chmod 700 "${TARGET_DIR}/${mdir}"
      rm -rf "$OLD_MDIR"
      RESTORED_DIRS+=("$mdir")
    fi
  done
  if (( ${#RESTORED_DIRS[@]} > 0 )); then
    RESTORED_MEDIA_SUMMARY="media_dirs=$(IFS=,; echo "${RESTORED_DIRS[*]}")"
  fi
fi

# Final post-restore verification directly on target directory
DIR_MODE="$(stat -c %a "$TARGET_DIR")"
DB_MODE="$(stat -c %a "${TARGET_DIR}/rp_town.db")"
SECRET_MODE="$(stat -c %a "${TARGET_DIR}/app.secret")"
[[ "$DIR_MODE" == "700" ]] || die "Expected target dir mode 700, got ${DIR_MODE}"
[[ "$DB_MODE" == "600" ]] || die "Expected rp_town.db mode 600, got ${DB_MODE}"
[[ "$SECRET_MODE" == "600" ]] || die "Expected app.secret mode 600, got ${SECRET_MODE}"

for sub in "${ALL_DATA_SUBDIRS[@]}"; do
  SUB_MODE="$(stat -c %a "${TARGET_DIR}/${sub}")"
  [[ "$SUB_MODE" == "700" ]] || die "Expected ${sub} dir mode 700, got ${SUB_MODE}"
done

"$PYTHON_BIN" - "${TARGET_DIR}/rp_town.db" "${TARGET_DIR}/app.secret" <<'PYEOF'
import sqlite3
import sys
from pathlib import Path

db_path = Path(sys.argv[1])
secret_path = Path(sys.argv[2])

if not secret_path.is_file() or secret_path.stat().st_size == 0:
    raise SystemExit("Post-restore verification failed: app.secret missing or empty")

conn = sqlite3.connect(str(db_path))
try:
    rows = conn.execute("PRAGMA integrity_check;").fetchall()
finally:
    conn.close()

if rows != [("ok",)]:
    raise SystemExit(f"Post-restore PRAGMA integrity_check failed: {rows!r}")
PYEOF

log "Restore verified successfully in ${TARGET_DIR} (dir=${DIR_MODE}, rp_town.db=${DB_MODE}, app.secret=${SECRET_MODE}, ${RESTORED_MEDIA_SUMMARY}, integrity_check=ok)"

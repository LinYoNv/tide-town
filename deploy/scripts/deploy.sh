#!/usr/bin/env bash
# =============================================================================
# Tide Town (潮汐小镇) — Idempotent Production Deployment & Verification Script
# =============================================================================
# Performs:
#   1. Preflight checks: required binaries, root disk free space protection,
#      and pre-deploy baseline snapshot of optional RP_TOWN_PROTECTED_PORTS.
#   2. Idempotent frontend build (`pnpm run build`) + artifact grep verification.
#   3. Safe systemd unit rendering & validation (`rp-town.service`,
#      `rp-town-backup.service`, `rp-town-backup.timer`, optional `ntfy.service`).
#   4. Non-destructive Caddy merge (appends/updates ONLY a marked RP-TOWN block;
#      asserts byte-for-byte preservation of all existing Caddyfile content
#      outside the managed markers; enforces zero HTTP Basic Auth and mandatory
#      `flush_interval -1`; validates merged Caddyfile BEFORE swap).
#   5. Controlled service restart + live verification of `/api/health`, live
#      served frontend bundle match, ntfy deny-all check (if enabled), and
#      regression check confirming 100% of baseline protected ports remain intact.
#
# Use `--dry-run` (or `--check-only`) to run offline/read-only validation
# without modifying `/etc/caddy/Caddyfile`, `/etc/systemd/system/`, or services.
# =============================================================================

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
ENV_FILE="${RP_TOWN_ENV_FILE:-/etc/rp-town/rp-town.env}"
CADDYFILE_PATH="${RP_TOWN_CADDYFILE:-/etc/caddy/Caddyfile}"
SYSTEMD_DIR="/etc/systemd/system"
MIN_FREE_MB="${RP_TOWN_MIN_FREE_MB:-2048}"
MAX_DISK_PCT="${RP_TOWN_MAX_DISK_PCT:-90}"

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

# Safely extract ONLY non-secret path/port overrides from /etc/rp-town/rp-town.env
# (never source the file or inspect/print any secrets).
# Precedence: CLI flags > process environment > /etc/rp-town/rp-town.env > defaults.
ENV_DATA_DIR="$(read_env_file_key "$ENV_FILE" "RP_TOWN_DATA_DIR" || true)"
ENV_BACKUP_DIR="$(read_env_file_key "$ENV_FILE" "RP_TOWN_BACKUP_DIR" || true)"
ENV_PROTECTED_PORTS="$(read_env_file_key "$ENV_FILE" "RP_TOWN_PROTECTED_PORTS" || true)"

DATA_DIR="${RP_TOWN_DATA_DIR:-${ENV_DATA_DIR:-/var/lib/rp-town}}"
BACKUP_DIR="${RP_TOWN_BACKUP_DIR:-${ENV_BACKUP_DIR:-/var/backups/rp-town}}"
RAW_PROTECTED_PORTS="${RP_TOWN_PROTECTED_PORTS:-${ENV_PROTECTED_PORTS:-}}"

DRY_RUN=0
SKIP_FRONTEND=0
WITH_NTFY="auto"

# Temporary workspace cleaned automatically on exit
WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/rp-town-deploy.XXXXXX")"
chmod 700 "$WORK_TMP"
trap 'rm -rf "$WORK_TMP"' EXIT

usage() {
  cat <<'EOF'
Usage: deploy.sh [options]

Options:
  --dry-run, --check-only  Read-only preflight & validation (makes ZERO host changes)
  --skip-frontend          Skip `pnpm run build` (still verifies existing frontend/dist)
  --with-ntfy              Require ntfy binary & deploy ntfy.service (default: auto)
  --min-free-mb N          Minimum free MiB required on / (default: 2048)
  --repo-dir DIR           Repository root directory (default: auto-detected)
  --data-dir DIR           Data directory path (default: $RP_TOWN_DATA_DIR, /etc/rp-town/rp-town.env, or /var/lib/rp-town)
  --backup-dir DIR         Backup directory path (default: $RP_TOWN_BACKUP_DIR, /etc/rp-town/rp-town.env, or /var/backups/rp-town)
  -h, --help               Show this help message
EOF
}

log() {
  printf '[deploy %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

warn() {
  printf '[deploy WARN] %s\n' "$*" >&2
}

die() {
  printf '[deploy ERROR] %s\n' "$*" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run|--check-only)
      DRY_RUN=1
      shift
      ;;
    --skip-frontend)
      SKIP_FRONTEND=1
      shift
      ;;
    --with-ntfy)
      WITH_NTFY="yes"
      shift
      ;;
    --min-free-mb)
      [[ $# -ge 2 ]] || die "--min-free-mb requires a value"
      MIN_FREE_MB="$2"
      shift 2
      ;;
    --repo-dir)
      [[ $# -ge 2 ]] || die "--repo-dir requires a value"
      REPO_DIR="$2"
      shift 2
      ;;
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
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown argument: $1 (use --help)"
      ;;
  esac
done

[[ "$MIN_FREE_MB" =~ ^[0-9]+$ ]] || die "--min-free-mb must be a non-negative integer"

# Normalize trailing slashes (except root "/") for clean unit template rendering
[[ "$REPO_DIR" != "/" ]] && REPO_DIR="${REPO_DIR%/}"
[[ "$DATA_DIR" != "/" ]] && DATA_DIR="${DATA_DIR%/}"
[[ "$BACKUP_DIR" != "/" ]] && BACKUP_DIR="${BACKUP_DIR%/}"

# Optional host ports to monitor for non-regression (comma- or whitespace-separated)
PROTECTED_PORTS=()
if [[ -n "$RAW_PROTECTED_PORTS" ]]; then
  IFS=$' \t\r\n,' read -r -a _parsed_ports <<< "$RAW_PROTECTED_PORTS"
  for _p in "${_parsed_ports[@]}"; do
    [[ -n "$_p" ]] || continue
    if [[ ! "$_p" =~ ^[0-9]+$ ]] || (( _p < 1 || _p > 65535 )); then
      die "Invalid port in RP_TOWN_PROTECTED_PORTS: '${_p}' (expected integer 1-65535)"
    fi
    PROTECTED_PORTS+=("$_p")
  done
fi

DEPLOY_DIR="${REPO_DIR}/deploy"
BACKEND_DIR="${REPO_DIR}/backend"
FRONTEND_DIR="${REPO_DIR}/frontend"
DIST_DIR="${FRONTEND_DIR}/dist"
CADDY_SNIPPET="${DEPLOY_DIR}/caddy/rp-town.caddy"
NTFY_CFG_SRC="${DEPLOY_DIR}/ntfy/server.yml"
VENV_PYTHON="${BACKEND_DIR}/.venv/bin/python"
VENV_UVICORN="${BACKEND_DIR}/.venv/bin/uvicorn"

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
port_is_listening() {
  local port="$1"
  ss -ltnH 2>/dev/null | awk '{print $4}' | grep -Eq "(^|:)${port}$"
}

check_disk_space() {
  local avail_mb use_pct
  avail_mb="$(df -Pm / | awk 'NR==2 {print $4}')"
  use_pct="$(df -P / | awk 'NR==2 {gsub(/%/, "", $5); print $5}')"
  log "Disk check on /: available=${avail_mb} MiB, used=${use_pct}% (min_free=${MIN_FREE_MB} MiB, max_used=${MAX_DISK_PCT}%)"
  if (( avail_mb < MIN_FREE_MB )); then
    die "Insufficient free disk space on /: ${avail_mb} MiB < ${MIN_FREE_MB} MiB"
  fi
  if (( use_pct >= MAX_DISK_PCT )); then
    die "Root filesystem usage too high: ${use_pct}% >= ${MAX_DISK_PCT}%"
  fi
}

BASELINE_PORTS=()
snapshot_baseline_ports() {
  BASELINE_PORTS=()
  local p
  for p in "${PROTECTED_PORTS[@]}"; do
    if port_is_listening "$p"; then
      BASELINE_PORTS+=("$p")
    fi
  done
  log "Protected baseline ports currently listening: ${BASELINE_PORTS[*]:-(none)}"
}

verify_baseline_ports() {
  local p missing=()
  for p in "${BASELINE_PORTS[@]}"; do
    if ! port_is_listening "$p"; then
      missing+=("$p")
    fi
  done
  if (( ${#missing[@]} > 0 )); then
    die "Host regression detected! Previously listening protected ports went down: ${missing[*]}"
  fi
  log "Host non-regression check passed: all baseline protected ports remain listening (${BASELINE_PORTS[*]:-(none)})"
}

check_prerequisites() {
  local bin
  for bin in caddy systemctl ss curl grep awk tar; do
    command -v "$bin" >/dev/null 2>&1 || die "Required command not found: ${bin}"
  done
  [[ -x "$VENV_PYTHON" ]] || die "Backend venv Python not found: ${VENV_PYTHON}"
  [[ -x "$VENV_UVICORN" ]] || die "Backend venv uvicorn not found: ${VENV_UVICORN}"
  [[ -f "$CADDY_SNIPPET" ]] || die "Caddy snippet not found: ${CADDY_SNIPPET}"
  [[ -f "$NTFY_CFG_SRC" ]] || die "ntfy server.yml template not found: ${NTFY_CFG_SRC}"
  if (( SKIP_FRONTEND == 0 && DRY_RUN == 0 )); then
    command -v pnpm >/dev/null 2>&1 || die "Required command not found: pnpm"
  fi
}

has_caddy_basic_auth_directive() {
  local file="$1"
  [[ -r "$file" ]] || return 1
  # Restrict check strictly to the RP-TOWN managed block so unrelated host sites
  # with their own basic_auth are never blocked. Strip '#' comments before matching.
  awk '
    { sub(/\r$/, "") }
    $0 == "# >>> RP-TOWN-MANAGED-START >>>" { in_block = 1; next }
    $0 == "# <<< RP-TOWN-MANAGED-END <<<"   { in_block = 0; next }
    in_block {
      line = $0
      sub(/#.*$/, "", line)
      if (tolower(line) ~ /(^|[[:space:]])basic_?auth([[:space:]]|[{]|$)/) {
        found = 1
        exit 0
      }
    }
    END { exit (found ? 0 : 1) }
  ' "$file"
}

validate_caddy_and_prepare_merge() {
  # Hard security checks on snippet (zero basicauth anywhere, active or commented)
  if grep -Eiq 'basic_?auth' "$CADDY_SNIPPET"; then
    die "Security policy violation: HTTP Basic Auth token is forbidden in ${CADDY_SNIPPET}"
  fi
  if ! grep -Fq 'flush_interval -1' "$CADDY_SNIPPET"; then
    die "Caddy snippet missing mandatory 'flush_interval -1': ${CADDY_SNIPPET}"
  fi

  log "Validating standalone Caddy snippet: ${CADDY_SNIPPET}"
  caddy validate --config "$CADDY_SNIPPET" --adapter caddyfile >/dev/null

  MERGED_CADDYFILE="${WORK_TMP}/Caddyfile.merged"

  "$VENV_PYTHON" - "$CADDYFILE_PATH" "$CADDY_SNIPPET" "$MERGED_CADDYFILE" <<'PYEOF'
import sys
from pathlib import Path

host_path = Path(sys.argv[1])
snippet_path = Path(sys.argv[2])
out_path = Path(sys.argv[3])

START = b"# >>> RP-TOWN-MANAGED-START >>>"
END = b"# <<< RP-TOWN-MANAGED-END <<<"

existing = host_path.read_bytes() if host_path.is_file() else b""
snippet = snippet_path.read_bytes().strip()
managed_core = START + b"\n" + snippet + b"\n" + END

start_count = existing.count(START)
end_count = existing.count(END)

if start_count == 0 and end_count == 0:
    if not existing:
        merged = managed_core + b"\n"
    elif existing.endswith(b"\n\n"):
        merged = existing + managed_core + b"\n"
    elif existing.endswith(b"\n"):
        merged = existing + b"\n" + managed_core + b"\n"
    else:
        merged = existing + b"\n\n" + managed_core + b"\n"
elif start_count == 1 and end_count == 1:
    start_idx = existing.index(START)
    end_idx = existing.index(END)
    if end_idx <= start_idx:
        raise SystemExit(
            f"Safety abort: malformed RP-TOWN managed markers (END before START) in {host_path}"
        )
    pre = existing[:start_idx]
    post = existing[end_idx + len(END) :]
    merged = pre + managed_core + post
else:
    raise SystemExit(
        f"Safety abort: unbalanced or duplicate RP-TOWN managed markers in {host_path} "
        f"(start={start_count}, end={end_count})"
    )

out_path.write_bytes(merged)
PYEOF

  # Generic byte-for-byte preservation check: everything outside the managed
  # START/END markers in the original Caddyfile MUST remain untouched verbatim.
  "$VENV_PYTHON" - "$CADDYFILE_PATH" "$CADDY_SNIPPET" "$MERGED_CADDYFILE" <<'PYEOF'
import sys
from pathlib import Path

host_path = Path(sys.argv[1])
snippet_path = Path(sys.argv[2])
merged_path = Path(sys.argv[3])

START = b"# >>> RP-TOWN-MANAGED-START >>>"
END = b"# <<< RP-TOWN-MANAGED-END <<<"

existing = host_path.read_bytes() if host_path.is_file() else b""
snippet = snippet_path.read_bytes().strip()
merged = merged_path.read_bytes()

if merged.count(START) != 1 or merged.count(END) != 1:
    raise SystemExit("Safety abort: merged Caddyfile does not contain exactly one managed marker pair!")

m_start = merged.index(START)
m_end = merged.index(END)
if m_end <= m_start:
    raise SystemExit("Safety abort: merged Caddyfile has END marker before START marker!")

merged_pre = merged[:m_start]
merged_post = merged[m_end + len(END) :]
merged_block = merged[m_start : m_end + len(END)]
expected_block = START + b"\n" + snippet + b"\n" + END

if merged_block != expected_block:
    raise SystemExit("Safety abort: merged Caddyfile managed block does not match snippet bytes!")

if START in existing and END in existing:
    o_start = existing.index(START)
    o_end = existing.index(END)
    orig_pre = existing[:o_start]
    orig_post = existing[o_end + len(END) :]
    if merged_pre != orig_pre or merged_post != orig_post:
        raise SystemExit(
            "Safety abort: merged Caddyfile modified bytes outside the RP-TOWN managed block!"
        )
else:
    if not merged_pre.startswith(existing):
        raise SystemExit(
            "Safety abort: merged Caddyfile did not preserve existing Caddyfile bytes verbatim!"
        )
    sep = merged_pre[len(existing) :]
    if sep not in (b"", b"\n", b"\n\n"):
        raise SystemExit(
            f"Safety abort: unexpected bytes inserted before managed block: {sep!r}"
        )
    if merged_post not in (b"", b"\n"):
        raise SystemExit(
            f"Safety abort: unexpected trailing bytes after managed block: {merged_post!r}"
        )
PYEOF

  # Check active (non-comment) directives inside the RP-TOWN managed block only,
  # so unrelated host sites with their own basic_auth are never false-positived.
  if has_caddy_basic_auth_directive "$MERGED_CADDYFILE"; then
    die "Safety abort: RP-TOWN managed Caddyfile block contains forbidden active HTTP Basic Auth directive!"
  fi

  log "Validating merged Caddyfile candidate (leaving live ${CADDYFILE_PATH} untouched for now)"
  caddy validate --config "$MERGED_CADDYFILE" --adapter caddyfile >/dev/null
}

MAIN_JS_BUNDLE=""
build_and_verify_frontend() {
  if (( SKIP_FRONTEND == 0 )); then
    log "Building frontend SPA with pnpm run build in ${FRONTEND_DIR}"
    (cd "$FRONTEND_DIR" && pnpm run build)
  else
    log "Skipping frontend build (--skip-frontend)"
  fi

  [[ -f "${DIST_DIR}/index.html" ]] || die "Built frontend entry missing: ${DIST_DIR}/index.html"
  grep -Fq 'viewport-fit=cover' "${DIST_DIR}/index.html" \
    || die "Frontend index.html missing viewport-fit=cover (Android 16 edge-to-edge requirement)"

  MAIN_JS_BUNDLE="$(grep -Eo 'assets/index-[^"]+\.js' "${DIST_DIR}/index.html" | head -n 1 || true)"
  [[ -n "$MAIN_JS_BUNDLE" ]] || die "Could not locate built JS bundle reference in ${DIST_DIR}/index.html"
  [[ -s "${DIST_DIR}/${MAIN_JS_BUNDLE}" ]] || die "Built JS bundle missing or empty: ${DIST_DIR}/${MAIN_JS_BUNDLE}"

  MAIN_CSS_BUNDLE="$(grep -Eo 'assets/index-[^"]+\.css' "${DIST_DIR}/index.html" | head -n 1 || true)"
  if [[ -n "$MAIN_CSS_BUNDLE" ]]; then
    [[ -s "${DIST_DIR}/${MAIN_CSS_BUNDLE}" ]] || die "Built CSS bundle missing or empty: ${DIST_DIR}/${MAIN_CSS_BUNDLE}"
  fi

  # Verify no accidental encrypted ciphertext leaked into frontend/dist
  if grep -REqs 'enc:v1:[A-Za-z0-9_-]{20,}' "$DIST_DIR"; then
    die "Security abort: unexpected encrypted secret ciphertext found inside ${DIST_DIR}"
  fi

  log "Frontend artifact verified: ${DIST_DIR}/index.html -> ${MAIN_JS_BUNDLE}${MAIN_CSS_BUNDLE:+, ${MAIN_CSS_BUNDLE}}"
}

RENDERED_UNITS_DIR="${WORK_TMP}/units"
render_systemd_units() {
  mkdir -p "$RENDERED_UNITS_DIR"
  "$VENV_PYTHON" - "${DEPLOY_DIR}/systemd" "$RENDERED_UNITS_DIR" "$REPO_DIR" "$DATA_DIR" "$BACKUP_DIR" <<'PYEOF'
import re
import sys
from pathlib import Path

src_dir = Path(sys.argv[1])
dst_dir = Path(sys.argv[2])
replacements = {
    "/opt/tide-town": sys.argv[3],
    "/var/lib/rp-town": sys.argv[4],
    "/var/backups/rp-town": sys.argv[5],
}
pattern = re.compile("|".join(re.escape(k) for k in replacements))

for unit_name in ("rp-town.service", "rp-town-backup.service", "rp-town-backup.timer"):
    raw = (src_dir / unit_name).read_text(encoding="utf-8")
    rendered = pattern.sub(lambda m: replacements[m.group(0)], raw)
    (dst_dir / unit_name).write_bytes(rendered.encode("utf-8"))
PYEOF
}

validate_scripts_and_units_offline() {
  local sh_file
  for sh_file in "${DEPLOY_DIR}/scripts/deploy.sh" "${DEPLOY_DIR}/scripts/backup.sh" "${DEPLOY_DIR}/scripts/restore.sh"; do
    bash -n "$sh_file" || die "Shell syntax error in ${sh_file}"
  done

  render_systemd_units

  if command -v systemd-analyze >/dev/null 2>&1; then
    systemd-analyze verify \
      "${RENDERED_UNITS_DIR}/rp-town.service" \
      "${RENDERED_UNITS_DIR}/rp-town-backup.service" \
      "${RENDERED_UNITS_DIR}/rp-town-backup.timer" \
      || die "systemd-analyze verify failed for Tide Town units"
  fi
  log "Offline syntax checks passed for shell scripts and rendered systemd units"
}

install_systemd_and_ntfy() {
  mkdir -p "$DATA_DIR" "${DATA_DIR}/audio" "${DATA_DIR}/uploads" "${DATA_DIR}/map-assets" "$BACKUP_DIR"
  chmod 700 "$DATA_DIR" "${DATA_DIR}/audio" "${DATA_DIR}/uploads" "${DATA_DIR}/map-assets" "$BACKUP_DIR"

  render_systemd_units
  install -m 0644 "${RENDERED_UNITS_DIR}/rp-town.service" "${SYSTEMD_DIR}/rp-town.service"
  install -m 0644 "${RENDERED_UNITS_DIR}/rp-town-backup.service" "${SYSTEMD_DIR}/rp-town-backup.service"
  install -m 0644 "${RENDERED_UNITS_DIR}/rp-town-backup.timer" "${SYSTEMD_DIR}/rp-town-backup.timer"

  NTFY_DEPLOYED=0
  local ntfy_bin=""
  if [[ -x /usr/local/bin/ntfy ]]; then
    ntfy_bin="/usr/local/bin/ntfy"
  elif [[ -x /usr/bin/ntfy ]]; then
    ntfy_bin="/usr/bin/ntfy"
  elif command -v ntfy >/dev/null 2>&1; then
    ntfy_bin="$(command -v ntfy)"
  fi

  if [[ "$WITH_NTFY" == "yes" ]] || [[ "$WITH_NTFY" == "auto" && -n "$ntfy_bin" ]]; then
    [[ -n "$ntfy_bin" && -x "$ntfy_bin" ]] || die "--with-ntfy requested, but ntfy binary is not installed in /usr/local/bin/ntfy or /usr/bin/ntfy"
    mkdir -p /etc/ntfy
    chmod 750 /etc/ntfy
    if [[ ! -f /etc/ntfy/server.yml ]]; then
      install -m 0640 "$NTFY_CFG_SRC" /etc/ntfy/server.yml
      log "Installed initial /etc/ntfy/server.yml (remember to provision user/token with ntfy user/token commands)"
    else
      log "Preserving existing /etc/ntfy/server.yml (not overwritten)"
    fi
    install -m 0644 "${DEPLOY_DIR}/systemd/ntfy.service" "${SYSTEMD_DIR}/ntfy.service"
    sed -i "s|^ExecStart=.*|ExecStart=${ntfy_bin} serve --config /etc/ntfy/server.yml|" "${SYSTEMD_DIR}/ntfy.service"
    NTFY_DEPLOYED=1
  else
    warn "ntfy binary not installed yet; skipping ntfy.service install (re-run with --with-ntfy after installing ntfy)"
  fi

  systemctl daemon-reload

  local units_to_verify=(rp-town.service rp-town-backup.service rp-town-backup.timer)
  if (( NTFY_DEPLOYED == 1 )); then
    units_to_verify+=(ntfy.service)
  fi
  systemd-analyze verify "${units_to_verify[@]}"

  systemctl enable rp-town.service rp-town-backup.timer
  if (( NTFY_DEPLOYED == 1 )); then
    systemctl enable ntfy.service
  fi
}

apply_caddy_config() {
  local ts bak_path
  ts="$(date -u +%Y%m%dT%H%M%S)"
  if [[ -f "$CADDYFILE_PATH" ]]; then
    bak_path="${CADDYFILE_PATH}.bak.${ts}"
    cp -p "$CADDYFILE_PATH" "$bak_path"
    # Keep only the latest 3 Caddyfile backups to protect root disk space
    mapfile -t old_baks < <(
      find "$(dirname "$CADDYFILE_PATH")" -maxdepth 1 -type f -name "$(basename "$CADDYFILE_PATH").bak.*" -printf '%p\n' \
        | LC_ALL=C sort -r | tail -n +4
    )
    if (( ${#old_baks[@]} > 0 )); then
      rm -f -- "${old_baks[@]}"
    fi
  fi

  install -m 0644 "$MERGED_CADDYFILE" "$CADDYFILE_PATH"
  caddy validate --config "$CADDYFILE_PATH" --adapter caddyfile >/dev/null
  systemctl reload caddy
  log "Caddy configuration safely updated and reloaded (existing host sites preserved byte-for-byte)"
}

restart_and_verify_live() {
  systemctl restart rp-town.service
  systemctl start rp-town-backup.timer
  if (( NTFY_DEPLOYED == 1 )); then
    systemctl restart ntfy.service
  fi

  # Wait up to 20 seconds for backend /api/health to become ready
  local attempt health_json=""
  for (( attempt = 1; attempt <= 20; attempt++ )); do
    if health_json="$(curl -fsS --max-time 2 http://127.0.0.1:8410/api/health 2>/dev/null)"; then
      if grep -Fq '"status":"ok"' <<<"$health_json" && grep -Fq '"db":"ok"' <<<"$health_json"; then
        break
      fi
    fi
    sleep 1
  done

  if [[ -z "$health_json" ]] || ! grep -Fq '"status":"ok"' <<<"$health_json"; then
    die "Backend health check failed on http://127.0.0.1:8410/api/health (last response: ${health_json:-empty})"
  fi
  log "Backend /api/health OK: ${health_json}"

  # Verify systemd active/enabled state
  [[ "$(systemctl is-active rp-town.service)" == "active" ]] || die "rp-town.service is not active"
  [[ "$(systemctl is-enabled rp-town.service)" == "enabled" ]] || die "rp-town.service is not enabled"

  # Verify live served HTML matches newly built frontend/dist JS bundle
  if [[ -n "$MAIN_JS_BUNDLE" ]]; then
    local live_html
    live_html="$(curl -fsS --max-time 5 http://127.0.0.1:8410/)"
    if ! grep -Fq "$MAIN_JS_BUNDLE" <<<"$live_html"; then
      die "Live served HTML does not reference built bundle ${MAIN_JS_BUNDLE}!"
    fi
    log "Live frontend bundle confirmed active: ${MAIN_JS_BUNDLE}"
  fi

  # Verify Caddy :8411 listening and proxying /api/health
  port_is_listening 8411 || die "Caddy port :8411 is not listening after reload"
  if curl -fsS --max-time 3 http://127.0.0.1:8411/api/health >/dev/null 2>&1; then
    log "Caddy reverse proxy :8411 -> 127.0.0.1:8410 health check OK"
  else
    warn "Direct HTTP probe on 127.0.0.1:8411/api/health did not return 200 (expected if custom TLS is enabled on :8411)"
  fi

  # Verify ntfy deny-all if deployed
  if (( NTFY_DEPLOYED == 1 )); then
    [[ "$(systemctl is-active ntfy.service)" == "active" ]] || die "ntfy.service is not active"
    port_is_listening 8415 || die "ntfy port :8415 is not listening"
    port_is_listening 8416 || die "Caddy ntfy proxy port :8416 is not listening"
    local anon_code
    anon_code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8415/rp-town-anon-probe/json || echo "000")"
    if [[ "$anon_code" != "401" && "$anon_code" != "403" ]]; then
      die "ntfy security failure: expected 401/403 for anonymous access, got HTTP ${anon_code}"
    fi
    log "ntfy deny-all check passed (anonymous probe returned HTTP ${anon_code})"
  fi
}

# -----------------------------------------------------------------------------
# Main Flow
# -----------------------------------------------------------------------------
log "Starting Tide Town deployment (dry_run=${DRY_RUN}, repo=${REPO_DIR}, data=${DATA_DIR}, backup=${BACKUP_DIR})"
check_prerequisites
check_disk_space
snapshot_baseline_ports
validate_scripts_and_units_offline
validate_caddy_and_prepare_merge

if (( DRY_RUN == 1 )); then
  if [[ -f "${DIST_DIR}/index.html" ]]; then
    SKIP_FRONTEND=1
    build_and_verify_frontend
  else
    log "Dry-run note: ${DIST_DIR}/index.html not built yet (skipped in --dry-run)"
  fi
  log "DRY-RUN PASSED: all preflight, disk, script, unit, and merged Caddyfile checks succeeded with ZERO host modifications."
  exit 0
fi

build_and_verify_frontend
install_systemd_and_ntfy
apply_caddy_config
restart_and_verify_live
verify_baseline_ports

log "Deployment completed cleanly and all runtime & host non-regression checks passed."

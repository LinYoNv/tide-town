#!/usr/bin/env bash
# M5-01 Static Compliance Verifier for Android 16 (API 36) APK
# Validates compileSdk=36, targetSdk=36, all required permissions,
# CompanionPushService remoteMessaging FGS, BootReceiver, Deep Link,
# and reverse redline: ZERO dataSync anywhere in the compiled APK manifest.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOBILE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DEFAULT_APK="$MOBILE_DIR/android/app/build/outputs/apk/debug/app-debug.apk"
SOURCE_MANIFEST="$MOBILE_DIR/android/app/src/main/AndroidManifest.xml"

APK_PATH="$DEFAULT_APK"
CHECK_SOURCE=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --apk-only)
            CHECK_SOURCE=0
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--apk-only] [path/to/app.apk]"
            exit 0
            ;;
        *)
            APK_PATH="$1"
            shift
            ;;
    esac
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
        local line key val
        while IFS= read -r line || [[ -n "$line" ]]; do
            line="${line%$'\r'}"
            line="${line#"${line%%[![:space:]]*}"}"
            [[ -z "$line" || "$line" == \#* || "$line" != *=* ]] && continue
            key="${line%%=*}"
            key="${key%"${key##*[![:space:]]}"}"
            [[ "$key" == "sdk.dir" ]] || continue
            val="${line#*=}"
            val="${val#"${val%%[![:space:]]*}"}"
            val="${val%"${val##*[![:space:]]}"}"
            if [[ -n "$val" && -d "$val" ]]; then
                printf '%s\n' "$val"
                return 0
            fi
        done < "$local_props"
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

find_apkanalyzer() {
    if [[ -n "$ANDROID_HOME" && -x "$ANDROID_HOME/cmdline-tools/latest/bin/apkanalyzer" ]]; then
        echo "$ANDROID_HOME/cmdline-tools/latest/bin/apkanalyzer"
        return 0
    fi
    if command -v apkanalyzer >/dev/null 2>&1; then
        command -v apkanalyzer
        return 0
    fi
    return 1
}

if [[ ! -f "$APK_PATH" || ! -s "$APK_PATH" ]]; then
    echo "[FAIL] APK not found or empty: $APK_PATH" >&2
    exit 1
fi

AAPT2_BIN="$(find_aapt2)" || { echo "[FAIL] aapt2 binary not found" >&2; exit 1; }
APKANALYZER_BIN="$(find_apkanalyzer)" || { echo "[FAIL] apkanalyzer binary not found" >&2; exit 1; }

echo "=== M5-01 APK Static Compliance Check ==="
echo "APK:          $APK_PATH ($(stat -c%s "$APK_PATH") bytes)"
echo "aapt2:        $AAPT2_BIN"
echo "apkanalyzer:  $APKANALYZER_BIN"

BADGING_OUT="$("$AAPT2_BIN" dump badging "$APK_PATH")"
MANIFEST_XML="$("$APKANALYZER_BIN" manifest print "$APK_PATH")"

python3 - "$BADGING_OUT" "$MANIFEST_XML" "$CHECK_SOURCE" "$SOURCE_MANIFEST" <<'PYEOF'
import os
import re
import sys
import xml.etree.ElementTree as ET

badging = sys.argv[1]
manifest_xml = sys.argv[2]
check_source = sys.argv[3] == "1"
source_manifest_path = sys.argv[4]

ANDROID_NS = "{http://schemas.android.com/apk/res/android}"
failures: list[str] = []

def check(cond: bool, ok_msg: str, fail_msg: str) -> None:
    if cond:
        print(f"[PASS] {ok_msg}")
    else:
        print(f"[FAIL] {fail_msg}", file=sys.stderr)
        failures.append(fail_msg)

# 1. aapt2 dump badging checks
pkg_match = re.search(r"(?m)^package:\s+name='([^']+)'", badging)
compile_match = re.search(r"compileSdkVersion='(\d+)'", badging)
target_match = re.search(r"(?m)^targetSdkVersion:'(\d+)'", badging)
min_match = re.search(r"(?m)^sdkVersion:'(\d+)'", badging)

check(
    pkg_match is not None and pkg_match.group(1) == "com.rptown.app",
    f"aapt2 package name = {pkg_match.group(1) if pkg_match else 'MISSING'}",
    f"Expected package name 'com.rptown.app', got {pkg_match.group(1) if pkg_match else 'MISSING'}",
)
check(
    compile_match is not None and compile_match.group(1) == "36",
    f"aapt2 compileSdkVersion = {compile_match.group(1) if compile_match else 'MISSING'}",
    f"Expected compileSdkVersion='36', got {compile_match.group(1) if compile_match else 'MISSING'}",
)
check(
    target_match is not None and target_match.group(1) == "36",
    f"aapt2 targetSdkVersion = {target_match.group(1) if target_match else 'MISSING'} (minSdk={min_match.group(1) if min_match else '24'})",
    f"Expected targetSdkVersion:'36', got {target_match.group(1) if target_match else 'MISSING'}",
)

# 2. apkanalyzer manifest XML structural checks
root = ET.fromstring(manifest_xml)
manifest_compile_sdk = root.attrib.get(f"{ANDROID_NS}compileSdkVersion")
uses_sdk = root.find("uses-sdk")
manifest_min_sdk = uses_sdk.attrib.get(f"{ANDROID_NS}minSdkVersion") if uses_sdk is not None else None
manifest_target_sdk = uses_sdk.attrib.get(f"{ANDROID_NS}targetSdkVersion") if uses_sdk is not None else None

check(
    manifest_compile_sdk == "36",
    f"apkanalyzer manifest compileSdkVersion = {manifest_compile_sdk}",
    f"apkanalyzer manifest compileSdkVersion expected '36', got {manifest_compile_sdk!r}",
)
check(
    manifest_target_sdk == "36",
    f"apkanalyzer uses-sdk targetSdkVersion = {manifest_target_sdk} (minSdk={manifest_min_sdk})",
    f"apkanalyzer uses-sdk targetSdkVersion expected '36', got {manifest_target_sdk!r}",
)

# 3. Required permissions (exact set inclusion with explicit diff)
required_perms = {
    "android.permission.FOREGROUND_SERVICE",
    "android.permission.FOREGROUND_SERVICE_REMOTE_MESSAGING",
    "android.permission.POST_NOTIFICATIONS",
    "android.permission.RECEIVE_BOOT_COMPLETED",
    "android.permission.INTERNET",
    "android.permission.ACCESS_NETWORK_STATE",
    "android.permission.REQUEST_IGNORE_BATTERY_OPTIMIZATIONS",
}
declared_perms = {
    elem.attrib.get(f"{ANDROID_NS}name", "")
    for elem in root.findall("uses-permission")
}
missing_perms = sorted(required_perms - declared_perms)
check(
    len(missing_perms) == 0,
    f"All {len(required_perms)} required permissions declared",
    f"Missing required permissions in APK manifest: {missing_perms}",
)
check(
    "android.permission.FOREGROUND_SERVICE_DATA_SYNC" not in declared_perms,
    "No FOREGROUND_SERVICE_DATA_SYNC permission in APK manifest",
    "FORBIDDEN permission FOREGROUND_SERVICE_DATA_SYNC found in APK manifest!",
)

# 4. Reverse redline: zero dataSync text OR bit 0x1 in ANY service foregroundServiceType
def parse_fgs_flags(raw: str | None) -> tuple[int, list[str]]:
    if not raw:
        return 0, []
    raw_s = raw.strip()
    if raw_s.lower().startswith("0x"):
        return int(raw_s, 16), [raw_s]
    if raw_s.isdigit():
        return int(raw_s, 10), [raw_s]
    tokens = [t.strip() for t in raw_s.split("|") if t.strip()]
    mask = 0
    for tok in tokens:
        low = tok.lower()
        if low == "datasync":
            mask |= 0x1
        elif low == "remotemessaging":
            mask |= 0x200
    return mask, tokens

datasync_text_hits = re.findall(r"datasync", manifest_xml, flags=re.IGNORECASE)
check(
    len(datasync_text_hits) == 0,
    "APK decoded manifest contains zero 'dataSync' occurrences",
    f"FORBIDDEN 'dataSync' text found {len(datasync_text_hits)} time(s) in APK decoded manifest!",
)

app = root.find("application")
check(app is not None, "<application> node present", "<application> node missing in APK manifest")

if app is not None:
    cleartext = app.attrib.get(f"{ANDROID_NS}usesCleartextTraffic", "false")
    check(
        cleartext.lower() != "true",
        f"Global usesCleartextTraffic is disabled ({cleartext})",
        "Security violation: usesCleartextTraffic='true' in APK manifest",
    )

    services = app.findall("service")
    datasync_services = []
    companion_service = None
    for svc in services:
        name = svc.attrib.get(f"{ANDROID_NS}name", "")
        raw_fgs = svc.attrib.get(f"{ANDROID_NS}foregroundServiceType")
        mask, tokens = parse_fgs_flags(raw_fgs)
        if (mask & 0x1) != 0 or any(t.lower() == "datasync" for t in tokens):
            datasync_services.append((name, raw_fgs))
        if name in ("com.rptown.app.CompanionPushService", ".CompanionPushService"):
            companion_service = svc

    check(
        len(datasync_services) == 0,
        "Zero <service> nodes carry dataSync foregroundServiceType bit (0x1)",
        f"FORBIDDEN dataSync foregroundServiceType detected on service(s): {datasync_services}",
    )

    check(
        companion_service is not None,
        "CompanionPushService declared in APK manifest",
        "CompanionPushService missing from APK manifest",
    )
    if companion_service is not None:
        raw_fgs = companion_service.attrib.get(f"{ANDROID_NS}foregroundServiceType")
        exported = companion_service.attrib.get(f"{ANDROID_NS}exported")
        mask, tokens = parse_fgs_flags(raw_fgs)
        has_rm = (mask & 0x200) != 0 or any(t.lower() == "remotemessaging" for t in tokens)
        has_ds = (mask & 0x1) != 0 or any(t.lower() == "datasync" for t in tokens)
        check(
            has_rm and not has_ds,
            f"CompanionPushService foregroundServiceType = {raw_fgs!r} (remoteMessaging=True, dataSync=False)",
            f"CompanionPushService foregroundServiceType invalid: {raw_fgs!r} (must be remoteMessaging / 0x200 without dataSync)",
        )
        check(
            exported == "false",
            "CompanionPushService android:exported = false",
            f"CompanionPushService android:exported must be 'false', got {exported!r}",
        )

    # 5. BootReceiver check
    boot_receiver = None
    for rcv in app.findall("receiver"):
        name = rcv.attrib.get(f"{ANDROID_NS}name", "")
        if name in ("com.rptown.app.BootReceiver", ".BootReceiver"):
            boot_receiver = rcv
            break
    check(
        boot_receiver is not None,
        "BootReceiver declared in APK manifest",
        "BootReceiver missing from APK manifest",
    )
    if boot_receiver is not None:
        actions = {
            act.attrib.get(f"{ANDROID_NS}name", "")
            for flt in boot_receiver.findall("intent-filter")
            for act in flt.findall("action")
        }
        required_boot_actions = {
            "android.intent.action.BOOT_COMPLETED",
            "android.intent.action.MY_PACKAGE_REPLACED",
        }
        missing_boot = sorted(required_boot_actions - actions)
        check(
            len(missing_boot) == 0,
            f"BootReceiver handles {sorted(required_boot_actions)}",
            f"BootReceiver missing intent actions: {missing_boot}",
        )

    # 6. MainActivity Deep Link rptown:// check
    main_act = None
    for act in app.findall("activity"):
        name = act.attrib.get(f"{ANDROID_NS}name", "")
        if name in ("com.rptown.app.MainActivity", ".MainActivity"):
            main_act = act
            break
    has_deeplink = False
    if main_act is not None:
        for flt in main_act.findall("intent-filter"):
            act_names = {a.attrib.get(f"{ANDROID_NS}name", "") for a in flt.findall("action")}
            schemes = {d.attrib.get(f"{ANDROID_NS}scheme", "") for d in flt.findall("data")}
            if "android.intent.action.VIEW" in act_names and "rptown" in schemes:
                has_deeplink = True
                break
    check(
        has_deeplink,
        "MainActivity declares ACTION_VIEW Deep Link scheme 'rptown'",
        "MainActivity missing ACTION_VIEW Deep Link intent-filter for scheme 'rptown'",
    )

# 7. Source AndroidManifest.xml zero-dataSync check (when enabled and present)
if check_source and os.path.isfile(source_manifest_path):
    with open(source_manifest_path, "r", encoding="utf-8") as fh:
        src_text = fh.read()
    src_hits = re.findall(r"datasync", src_text, flags=re.IGNORECASE)
    check(
        len(src_hits) == 0,
        f"Source {os.path.basename(source_manifest_path)} contains zero 'dataSync' occurrences",
        f"FORBIDDEN 'dataSync' found {len(src_hits)} time(s) in source {source_manifest_path}!",
    )

if failures:
    print(f"\n[M5-01 FAILED] {len(failures)} compliance error(s) detected.", file=sys.stderr)
    sys.exit(1)

print("\n[M5-01 PASSED] APK satisfies all Android 16 (API 36) remoteMessaging & zero-dataSync rules.")
PYEOF

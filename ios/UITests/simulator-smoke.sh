#!/usr/bin/env bash
set -euo pipefail
app="$1"
out="$2"
mkdir -p "$out"
test -d "$app"
scripts="$(cd "$(dirname "$0")" && pwd)"
device="$(xcrun simctl list devices available -j | python3 -c '
import json, re, sys
items = []
for runtime, devices in json.load(sys.stdin)["devices"].items():
    version = re.search(r"\.iOS-(\d+)-(\d+)", runtime)
    if not version or int(version[1]) < 26:
        continue
    for device in devices:
        if device["isAvailable"] and device["name"].startswith("iPad"):
            items.append((int(version[1]), int(version[2]), device["name"], device["udid"]))
if not items:
    sys.exit("An iPad simulator with iOS 26+ is required")
print(max(items)[-1])
')"
python3 "$scripts/fixture.py" >"$out/receiver.log" 2>&1 &
receiver_pid=$!
trap 'kill "$receiver_pid" 2>/dev/null || true' EXIT
for _ in {1..15}; do
    if curl --noproxy '*' -fsS http://127.0.0.1:8765/api/sessions >/dev/null; then break; fi
    sleep 1
done
kill -0 "$receiver_pid"
xcrun simctl bootstatus "$device" -b
xcrun simctl list devices booted >"$out/simulator.txt"
xcrun simctl install "$device" "$app"
xcrun swiftc "$scripts/VisibleText.swift" -o "$RUNNER_TEMP/read-scan-screen"

capture() {
    local page="$1"
    shift
    for _ in {1..12}; do
        xcrun simctl io "$device" screenshot "$out/$page.png"
        if "$RUNNER_TEMP/read-scan-screen" "$out/$page.png" "$out/$page-layout.json" "$@" >"$out/$page.txt"; then return 0; fi
        sleep 2
    done
    echo "Expected native controls were not visible on the $page screen: $*" >&2
    cat "$out/$page.txt" "$out/$page-layout.json" >&2
    return 1
}

# Use persisted app preferences for both tabs and keep all data on the CI runner.
xcrun simctl launch "$device" com.aidenwu.Scan -appLang en -receiverHost 127.0.0.1 >"$out/scan-launch.txt"
capture scan 0.35 "Receiver address" "TCP port" "Start streaming"
xcrun simctl terminate "$device" com.aidenwu.Scan
xcrun simctl launch "$device" com.aidenwu.Scan -appLang en -receiverHost 127.0.0.1 --open-sessions >"$out/records-launch.txt"
capture records 0.25 "Gallery Room" "Workshop Room"

#!/usr/bin/env bash
# Build the macOS installer from this repository:
#   wheel → embedded (base64, with its sha256) at the end of "Install dmriplat.command"
#   → dist/dmriplat-VERSION-macOS.zip (installer, uninstaller, READ ME).
# Usage: installer/macos/build.sh            (version from pyproject.toml)
# Runs on macOS or Linux; needs python3 with pip, and zip.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PYTHON:-python3}"
V="$("$PY" -c "import re,sys; print(re.search(r'^version = \"(.+)\"', open(sys.argv[1]).read(), re.M).group(1))" "$ROOT/pyproject.toml")"
OUT="$HERE/dist"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT"
"$PY" -m pip wheel --no-deps -q -w "$TMP" "$ROOT"
WHL="$(ls "$TMP"/dmriplat-"$V"-py3-none-any.whl)"
D="$TMP/dmriplat-$V-macOS"
mkdir -p "$D"
sed "s/^VERSION=\".*\"/VERSION=\"$V\"/" "$HERE/installer_template.command" > "$TMP/head.command"
"$PY" - "$WHL" "$TMP/head.command" "$D/Install dmriplat.command" <<'PY'
import base64, hashlib, sys
w = open(sys.argv[1], "rb").read()
head = open(sys.argv[2], "rb").read()
b = base64.b64encode(w)
lines = b"\n".join(b[i:i + 76] for i in range(0, len(b), 76))
open(sys.argv[3], "wb").write(head + b"\n__DMRIPLAT_WHEEL_BASE64__\n" + hashlib.sha256(w).hexdigest().encode()
                              + b"\n" + lines + b"\n")
PY
cp "$HERE/Uninstall dmriplat.command" "$D/"
sed "s/dmriplat [0-9][0-9.]* for macOS/dmriplat $V for macOS/" "$HERE/READ ME FIRST.txt" > "$D/READ ME FIRST.txt"
chmod +x "$D/Install dmriplat.command" "$D/Uninstall dmriplat.command"
ZIP="$OUT/dmriplat-$V-macOS.zip"
rm -f "$ZIP"
(cd "$TMP" && zip -q -r -X "$ZIP" "dmriplat-$V-macOS")
cp "$WHL" "$OUT/"
echo "built $ZIP and $(basename "$WHL")"

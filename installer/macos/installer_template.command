#!/bin/bash
# dmriplat 0.12.0 — one-file installer for macOS (Apple Silicon and Intel), for academic,
# non-commercial research use.
#
# Double-click this file (first time: right-click → Open, because it is not from the App Store),
# or run it in Terminal:   bash "Install dmriplat.command"
#
# It installs into your user account only (no administrator password):
#   ~/.dmriplat/venv              private Python environment with dmriplat and its dependencies
#   ~/.dmriplat/models            atlases, templates, TractSeg network, viewer (downloaded once)
#   ~/Applications/dmriplat.app   double-click to open the GUI in your browser
#   ~/dmriplat_workspace          your subjects, jobs and logs (kept by updates and uninstall)
# Running it again updates an existing installation. The dmriplat package itself is embedded
# at the end of this file, so this one file is all you need (plus internet during install).
#
# Options (Terminal):  --with-3d                  also install the 3D figure tools (dmri-view, ~300 MB)
#                      --no-gpu                   do not install PyTorch (GPU acceleration on Apple Silicon)
#                      --python /path/to/python3  use this Python (3.11 or newer)
#                      --weights /path/to/best_weights_ep220.npz   TractSeg weights already downloaded

set -u
SELF="$0"
HERE="$(cd "$(dirname "$0")" && pwd)"
VERSION="0.22.0"
ROOT="$HOME/.dmriplat"
VENV="$ROOT/venv"
APP="$HOME/Applications/dmriplat.app"
WORKSPACE="$HOME/dmriplat_workspace"
LOG="$ROOT/install.log"
WITH3D=0
GPU=1
PY=""
WEIGHTS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --with-3d) WITH3D=1 ;;
    --no-gpu) GPU=0 ;;
    --python) shift; PY="$1" ;;
    --weights) shift; WEIGHTS="$1" ;;
    *) echo "unknown option $1" ;;
  esac
  shift
done

mkdir -p "$ROOT" "$WORKSPACE"
: > "$LOG"
say()  { printf "\n\033[1m%s\033[0m\n" "$*"; echo "== $*" >> "$LOG"; }
warn() { printf "\033[33m%s\033[0m\n" "$*"; echo "WARNING: $*" >> "$LOG"; }
fail() { printf "\n\033[31mInstallation stopped: %s\033[0m\nDetails: %s\n" "$*" "$LOG"; echo "FAILED: $*" >> "$LOG"
         read -r -t 600 -p "Press Return to close." _ ; exit 1; }
IS_MAC=0; [ "$(uname)" = "Darwin" ] && IS_MAC=1
[ "${DMRIPLAT_FORCE_APP:-0}" = 1 ] && IS_MAC=1   # (testing on Linux)

echo "dmriplat $VERSION installer — $(date)"

# ---------------------------------------------------------------- 1. a Python ≥ 3.11
# A dmriplat server that is still running keeps serving the old version: stop it first
# (only if no job is running; a running job is never cancelled by the installer).
if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:8765/api/status"; then
  RESP="$(curl -s --max-time 5 -X POST -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8765/api/shutdown || true)"
  case "$RESP" in
    *'"stopped": true'*) echo "Stopped the running dmriplat app (it is reopened at the end)."; sleep 2 ;;
    *) fail "dmriplat is running a job. Let it finish (or cancel it in the Jobs tab), then run the installer again." ;;
  esac
fi

say "1/6  Looking for Python 3.11 or newer"
# prints "<rank> <path>": 3.11–3.13 preferred (ONNX Runtime has Mac wheels for them), newer allowed
py_rank() {
  "$1" -c 'import sys, venv
v = sys.version_info[:2]
if v < (3, 11): sys.exit(1)
print((2 if v <= (3, 13) else 1) * 100 + v[1])' 2>/dev/null
}
if [ -n "$PY" ]; then
  py_rank "$PY" >/dev/null || fail "$PY is not Python 3.11 or newer"
else
  CANDS="$(command -v python3 2>/dev/null)"
  command -v conda >/dev/null 2>&1 && CANDS="$CANDS
$(conda info --base 2>/dev/null)/bin/python3"
  for v in 3.13 3.12 3.11 3.14; do CANDS="$CANDS
/Library/Frameworks/Python.framework/Versions/$v/bin/python3
/opt/homebrew/bin/python$v
/usr/local/bin/python$v"; done
  CANDS="$CANDS
/opt/homebrew/bin/python3
/usr/local/bin/python3
$HOME/miniconda3/bin/python3
$HOME/anaconda3/bin/python3
$HOME/miniforge3/bin/python3
/opt/anaconda3/bin/python3
/opt/miniconda3/bin/python3
/opt/homebrew/Caskroom/miniforge/base/bin/python3"
  BEST=0
  while IFS= read -r c; do
    [ -n "$c" ] && [ -x "$c" ] || continue
    r="$(py_rank "$c")" || continue
    if [ "$r" -gt "$BEST" ]; then BEST="$r"; PY="$c"; fi
  done <<EOF
$CANDS
EOF
fi
if [ -z "$PY" ]; then
  echo
  echo "No Python 3.11+ found. Install one, then run this installer again:"
  echo "  • https://www.python.org/downloads/macos/  (the 'macOS 64-bit universal2 installer'), or"
  echo "  • Homebrew:  brew install python@3.12"
  [ "$IS_MAC" = 1 ] && open "https://www.python.org/downloads/macos/" 2>/dev/null
  fail "Python 3.11 or newer is required"
fi
echo "using $PY ($("$PY" -c 'import sys; print(sys.version.split()[0])'))"

# ---------------------------------------------------------------- 2. private environment
say "2/6  Creating the private Python environment ($VENV)"
if [ -x "$VENV/bin/python" ] && py_rank "$VENV/bin/python" >/dev/null; then
  echo "existing environment found: updating it"
else
  rm -rf "$VENV"
  "$PY" -m venv "$VENV" >> "$LOG" 2>&1 || fail "could not create the environment"
fi
"$VENV/bin/python" -m pip install --upgrade pip >> "$LOG" 2>&1 || fail "pip could not be updated (are you online?)"

# ---------------------------------------------------------------- 3. dmriplat (embedded below)
say "3/6  Installing dmriplat and its dependencies (numpy, scipy, nibabel, matplotlib, ONNX Runtime) — a few minutes"
TMPD="$(mktemp -d)"
WHEEL="$TMPD/dmriplat-$VERSION-py3-none-any.whl"
"$VENV/bin/python" - "$SELF" "$WHEEL" <<'PYX' || fail "the embedded package could not be extracted (was this file modified?)"
import base64, hashlib, sys
data = open(sys.argv[1], "rb").read()
marker = b"\n__DMRIPLAT_WHEEL_BASE64__\n"
i = data.rindex(marker)
lines = data[i + len(marker):].split(b"\n")
expected = lines[0].decode().strip()               # first payload line: sha256 of the wheel
wheel = base64.b64decode(b"".join(lines[1:]))
if hashlib.sha256(wheel).hexdigest() != expected:
    sys.exit("checksum mismatch")
open(sys.argv[2], "wb").write(wheel)
PYX
EXTRAS="tractseg"
[ "$WITH3D" = 1 ] && EXTRAS="$EXTRAS,viz3d"
# GPU (Metal) acceleration needs PyTorch, which supports the Apple GPU on Apple Silicon Macs
if [ "$GPU" = 1 ] && [ "$(uname -m)" = "arm64" ]; then EXTRAS="$EXTRAS,gpu"; echo "Apple Silicon: including PyTorch for GPU acceleration (about 200 MB)"; fi
"$VENV/bin/python" -m pip install --upgrade --force-reinstall --no-deps "$WHEEL" >> "$LOG" 2>&1 || fail "dmriplat could not be installed"
if ! "$VENV/bin/python" -m pip install "${WHEEL}[$EXTRAS]" >> "$LOG" 2>&1; then
  case "$EXTRAS" in *gpu*)
    warn "PyTorch could not be installed with this Python: dmriplat will use the CPU only"
    EXTRAS="$(echo "$EXTRAS" | sed 's/,gpu//')" ;;
  esac
  if ! "$VENV/bin/python" -m pip install "${WHEEL}[$EXTRAS]" >> "$LOG" 2>&1; then
    warn "the optional parts ($EXTRAS) could not be installed with this Python; installing the core only"
    warn "(TractSeg needs ONNX Runtime: use Python 3.11–3.13 with --python to get it)"
    "$VENV/bin/python" -m pip install "$WHEEL" >> "$LOG" 2>&1 || fail "the dependencies could not be installed (are you online?)"
  fi
fi
rm -rf "$TMPD"
"$VENV/bin/python" -c "import dmriplat; print('dmriplat', dmriplat.__version__)" || fail "dmriplat does not import"

# ---------------------------------------------------------------- 4. models
say "4/6  Downloading models and atlases (about 450 MB, once)"
export DMRIPLAT_MODELS="$ROOT/models"
if [ -z "$WEIGHTS" ]; then
  for f in "$HERE/best_weights_ep220.npz" "$HOME/Downloads/best_weights_ep220.npz"; do
    [ -f "$f" ] && { WEIGHTS="$f"; break; }
  done
fi
if "$VENV/bin/python" -c "import onnxruntime" >/dev/null 2>&1; then
  if [ -n "$WEIGHTS" ]; then
    echo "TractSeg weights: $WEIGHTS"
    "$VENV/bin/dmri-models" install tractseg --from "$WEIGHTS" 2>&1 | tee -a "$LOG" | tail -1
  else
    echo "TractSeg weights: downloading from zenodo.org (148 MB)"
    "$VENV/bin/dmri-models" install tractseg 2>&1 | tee -a "$LOG" | tail -1
  fi
fi
"$VENV/bin/dmri-models" install all 2>&1 | tee -a "$LOG" | grep -E "installed in|warning|error" | tail -6
echo "(anything not installed now can be installed later from the GUI's Models tab)"
# optional fast registration (Greedy, Apache-2.0: T1 to diffusion alignment; prebuilt for Apple Silicon and Intel)
if "$VENV/bin/python" -m pip install "picsl_greedy>=1.4" >> "$LOG" 2>&1; then
  echo "  fast registration (Greedy) installed"
else
  warn "Greedy could not be installed (optional; dmriplat uses its own, slower registration)"
fi
# optional T1 parcellation without FreeSurfer (BrainChop, MIT; prebuilt for macOS 14+ Apple Silicon)
if "$VENV/bin/python" -m pip install "brainchop>=1.1" >> "$LOG" 2>&1; then
  echo "  T1 parcellation (BrainChop) installed: the dk-t1 connectome atlas is available"
else
  warn "BrainChop could not be installed (optional; needed only for the dk-t1 atlas)"
fi
# optional fast kernels: compiled only when the Rust compiler is already installed
if command -v cargo >/dev/null 2>&1 || [ -x "$HOME/.cargo/bin/cargo" ]; then
  echo "Rust found: compiling the fast tractography/AutoTrack kernels (about a minute)"
  PATH="$HOME/.cargo/bin:$PATH" "$VENV/bin/dmri-models" install kernels >> "$LOG" 2>&1 \
    && echo "  fast kernels installed" || warn "the fast kernels could not be compiled (optional; dmriplat uses its NumPy code)"
else
  echo "(optional: install Rust from https://rustup.rs and run 'dmri-models install kernels' for 5–10x faster tractography)"
fi

# ---------------------------------------------------------------- 5. app + command-line access
say "5/6  Creating the dmriplat app and command-line access"
if [ "$IS_MAC" = 1 ]; then
  rm -rf "$APP"
  mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
  cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>dmriplat</string>
  <key>CFBundleDisplayName</key><string>dmriplat</string>
  <key>CFBundleIdentifier</key><string>org.dmriplat.gui</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>dmriplat</string>
  <key>CFBundleIconFile</key><string>dmriplat</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
  cat > "$APP/Contents/MacOS/dmriplat" <<LAUNCH
#!/bin/bash
# Starts the dmriplat server (if it is not already running), opens the GUI, and stays running as
# long as the server does. The app must not exit before the server: when an app's program ends,
# macOS stops every process the app started (it sent SIGTERM to the server 2 s after the 0.22.0
# and 0.22.1 launchers exited, whatever their nohup or session). So the dmriplat app is "open"
# (Dock) while the server runs; the GUI's Quit button stops both.
export DMRIPLAT_MODELS="$ROOT/models"
export PYTHONUNBUFFERED=1
URL="http://127.0.0.1:8765/"
mkdir -p "$WORKSPACE"
if curl -s -o /dev/null --max-time 2 "\${URL}api/status"; then
  open "\$URL"            # already running (started by an earlier launch): just show it
  exit 0
fi
"$VENV/bin/dmri-gui" --workspace "$WORKSPACE" --port 8765 >> "$WORKSPACE/gui.log" 2>&1 &
SERVER=\$!
trap 'kill -TERM \$SERVER 2>/dev/null; wait \$SERVER' TERM INT HUP
for i in \$(seq 1 60); do
  curl -s -o /dev/null --max-time 1 "\${URL}api/status" && break
  kill -0 \$SERVER 2>/dev/null || break
  sleep 0.5
done
if curl -s -o /dev/null --max-time 2 "\${URL}api/status"; then
  open "\$URL"
  wait \$SERVER          # keep the app alive while the server runs
else
  osascript -e 'display alert "dmriplat could not start" message "See ~/dmriplat_workspace/gui.log (is port 8765 used by another program?)"'
  kill \$SERVER 2>/dev/null
fi
LAUNCH
  chmod +x "$APP/Contents/MacOS/dmriplat"
  # icon: drawn with matplotlib, converted with macOS's own sips/iconutil (skipped if anything fails)
  ICONTMP="$(mktemp -d)"
  "$VENV/bin/python" - "$ICONTMP/icon.png" >> "$LOG" 2>&1 <<'PYICON' && {
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig = plt.figure(figsize=(10.24, 10.24), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.axis("off")
ax.add_patch(FancyBboxPatch((-0.92, -0.92), 1.84, 1.84, boxstyle="round,pad=0,rounding_size=0.36", color="#14181f"))
rng = np.random.default_rng(3)
for k in range(46):  # stylised fibre bundles in direction colours
    a = rng.uniform(0, np.pi); t = np.linspace(-1, 1, 80)
    x = 0.62 * t * np.cos(a) + 0.12 * np.sin(3 * t + k); y = 0.62 * t * np.sin(a) + 0.12 * np.cos(2 * t + k)
    ax.plot(x, y, lw=7, alpha=0.85, solid_capstyle="round",
            color=(abs(np.cos(a)), abs(np.sin(a)), 0.55 + 0.45 * rng.random()))
fig.savefig(sys.argv[1], transparent=True)
PYICON
    mkdir -p "$ICONTMP/dmriplat.iconset"
    for s in 16 32 128 256 512; do
      sips -z $s $s "$ICONTMP/icon.png" --out "$ICONTMP/dmriplat.iconset/icon_${s}x${s}.png" >/dev/null 2>&1
      d=$((s * 2)); sips -z $d $d "$ICONTMP/icon.png" --out "$ICONTMP/dmriplat.iconset/icon_${s}x${s}@2x.png" >/dev/null 2>&1
    done
    iconutil -c icns "$ICONTMP/dmriplat.iconset" -o "$APP/Contents/Resources/dmriplat.icns" >/dev/null 2>&1 || true
  }
  rm -rf "$ICONTMP"
  touch "$APP"
  echo "app: $APP"
fi
# command-line tools on the PATH (zsh is the macOS default shell)
LINE='export PATH="$HOME/.dmriplat/venv/bin:$PATH"'
for rc in "$HOME/.zprofile" "$HOME/.bash_profile"; do
  if [ -f "$rc" ] || [ "$rc" = "$HOME/.zprofile" ]; then
    grep -qF "$LINE" "$rc" 2>/dev/null || { echo ""; echo "# dmriplat command-line tools"; echo "$LINE"; } >> "$rc"
  fi
done
echo "command-line tools (dmri-preproc, dmri-micro, dmri-gui, …) are on your PATH in new Terminal windows"

# ---------------------------------------------------------------- 6. check and start
say "6/6  Checking the installation"
"$VENV/bin/dmri-models" status 2>&1 | tee -a "$LOG"
"$VENV/bin/python" - <<'PYCHK' 2>&1 | tee -a "$LOG"
import numpy as np, scipy, nibabel, matplotlib
from dmriplat.models.dti import fit_tensor
b = np.r_[0, np.full(6, 1000.0)]
g = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.7071, 0.7071, 0], [0.7071, 0, 0.7071], [0, 0.7071, 0.7071]])
s = np.exp(-b * 0.7e-3)[None, None, None] * 1000
fit = fit_tensor(s, b, g, np.ones((1, 1, 1), bool), max_b=None)
assert abs(float(fit.md[0, 0, 0]) - 0.7e-3) < 1e-8
try:
    import onnxruntime
    ort = onnxruntime.__version__
except ImportError:
    ort = "not installed (TractSeg unavailable)"
from dmriplat import accel
print("self-test passed: numpy", np.__version__, "| scipy", scipy.__version__, "| onnxruntime", ort)
print("compute device for the heavy steps:", accel.describe())
PYCHK
if "$VENV/bin/python" -c "from dmriplat import accel; raise SystemExit(0 if accel.gpu_enabled() else 1)" 2>/dev/null; then
  echo "GPU self-test (each GPU step on small test data, compared with the CPU):" | tee -a "$LOG"
  if ! "$VENV/bin/python" -m dmriplat.gpu_selftest 2>&1 | tee -a "$LOG"; then
    warn "a GPU step failed its self-test; the pipeline will run that step on the CPU (slower, same results). Please report the lines above."
  fi
fi
echo
echo "Installed. Open dmriplat from your Applications folder (~/Applications/dmriplat.app),"
echo "or run 'dmri-gui --open' in a new Terminal window. Your data and results go to ~/dmriplat_workspace."
echo "Use the Quit button in the GUI to stop it. To uninstall, run 'Uninstall dmriplat.command'."
[ "$(uname)" = "Darwin" ] && [ -d "$APP" ] && open "$APP"
read -r -t 600 -p "Press Return to close this window." _ || true
exit 0
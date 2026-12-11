#!/bin/bash
# Removes dmriplat from this Mac. Your workspace (~/dmriplat_workspace: subjects, results, logs)
# is never deleted by this script.
ROOT="$HOME/.dmriplat"
echo "This removes the dmriplat app, its Python environment and command-line tools."
read -r -p "Continue? [y/N] " a
case "$a" in y|Y|yes) ;; *) echo "Nothing removed."; exit 0 ;; esac
# stop a running GUI (refuses while a job runs: answer below)
code=$(curl -s -o /dev/null -w "%{http_code}" -X POST -H "Content-Type: application/json" -d '{}' http://127.0.0.1:8765/api/shutdown 2>/dev/null)
if [ "$code" = "409" ]; then
  read -r -p "A processing job is running. Cancel it and continue? [y/N] " b
  case "$b" in y|Y|yes) curl -s -o /dev/null -X POST -H "Content-Type: application/json" -d '{"force": true}' http://127.0.0.1:8765/api/shutdown ;;
                *) echo "Nothing removed."; exit 0 ;; esac
fi
rm -rf "$HOME/Applications/dmriplat.app" "$ROOT/venv" "$ROOT/install.log"
for rc in "$HOME/.zprofile" "$HOME/.bash_profile"; do
  [ -f "$rc" ] && sed -i '' -e '/# dmriplat command-line tools/d' -e '/\.dmriplat\/venv\/bin/d' "$rc" 2>/dev/null
done
read -r -p "Also remove the downloaded models and atlases (~/.dmriplat/models, ~600 MB)? [y/N] " c
case "$c" in y|Y|yes) rm -rf "$ROOT" ;; esac
echo "dmriplat removed. Your workspace ~/dmriplat_workspace was kept."
read -r -t 120 -p "Press Return to close." _ || true

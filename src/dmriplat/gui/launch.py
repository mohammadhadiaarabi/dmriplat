"""What the dmriplat desktop icon runs (Windows installer; works anywhere).

If the app's server is already running, open it in the browser. Otherwise start it in the
background (hidden, independent of this launcher, its messages appended to gui.log in the
workspace), wait until it answers, then open the browser. If it does not start, say so in a
message box with the log's location, since the icon has no console to print to.

    pythonw -m dmriplat.gui.launch [--port 8765] [--workspace DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path


def status(port: int, timeout: float = 1.0) -> dict | None:
    """The running server's /api/status, or None if nothing answers on this port."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def _console_python() -> str:
    """python.exe next to pythonw.exe: the server and its jobs need real output streams for
    their logs; NO_WINDOW keeps them hidden."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return sys.executable


def _message(text: str) -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, "dmriplat", 0x10)
            return
        except Exception:
            pass
    print(text, file=sys.stderr)


def start(workspace: Path, port: int) -> subprocess.Popen:
    from .._subproc import NO_WINDOW
    workspace.mkdir(parents=True, exist_ok=True)
    log = open(workspace / "gui.log", "a", encoding="utf-8", buffering=1)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    flags = dict(NO_WINDOW)
    if sys.platform == "win32":   # keep running after the launcher exits, outside its console group
        flags["creationflags"] = flags.get("creationflags", 0) | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        flags["start_new_session"] = True
    return subprocess.Popen([_console_python(), "-m", "dmriplat.gui.server", "--workspace", str(workspace),
                             "--port", str(port)], stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, cwd=str(Path.home()), env=env, close_fds=True, **flags)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dmriplat", description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--workspace", default=str(Path.home() / "dmriplat_workspace"))
    p.add_argument("--no-browser", action="store_true", help="start the server only")
    a = p.parse_args(argv)
    url = f"http://127.0.0.1:{a.port}/"
    if status(a.port) is None:
        proc = start(Path(a.workspace), a.port)
        for _ in range(120):            # first start after installing can take a while (imports)
            time.sleep(0.5)
            if status(a.port) is not None:
                break
            if proc.poll() is not None:
                break
        else:
            proc = None
        if status(a.port) is None:
            _message(f"dmriplat did not start.\n\nIts messages are in:\n{Path(a.workspace) / 'gui.log'}\n\n"
                     f"Another program may be using port {a.port}.")
            return 1
    if not a.no_browser:
        webbrowser.open(url)
    return 0


if __name__ == "__main__":
    sys.exit(main())

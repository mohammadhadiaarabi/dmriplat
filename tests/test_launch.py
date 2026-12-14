import socket
import subprocess
import sys
import time

from dmriplat.gui import launch


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_status_when_nothing_listens():
    assert launch.status(_free_port(), timeout=0.5) is None


def test_launch_starts_once_and_reopens(tmp_path):
    port = _free_port()
    try:
        assert launch.main(["--port", str(port), "--workspace", str(tmp_path), "--no-browser"]) == 0
        st = launch.status(port)
        assert st and st["version"]
        # a second click finds the running app and starts nothing new
        assert launch.main(["--port", str(port), "--workspace", str(tmp_path), "--no-browser"]) == 0
        assert "GUI on" in (tmp_path / "gui.log").read_text(encoding="utf-8")
        assert (tmp_path / "gui.log").read_text(encoding="utf-8").count("GUI on") == 1
    finally:
        import json
        import urllib.request
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/shutdown", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=5).read()
        except Exception:
            pass
        time.sleep(1)

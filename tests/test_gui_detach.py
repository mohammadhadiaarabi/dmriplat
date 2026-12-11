import json
import os
import signal
import socket
import sys
import time
import urllib.request

import pytest

from dmriplat.gui.server import main


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.mark.skipif(os.name != "posix", reason="sessions are POSIX")
def test_detached_server_runs_in_its_own_session_and_logs(tmp_path):
    port, log = _free_port(), tmp_path / "gui.log"
    assert main(["--workspace", str(tmp_path / "ws"), "--port", str(port), "--detach", "--log", str(log)]) == 0
    st = None
    for _ in range(60):
        try:
            st = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=1))
            break
        except OSError:
            time.sleep(0.25)
    assert st is not None and "version" in st
    pid = int(log.read_text().split("pid ")[1].split(")")[0])
    try:
        assert os.getsid(pid) == pid != os.getsid(0)          # its own session, not ours
    finally:
        os.kill(pid, signal.SIGTERM)
    for _ in range(40):
        if "dmriplat GUI stopped" in log.read_text():
            break
        time.sleep(0.25)
    text = log.read_text()
    assert "received signal SIGTERM" in text and "dmriplat GUI stopped" in text

"""Log helpers shared by the command-line workflows."""

from __future__ import annotations

import time


def stamped(log):
    """Wrap a log function so every stage line ("── …") ends with the wall-clock time, e.g.
    "── Eddy currents and motion  [14:02:31]": a stopped run's log then shows how long each
    stage took. The GUI's stage parser ignores the time."""
    def out(m):
        s = str(m)
        if s.lstrip().startswith("──"):
            s = f"{s}  [{time.strftime('%H:%M:%S')}]"
        log(s)
    return out

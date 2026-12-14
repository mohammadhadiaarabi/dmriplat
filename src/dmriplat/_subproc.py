"""Options for programs dmriplat starts in the background.

On Windows a console program (python.exe, pip) started from an app without a console opens its
own black console window, which then stays on screen for the whole job. CREATE_NO_WINDOW keeps
it hidden; its output still goes to the log file it is given. Elsewhere this is empty.
"""

import subprocess
import sys

NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}

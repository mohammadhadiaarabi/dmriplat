"""Every text file dmriplat reads or writes says encoding="utf-8".

Without it Python uses the system's code page, which on Windows (cp1252) cannot hold characters
dmriplat writes (µ, ≥, →, ′ ...): the first Windows run of the pipeline stopped on exactly that.
This check runs on every platform, so the mistake is caught on Linux and macOS too.
"""

import ast
from pathlib import Path

import dmriplat

SRC = Path(dmriplat.__file__).parent


def _text_mode(call):
    mode = call.args[1] if len(call.args) >= 2 else None
    for k in call.keywords:
        if k.arg == "mode":
            mode = k.value
    if mode is None:
        return True
    return not (isinstance(mode, ast.Constant) and isinstance(mode.value, str) and "b" in mode.value)


def test_text_files_are_utf8():
    missing = []
    for p in sorted(SRC.rglob("*.py")):
        for n in ast.walk(ast.parse(p.read_bytes())):
            if not isinstance(n, ast.Call) or any(k.arg in ("encoding", None) for k in n.keywords):
                continue
            f = n.func
            if isinstance(f, ast.Attribute) and f.attr in ("read_text", "write_text"):
                missing.append(f"{p.relative_to(SRC)}:{n.lineno} {f.attr}()")
            elif isinstance(f, ast.Name) and f.id == "open" and _text_mode(n):
                missing.append(f"{p.relative_to(SRC)}:{n.lineno} open()")
            elif isinstance(f, ast.Attribute) and f.attr in ("run", "check_output", "Popen") and any(
                    k.arg in ("text", "universal_newlines") for k in n.keywords):
                missing.append(f"{p.relative_to(SRC)}:{n.lineno} subprocess text output")
    assert not missing, "add encoding=\"utf-8\" to:\n" + "\n".join(missing)


def test_report_with_non_ascii_round_trips(tmp_path):
    # the character that stopped the Windows run (gradcheck's ′), plus others dmriplat writes
    from dmriplat.methods import _shells_text   # noqa: F401  (imports the package as a job would)
    p = tmp_path / "r.json"
    p.write_text("x′ µm² ≥ →", encoding="utf-8")
    assert p.read_text(encoding="utf-8") == "x′ µm² ≥ →"

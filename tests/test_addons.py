import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from dmriplat import addons as A


@pytest.fixture
def box(tmp_path, monkeypatch):
    monkeypatch.setenv("DMRIPLAT_ADDONS", str(tmp_path / "addons"))
    yield tmp_path
    monkeypatch.setenv("DMRIPLAT_ADDONS", str(tmp_path / "none"))
    A.register()


def _addon(d: Path, name="tool", code="", command=None, extra="", outputs='[[module.output]]\ntype = "map"\nname = "M"\nfile = "m.nii.gz"\n'):
    d = d / name
    d.mkdir(parents=True)
    (d / "run.py").write_text(code, encoding="utf-8")
    cmd = command or ["{python}", "{addon}/run.py", "{fa}", "{out}"]
    (d / A.FILE).write_text(f'[addon]\nname = "{name}"\ntitle = "Tool"\nversion = "2"\nlicence = "MIT"\ncitation = "Doe 2026"\n{extra}\n[[module]]\n'
                            f'name = "go"\nneeds = ["fa"]\ncommand = {json.dumps(cmd)}\n{outputs}', encoding="utf-8")
    return d


class Ctx:
    def __init__(self, out):
        self.out, self.steps, self.lines = Path(out), {}, []
        (self.out / "TENSOR").mkdir(parents=True)
        self.art = {"fa": str(self.out / "TENSOR" / "s_FA.nii.gz")}
        nib.save(nib.Nifti1Image(np.random.default_rng(0).random((5, 6, 7), np.float32), np.eye(4)), self.art["fa"])

    def log(self, m):
        self.lines.append(m)


COPY = "import shutil, sys\nprint('hello')\nshutil.copy(sys.argv[1], sys.argv[2] + '/m.nii.gz')\n"


def test_nothing_runs_before_it_is_allowed_or_after_it_changed(box):
    a = A.add(_addon(box, code=COPY))
    ctx = Ctx(box / "scan 1")
    assert a["state"] == "ask"
    with pytest.raises(A.AddonError, match="not allowed"):
        A.run(a, a["modules"][0], ctx)
    with pytest.raises(A.AddonError, match="has changed since"):
        A.allow("tool", "another fingerprint")
    a = A.allow("tool", a["fingerprint"])
    assert a["state"] == "ready"
    A.run(a, a["modules"][0], ctx)
    r = A.results(ctx.out)
    assert len(r) == 1 and Path(r[0]["outputs"][0]["path"]).exists() and any("hello" in x for x in ctx.lines)
    with open(A.home() / "tool" / "run.py", "a") as f:
        f.write("# changed\n")
    assert A.status(A.home() / "tool")["state"] == "changed"
    with pytest.raises(A.AddonError, match="not allowed"):
        A.run(a, a["modules"][0], ctx)
    assert A.forbid("tool")["state"] == "ask"


def test_replacing_asks_again_and_keeps_the_old_one(box):
    d = _addon(box, code=COPY)
    A.allow("tool", A.add(d)["fingerprint"])
    with pytest.raises(A.AddonError, match="already an add-on"):
        A.add(d)
    assert A.add(d, replace=True)["state"] == "ask"
    assert len(list((A.home() / "_old").iterdir())) == 1 and [a["name"] for a in A.list_addons()] == ["tool"]


@pytest.mark.parametrize("change,msg", [
    (('name = "tool"', 'name = "../x"'), "small letters"),
    (('file = "m.nii.gz"', 'file = "../m.nii.gz"'), "inside the output folder"),
    (('file = "m.nii.gz"', 'file = "C:/m.nii.gz"'), "inside the output folder"),
    (('type = "map"', 'type = "movie"'), "output type"),
    (('file = "m.nii.gz"', 'file = "m.png"'), "must end in"),
    (('needs = ["fa"]', 'needs = ["fat"]'), "unknown input"),
    (('"{fa}"', '"{t1}"'), "not in needs"),
    (('command = [', 'command = "rm -rf" #['), "needs 'command'"),
    (('[[module]]', '[environment]\npip = ["--index-url=x"]\n[[module]]'), "package names"),
])
def test_wrong_descriptions_are_explained(box, change, msg):
    d = _addon(box)
    t = (d / A.FILE).read_text()
    assert change[0] in t
    (d / A.FILE).write_text(t.replace(*change))
    with pytest.raises(A.AddonError, match=msg):
        A.read(d)


@pytest.mark.parametrize("url", ["http://github.com/a/b", "https://example.org/a/b", "https://github.com/a", "https://github.com/a/../b", "file:///etc"])
def test_only_github_addresses(box, url):
    with pytest.raises(A.AddonError, match="github.com/owner"):
        A.add(url)


def test_words_never_go_through_a_shell(box):
    code = "import sys, shutil, json\nshutil.copy(sys.argv[1], sys.argv[2] + '/m.nii.gz')\nopen(sys.argv[2] + '/a.json', 'w').write(json.dumps(sys.argv[3:]))\n"
    d = _addon(box, code=code, command=["{python}", "{addon}/run.py", "{fa}", "{out}", "$(whoami); touch x", "{word}", "{flag}"],
               outputs='[module.params.word]\ndefault = "a b"\n[module.params.flag]\ndefault = true\n[[module.output]]\ntype = "map"\nfile = "m.nii.gz"\n')
    a = A.allow("tool", A.add(d)["fingerprint"])
    ctx = Ctx(box / "s")
    A.run(a, a["modules"][0], ctx, word="x; {out}", flag=False)
    out = ctx.out / "ADDONS/tool/go"
    assert json.loads((out / "a.json").read_text()) == ["$(whoami); touch x", "x; {out}", "false"] and not (out / "x").exists()


@pytest.mark.parametrize("code,msg", [("import sys\nprint('no licence file')\nsys.exit(3)", "code 3(.|\n)*no licence file"), ("", "did not make 'm.nii.gz'"),
                                      ("import sys\nopen(sys.argv[2] + '/m.nii.gz', 'w').write('x')", "not a readable NIfTI")])
def test_failures_are_told(box, code, msg):
    a = A.allow("tool", A.add(_addon(box, code=code))["fingerprint"])
    ctx = Ctx(box / "s")
    with pytest.raises(A.AddonError, match=msg):
        A.run(a, a["modules"][0], ctx)
    assert not A.results(ctx.out)


def test_missing_program_and_input(box):
    a = A.allow("tool", A.add(_addon(box, command=["no-such-program-xyz", "{fa}"]))["fingerprint"])
    assert a["missing_programs"] == ["no-such-program-xyz"]
    ctx = Ctx(box / "s")
    with pytest.raises(A.AddonError, match="not on this computer"):
        A.run(a, a["modules"][0], ctx)
    ctx.art = {}
    with pytest.raises(A.AddonError, match="needs FA map"):
        A.run(a, a["modules"][0], ctx)


def test_broken_addon_does_not_stop_dmriplat(box):
    (A.home() / "bad").mkdir(parents=True)
    (A.home() / "bad" / A.FILE).write_text("this is not toml")
    A.allow("tool", A.add(_addon(box, code=COPY))["fingerprint"])
    A.register()
    from dmriplat.workflow import REGISTRY, schema
    assert {a["name"]: a["state"] for a in A.list_addons()} == {"bad": "broken", "tool": "ready"}
    assert "addon.tool.go" in REGISTRY and any(m["name"] == "addon.tool.go" and m["role"] == "add-on" for m in schema())
    A.forbid("tool")
    A.register()
    assert "addon.tool.go" not in REGISTRY


def test_example_works_and_reaches_viewer_methods_and_export(box):
    d = A.new("my-example", box)
    a = A.allow("my-example", A.add(d)["fingerprint"])
    A.register()
    from dmriplat import export
    from dmriplat.gui.server import results
    from dmriplat.workflow import plan
    steps = plan({"name": "x", "steps": [{"module": "addon.my-example.smooth", "params": {"width": 5}}]}, {"dwi": "d.nii.gz"})
    assert [m.name for m, _ in steps] == ["import", "finalize", "tensor", "addon.my-example.smooth"] and steps[-1][1] == {"width": 5}
    with pytest.raises(ValueError, match="not in"):
        plan({"name": "x", "steps": [{"module": "addon.my-example.smooth", "params": {"width": 4}}]}, {"dwi": "d.nii.gz"})
    ctx = Ctx(box / "scan")
    ctx.art["mask"] = str(ctx.out / "TENSOR/s_mask.nii.gz")
    nib.save(nib.Nifti1Image(np.ones((5, 6, 7), np.uint8), np.eye(4)), ctx.art["mask"])
    A.run(a, a["modules"][0], ctx, width=3)
    (ctx.out / "pipeline.json").write_text(json.dumps({"steps": {}}))
    assert "Smoothed FA (Example: smoothed FA)" in results(ctx.out)["volumes"]
    assert export.scan_maps(ctx.out)["my-example-fa-smooth"].exists() and "my-example-fa-smooth" not in export.scan_maps(ctx.out, addons=False)
    w = export.export_tables([{"scan": "s1", "participant": "01", "session": "", "out": str(ctx.out)}], [], box / "exp")
    assert w["addon_my-example-averages.csv"] == 2
    assert (box / "exp/tables/addon_my-example-averages.csv").read_text(encoding="utf-8-sig").splitlines()[0] == "scan,participant,session,map,mean"
    from dmriplat.methods import methods_sections
    text = json.dumps(methods_sections(ctx.out, {"steps": {}}))
    assert "Additional programs" in text and "ADD THE REFERENCE" in text


@pytest.mark.skipif(sys.platform == "win32", reason="links need extra rights on Windows")
def test_links_are_refused(box):
    d = _addon(box)
    (d / "secret").symlink_to("/etc/hosts")
    with pytest.raises(A.AddonError, match="links are not allowed"):
        A.add(d)


def test_from_github(box, monkeypatch):
    import io
    import zipfile
    raw = io.BytesIO()
    d = _addon(box, code=COPY)
    with zipfile.ZipFile(raw, "w") as z:
        for f in d.iterdir():
            z.write(f, f"repo-main/sub/dmriplat-addon/{f.name}")
        z.writestr("repo-main/README.md", "x")
        z.comment = b"0123456789abcdef0123456789abcdef01234567"
    seen = []

    def fake(req, timeout=0):
        seen.append(req.full_url)
        return io.BytesIO(raw.getvalue())
    monkeypatch.setattr(A.urllib.request, "urlopen", fake)
    with pytest.raises(A.AddonError, match="there is no addon.toml"):
        A.add("https://github.com/owner/repo")
    a = A.add("https://github.com/owner/repo/tree/main/sub")
    assert seen == ["https://codeload.github.com/owner/repo/zip/HEAD", "https://codeload.github.com/owner/repo/zip/main"]
    assert a["state"] == "ask" and a["source"].endswith("@ 0123456789ab")
    assert sorted(p.name for p in A.home().iterdir()) == ["allowed.json", "tool"]


def test_examples_in_the_repository_are_correct():
    root = Path(__file__).parents[1] / "examples" / "addons"
    names = [A.read(d)["name"] for d in root.iterdir() if d.is_dir()]
    assert "dipy-powermap" in names


def test_app_asks_before_it_allows(box):
    import threading
    import urllib.error
    import urllib.request
    from dmriplat.gui.server import make_server
    srv = make_server(box / "ws", port=0, start_runner=False, fetch_niivue=False)
    srv = srv[0] if isinstance(srv, tuple) else srv
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/api/addons"

    def post(path, **b):
        r = urllib.request.Request(f"{base}/{path}", json.dumps(b).encode(), {"Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(r))
        except urllib.error.HTTPError as e:
            return e.code
    try:
        a = post("add", source=str(_addon(box, code=COPY)))
        assert a["state"] == "ask" and post("allow", name="tool") == 400 and post("allow", name="tool", seen="x") == 400
        assert post("allow", name="tool", seen=a["fingerprint"])["state"] == "ready"
        assert post("allow", name="../..", seen="x") == 400
        assert [x["state"] for x in json.load(urllib.request.urlopen(base))["addons"]] == ["ready"]
    finally:
        srv.shutdown()

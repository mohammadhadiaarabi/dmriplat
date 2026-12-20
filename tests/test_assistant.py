"""The assistant's tools and conversation loop (dmriplat.assistant), with a scripted model."""

import json
from pathlib import Path

import pytest

import dmriplat.assistant as A
from dmriplat.gui.server import Workspace

from test_cohort import _fake_scan


@pytest.fixture
def ws(tmp_path):
    w = Workspace(tmp_path / "ws")
    subs = {}
    for i, fa in enumerate((0.45, 0.46, 0.47, 0.48)):
        sid = f"sub-{i + 1:03d}"
        _fake_scan(w.root, sid, fa=fa)
        subs[sid] = {"id": sid, "dwi": "x.nii.gz"}
    subs["sub-005"] = {"id": "sub-005", "dwi": "x.nii.gz"}            # not processed
    w.update(lambda d: d["subjects"].update(subs))
    return w


def test_reading_tools(ws):
    r = A.run_tool(ws, "list_scans", {"status": "processed"})
    assert r["count"] == 4 and "sub-005" not in r["scans"]
    assert A.run_tool(ws, "list_scans", {"status": "not_processed"})["scans"] == ["sub-005"]
    s = A.run_tool(ws, "get_scan_summary", {"scan": "SUB-002"})        # case and punctuation forgiven
    assert s["scan"] == "sub-002" and s["state"] == "processed"
    assert "error" in A.run_tool(ws, "get_scan_summary", {"scan": "sub-099"})
    m = A.run_tool(ws, "get_measure", {"scan": "sub-003", "measure": "FA", "bundle": "whole_brain"})
    assert m["value"] == pytest.approx(0.47) and m["study_mean"] == pytest.approx((0.45 + 0.46 + 0.48) / 3)
    assert "error" in A.run_tool(ws, "get_measure", {"scan": "sub-003", "measure": "FA", "bundle": "AF_left"})
    e = A.run_tool(ws, "explain_term", {"term": "fa"})
    assert e["term"] == "FA" and "anisotropy" in e["name"].lower()
    assert "b = 0" in A.run_tool(ws, "explain_term", {"term": "b-value"})["what"]
    assert "error" in A.run_tool(ws, "explain_term", {"term": "quantum spin foam"})


def test_context_names_the_study(ws):
    c = A.context(ws)
    assert "5 scans" in c and "sub-001" in c and "sub-005" in c


def test_actions_need_approval(ws):
    p = A.describe_action("run_pipeline", {"scans": ["sub-001", "sub-002"], "recon": "csd", "micro": ["noddi"]})
    assert p["request"]["options"]["csd"] and p["request"]["options"]["micro_noddi"] and "NODDI" in p["text"]
    plan = A.execute_action(ws, "run_pipeline", {"scans": ["all"], "options": {}})
    assert len(plan["queue"]["subjects"]) == 5
    plan = A.execute_action(ws, "run_pipeline", {"scans": ["sub-001", "sub-404"], "options": {}})
    assert plan["queue"]["subjects"] == ["sub-001"] and plan["missing"] == ["sub-404"]
    assert A.describe_action("export_study", {"maps": False})["request"]["do_maps"] is False


def _script(monkeypatch, replies):
    seen = []

    def fake(messages):
        seen.append(messages)
        return replies.pop(0)
    monkeypatch.setattr(A, "_call_model", fake)
    return seen


def test_chat_runs_a_tool_then_answers(ws, monkeypatch):
    seen = _script(monkeypatch, [
        {"content": "", "tool_calls": [{"name": "get_measure", "arguments": {"scan": "sub-003", "measure": "FA"}}]}])
    r = A.chat(ws, [{"role": "user", "content": "FA of sub-003?"}])
    assert r["proposal"] is None and len(seen) == 1                # one model call: dmriplat writes the answer
    assert r["messages"][-1]["content"].startswith("FA of sub-003 in the whole brain: 0.47.")
    assert "mean 0.4633" in r["messages"][-1]["content"]
    assert seen[0][0]["role"] == "system" and "Study context" in seen[0][0]["content"]


def test_answers_copy_the_results():
    assert A.answer("list_scans", {}, {"status": "failed", "count": 0, "scans": []}) == "No scan failed."
    a = A.answer("explain_term", {}, A._explain("FA"))
    assert "Fractional anisotropy" in a and "crossing fibres" in a      # the glossary's own words
    s = A.answer("get_scan_summary", {}, {"scan": "sub-7", "state": "processed", "qa_flags": ["Head motion: max 3.87 mm"]})
    assert "Head motion: max 3.87 mm" in s and "blur" in s


def test_chat_stops_at_a_proposal(ws, monkeypatch):
    _script(monkeypatch, [{"content": "", "tool_calls": [{"name": "run_pipeline", "arguments": {"scans": ["sub-005"]}}]}])
    r = A.chat(ws, [{"role": "user", "content": "process sub-005"}])
    assert r["proposal"]["tool"] == "run_pipeline" and r["proposal"]["request"]["scans"] == ["sub-005"]
    assert ws.get()["jobs"] == {}                       # nothing queued before approval


def test_chat_gui_actions(ws, monkeypatch):
    _script(monkeypatch, [
        {"content": "", "tool_calls": [{"name": "plot_tract_profile", "arguments": {"bundle": "AF_left", "metric": "FA", "group_by": "group"}}]}])
    r = A.chat(ws, [{"role": "user", "content": "plot FA along AF_left by group"}])
    assert r["actions"][0]["action"] == "plot_tract_profile" and r["actions"][0]["group_by"] == "group"
    assert r["messages"][-1]["content"] == "Showing FA along AF_left, grouped by group in the Tracts tab."   # no model text after a GUI action


def test_model_sees_only_the_current_question():
    h = [{"role": "user", "content": "Which scans failed?"},
         {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "list_scans", "arguments": {}}}]},
         {"role": "tool", "content": "{}"}, {"role": "assistant", "content": "None failed."},
         {"role": "user", "content": "Why does sub-007 need review?"}]
    assert A.current_exchange(h) == [h[-1]]
    h2 = [{"role": "user", "content": "Show me the map."}, {"role": "assistant", "content": "Which scan, and which map?"},
          {"role": "user", "content": "sub-003, FA"}]
    assert A.current_exchange(h2) == [{"role": "user", "content": "Show me the map. sub-003, FA"}]


def test_status_without_model(ws, tmp_path, monkeypatch):
    monkeypatch.setenv("DMRIPLAT_MODELS", str(tmp_path / "none"))
    st = A.status(ws)
    assert st["installed"] is False and st["install"] == "dmri-models install assistant"
    with pytest.raises(RuntimeError):
        A._call_model([{"role": "user", "content": "hi"}])


# ----------------------------------------------------------------------------- built-in model (no model needed)
def test_local_render_and_parse():
    from dmriplat.assistant_local import parse, render
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "FA of sub-1?"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_measure", "arguments": {"scan": "sub-1", "measure": "FA"}}}]},
            {"role": "tool", "content": '{"value": 0.5}'}]
    assert render(msgs) == ('<|start_of_role|>system<|end_of_role|>SYS<|end_of_text|>\n'
                            '<|start_of_role|>user<|end_of_role|>FA of sub-1?<|end_of_text|>\n'
                            '<|start_of_role|>assistant<|end_of_role|><tool_call>\n{"name": "get_measure", "arguments": {"scan": "sub-1", "measure": "FA"}}\n</tool_call><|end_of_text|>\n'
                            '<|start_of_role|>user<|end_of_role|>\n<tool_response>\n{"value": 0.5}\n</tool_response><|end_of_text|>\n'
                            '<|start_of_role|>assistant<|end_of_role|>')
    p = parse('<tool_call>\n{"name": "list_scans", "arguments": {"status": "failed"}}\n</tool_call>')
    assert p["tool_calls"] == [{"name": "list_scans", "arguments": {"status": "failed"}}] and p["content"] == ""
    assert parse("Which scan do you mean?") == {"content": "Which scan do you mean?", "tool_calls": []}


def test_local_install_and_backend(ws, tmp_path, monkeypatch):
    import dmriplat.assistant_local as L
    monkeypatch.setenv("DMRIPLAT_MODELS", str(tmp_path / "models"))
    monkeypatch.setattr(L, "ensure_runtime", lambda: None)
    src = tmp_path / "pkg"
    src.mkdir()
    for f in ("model.onnx", "tokenizer.json", "config.json"):
        (src / f).write_text("{}")
    assert not L.available() and not A.status(ws)["installed"]
    L.install(src)
    assert L.available() and A.status(ws)["installed"]
    seen = []

    def turn(m, path=None):
        seen.append(m)
        return {"content": "", "tool_calls": [{"name": "list_scans", "arguments": {"status": "failed"}}]}
    monkeypatch.setattr(L, "chat_turn", turn)
    r = A.chat(ws, [{"role": "user", "content": "failed?"}])
    assert r["messages"][-1]["content"] == "No scan failed." and "Study context" in seen[0][0]["content"]


def test_made_up_tool_is_refused(ws, monkeypatch):
    _script(monkeypatch, [{"content": "", "tool_calls": [{"name": "remove_scan", "arguments": {"scan": "sub-001"}}]}])
    r = A.chat(ws, [{"role": "user", "content": "Remove sub-001 from the disk."}])
    assert "didn't understand" in r["messages"][-1]["content"] and r["proposal"] is None and len(ws.get()["subjects"]) == 5


def test_install_joins_parts(tmp_path, monkeypatch):
    import dmriplat.assistant_local as L
    monkeypatch.setattr(L, "ensure_runtime", lambda: None)
    src = tmp_path / "pieces"
    src.mkdir()
    (src / "model.onnx.part1").write_bytes(b"abc")
    (src / "model.onnx.part2").write_bytes(b"def")
    for f in ("tokenizer.json", "config.json"):
        (src / f).write_text("{}")
    d = L.install(src, tmp_path / "out")
    assert (d / "model.onnx").read_bytes() == b"abcdef"


def test_download_checks_and_unpacks(tmp_path, monkeypatch):
    import hashlib
    import urllib.request
    import zipfile
    import dmriplat.assistant_local as L
    srv = tmp_path / "srv"
    srv.mkdir()
    files = []
    for i, members in enumerate(({"model.onnx.part1": b"ab", "tokenizer.json": b"{}", "config.json": b"{}"},
                                 {"model.onnx.part2": b"cd"})):
        z = srv / f"p{i}.zip"
        with zipfile.ZipFile(z, "w") as zz:
            for k, v in members.items():
                zz.writestr(k, v)
        files.append((z.name, hashlib.sha256(z.read_bytes()).hexdigest()))
    monkeypatch.setattr(L, "RELEASE", "")
    monkeypatch.setattr(L, "ASSISTANT_FILES", files)
    monkeypatch.setattr(urllib.request, "urlretrieve", lambda url, f: f.write_bytes((srv / url).read_bytes()))
    monkeypatch.setattr(L, "ensure_runtime", lambda: None)
    d = L.install(None, tmp_path / "out")
    assert (d / "model.onnx").read_bytes() == b"abcd"
    monkeypatch.setattr(L, "ASSISTANT_FILES", [(files[0][0], "0" * 64)])
    with pytest.raises(RuntimeError):
        L.download(tmp_path / "bad")


def test_bundle_names_are_checked():
    B = {"AF_left", "AF_right", "CC", "CST_left", "CST_right"}
    assert A.resolve_bundle("AF", B) == ("sides", ["AF_left", "AF_right"])
    assert A.resolve_bundle("AF fiber", B, "show the left one") == ("ok", "AF_left")
    assert A.resolve_bundle("arcuate fasciculus", B, "the right arcuate") == ("ok", "AF_right")
    assert A.resolve_bundle("af_LEFT", B) == ("ok", "AF_left") and A.resolve_bundle("corpus callosum", B) == ("ok", "CC")
    assert A.resolve_bundle("XYZ", B)[0] == "unknown"


def test_side_is_asked_or_both_shown(ws, monkeypatch):
    monkeypatch.setattr(A, "study_names", lambda ws, rows=None: ({"AF_left", "AF_right"}, {"FA"}))
    _script(monkeypatch, [{"content": "", "tool_calls": [{"name": "open_viewer", "arguments": {"scan": "sub-001", "item": "AF"}}]}])
    r = A.chat(ws, [{"role": "user", "content": "show the AF of sub-001"}])
    assert r["messages"][-1]["content"] == "Which side: AF_left or AF_right?" and not r["actions"]
    _script(monkeypatch, [{"content": "", "tool_calls": [{"name": "plot_tract_profile", "arguments": {"bundle": "AF", "metric": "FA"}}]}])
    r = A.chat(ws, [{"role": "user", "content": "plot FA along the AF"}])
    assert r["actions"][0]["bundle"] == "AF_left" and r["actions"][0]["view"] == "lr"
    _script(monkeypatch, [{"content": "", "tool_calls": [{"name": "average_of", "arguments": {}}]}])
    r = A.chat(ws, [{"role": "user", "content": "the average of AF?"}])
    assert "Try for example" in r["messages"][-1]["content"] and "AF_left" in r["messages"][-1]["content"]


def test_this_subject_is_named():
    rows = [{"scan": "sub-001"}, {"scan": "sub-002"}]
    assert A.with_scan("can you run this subject?", rows, "sub-002") == "can you run this subject? (sub-002)"
    assert A.with_scan("run sub-001", rows, "sub-002") == "run sub-001"
    assert A.with_scan("which scans failed?", rows, "sub-002") == "which scans failed?"
    assert A.with_scan("show the FA map", [{"scan": "sub-CON01"}]) == "show the FA map (sub-CON01)"
    assert A.with_scan("which scans need review?", [{"scan": "sub-CON01"}]) == "which scans need review?"


def test_repairs(ws, monkeypatch):
    monkeypatch.setattr(A, "study_names", lambda ws, rows=None: ({"AF_left", "AF_right"}, {"FA", "MD"}))
    assert A.repair("run_subject", {}, "can you run this subject? (sub-002)", ws) == ("run_pipeline", {"scans": ["sub-002"]})
    assert A.repair("delete", {}, "delete sub-002", ws)[0] == "delete"
    n, a = A.repair("get_measure", {"scan": "sub-001", "measure": "AF", "group_by": "AF_left"}, "the average of AF?", ws)
    assert a == {"scan": "sub-001", "measure": "FA", "bundle": "AF"}
    assert "view" not in A.repair("plot_tract_profile", {"bundle": "AF_left", "metric": "MD", "view": "asym"}, "plot MD along the arcuate", ws)[1]
    assert A.repair("plot_tract_profile", {"bundle": "AF_left", "metric": "MD", "view": "asym"}, "asymmetry of the arcuate", ws)[1]["view"] == "asym"


def test_plain_run_request_becomes_a_proposal(ws, monkeypatch):
    _script(monkeypatch, [{"content": "Sure, I can do that.", "tool_calls": []}])
    r = A.chat(ws, [{"role": "user", "content": "please process sub-004"}])
    assert r["proposal"]["tool"] == "run_pipeline" and r["proposal"]["request"]["scans"] == ["sub-004"]


def test_tractseg_bundles_are_known(ws):
    out = ws.out_dir("sub-001")
    d = Path(out) / "TRACTSEG" / "csd"
    d.mkdir(parents=True)
    (d / "tractseg.json").write_text(json.dumps({"bundle_volumes_ml": {"AF_left": 10.0, "AF_right": 9.0}}))
    bundles, _ = A.study_names(ws)
    assert {"AF_left", "AF_right"} <= bundles
    assert A.resolve_bundle("AF", bundles, "show left AF") == ("ok", "AF_left")


def test_analysis_without_preprocessing(ws, monkeypatch, tmp_path):
    n, a = A.repair("run_pipeline", {"scans": ["sub-001"]}, "run analysis for this subject without preprocessing (sub-001)", ws)
    assert a["preprocessing"] is False
    n, a = A.repair("pre_free", {}, "no preprocessing (sub-002)", ws)
    assert n == "run_pipeline" and a == {"scans": ["sub-002"], "preprocessing": False}
    p = A.describe_action("run_pipeline", {"scans": ["sub-001"], "preprocessing": False})
    from dmriplat.workflow.presets import analysis_from_options
    mods = [s["module"] for s in analysis_from_options(p["request"]["options"])["steps"]]
    assert p["request"]["options"]["skip_preproc"] and "eddy" not in mods and mods[0] == "tensor" and "tractometry" in mods
    assert "without preprocessing" in p["text"]
    # only scans with a preprocessed series are queued
    pre = Path(ws.out_dir("sub-001")) / "PREPROCESSED"
    pre.mkdir(parents=True)
    for ext in (".nii.gz", ".bval", ".bvec"):
        (pre / f"x_dwi_preproc{ext}").write_text("0")
    plan = A.execute_action(ws, "run_pipeline", {"scans": ["sub-001", "sub-005"], "options": p["request"]["options"]})
    assert plan["queue"]["subjects"] == ["sub-001"] and plan["missing"] == ["sub-005 (not preprocessed yet)"]
    from dmriplat.gui.server import pipeline_args
    args = pipeline_args({"dwi": "raw.nii.gz", "reverse": "pa.nii.gz", "t1": "t1.nii.gz"}, p["request"]["options"], Path(ws.out_dir("sub-001")))
    assert str(pre / "x_dwi_preproc.nii.gz") in args and "pa.nii.gz" not in args and "t1.nii.gz" in args
    assert args[args.index("--bval") + 1].endswith("x_dwi_preproc.bval")
    from dmriplat.workflow import plan as wplan, load_workflow
    steps = [s["module"] if isinstance(s, dict) else getattr(s[0], "name", s) for s in wplan(load_workflow(Path(ws.out_dir("sub-001")) / "workflow_request.toml"),
                                                    {"dwi": "x", "bval": "x", "bvec": "x", "t1": "t1"})]
    assert not any(str(s).startswith(("eddy", "denoise", "gibbs", "distortion", "bias")) for s in steps)


def test_no_preprocessing_alone_uses_selected_scan():
    rows = [{"scan": "sub-001"}, {"scan": "sub-002"}]
    assert A.with_scan("no preprocessing", rows, "sub-002") == "no preprocessing (sub-002)"
    assert A.with_scan("no preprocessing for all scans", rows, "sub-002") == "no preprocessing for all scans"


def test_measure_named_in_question():
    maps = {"FA", "MD", "AD", "RD", "DKI MK"}
    assert A.named_measure("how much mean of FA value in AF_right?", maps) == "FA"
    assert A.named_measure("how much is the mean diffusivity in CST_left", maps) == "MD"
    assert A.named_measure("compare FA and MD", maps) is None
    assert A.named_measure("what is the DKI MK of AF_left", maps) == "DKI MK"
    assert A.named_measure("how much in AF_left", maps) is None


def test_bundle_kept_only_if_named():
    f = A._bundle_said
    assert f({"bundle": "AF_left"}, "how much FA in this subject?")["bundle"] == "whole_brain"
    assert f({"bundle": "AF_left"}, "how much is mean FA of AF?")["bundle"] == "AF"
    assert f({"bundle": "AF_left"}, "how much FA in the left arcuate?")["bundle"] == "AF_left"
    assert f({"bundle": "AF_left"}, "FA of AF_left?")["bundle"] == "AF_left"
    assert f({"bundle": "AF_right"}, "how much AD in the right AF?")["bundle"] == "AF_right"
    assert f({"bundle": "CC_1"}, "how much RD in CC_1?")["bundle"] == "CC_1"


AT = ["Association_ArcuateFasciculusL", "Association_ArcuateFasciculusR", "Association_CingulumL_FrontalParietal",
      "Association_CingulumR_FrontalParietal", "Association_CingulumL_Parahippocampal", "Association_FrontalAslantTractL",
      "Association_FrontalAslantTractR", "ProjectionBrainstem_CorticospinalTractL", "ProjectionBrainstem_CorticospinalTractR",
      "Commissure_CorpusCallosum_ForcepsMajor", "ProjectionBasalGanglia_FornixL", "ProjectionBasalGanglia_FornixR"]


def test_autotrack_bundle_names():
    from dmriplat.tract_cohort import partner
    assert partner("Association_ArcuateFasciculusL") == "Association_ArcuateFasciculusR"
    assert partner("Association_CingulumR_FrontalParietal") == "Association_CingulumL_FrontalParietal"
    r = A.resolve_bundle
    assert r("left arcuate", AT) == ("ok", "Association_ArcuateFasciculusL")
    assert r("AF_left", AT) == ("ok", "Association_ArcuateFasciculusL")
    assert r("AF", AT) == ("sides", ["Association_ArcuateFasciculusL", "Association_ArcuateFasciculusR"])
    assert r("frontal aslant", AT, "show the right frontal aslant tract") == ("ok", "Association_FrontalAslantTractR")
    assert r("forceps major", AT) == ("ok", "Commissure_CorpusCallosum_ForcepsMajor")
    assert r("left pyramidal tract", AT) == ("ok", "ProjectionBrainstem_CorticospinalTractL")
    kind, got = r("left cingulum", AT)
    assert kind == "unknown" and "Association_CingulumL_FrontalParietal" in got     # several parts: the user picks
    both = AT + ["AF_left", "AF_right"]
    assert r("AF_left", both) == ("ok", "AF_left")                                     # TractSeg unless AutoTrack is asked
    assert r("left arcuate", both, "FA of the left arcuate from AutoTrack") == ("ok", "Association_ArcuateFasciculusL")
    assert r("Association_ArcuateFasciculusL", both) == ("ok", "Association_ArcuateFasciculusL")
    assert r("fornix", both, "left fornix") == ("ok", "ProjectionBasalGanglia_FornixL")


def test_bundle_said_autotrack():
    f = A._bundle_said
    b = "Association_ArcuateFasciculusL"
    assert f({"bundle": b}, "FA of the left arcuate from AutoTrack")["bundle"] == b
    assert f({"bundle": b}, "FA of Association_ArcuateFasciculusL")["bundle"] == b
    assert f({"bundle": b}, "how much FA in this subject?")["bundle"] == "whole_brain"
    got = f({"bundle": b}, "FA of the arcuate in autotrack")["bundle"]
    assert A.resolve_bundle(got, AT)[0] == "sides"
    assert f({"bundle": b}, "FA of the left AF from autotrack")["bundle"] == b


def test_no_measure_named_means_fa(ws, monkeypatch):
    monkeypatch.setattr(A, "study_names", lambda ws, rows=None: ({"AF_left", "AF_right"}, {"FA", "MD", "AD", "NODDI_NDI"}))
    assert A.repair("get_measure", {"scan": "sub-001", "measure": "AD", "bundle": "AF"}, "the average of AF? (sub-001)", ws)[1]["measure"] == "FA"
    assert A.repair("get_measure", {"scan": "sub-001", "measure": "NODDI_NDI", "bundle": "AF_left"}, "neurite density of left AF (sub-001)", ws)[1]["measure"] == "NODDI_NDI"
    assert A.repair("get_measure", {"scan": "sub-001", "measure": "MD", "bundle": "AF_left"}, "mean diffusivity of left AF (sub-001)", ws)[1]["measure"] == "MD"


def test_explain_question_recovered(ws):
    assert A.repair("get_scan_summary", {"scan": "sub-001"}, "what is SIFT2? (sub-001)", ws) == ("explain_term", {"term": "SIFT2"})
    assert A.repair("get_scan_summary", {"scan": "sub-001"}, "what is a rich club (sub-001)", ws) == ("explain_term", {"term": "rich club"})
    assert A.repair("unknown", {}, "why do we need topup?", ws)[0] == "explain_term"
    assert A.repair("get_scan_summary", {"scan": "sub-001"}, "what is wrong with sub-001", ws)[0] == "get_scan_summary"
    assert A.repair("get_measure", {"scan": "sub-001", "measure": "NDS"}, "what does node strength mean (sub-001)", ws)[0] == "explain_term"


def test_bundle_in_question():
    both = AT + ["AF_left", "AF_right"]
    q = "show left AF"
    v = A.bundle_in_question("Association_AcuteFrontalGangliaL", q, both)
    assert A.resolve_bundle(v, both, q) == ("ok", "AF_left")
    q = "show the AutoTrack arcuate"
    v = A.bundle_in_question("Association_ArcuateFasciculusL", q, both)
    assert A.resolve_bundle(v, both, q)[0] == "sides"
    q = "show the left cingulum from autotrack"
    v = A.bundle_in_question("Association_CingulumL_FrontalParietal", q, both)
    kind, got = A.resolve_bundle(v, both, q)
    assert kind == "unknown" and len(got) == 2
    q = "open Association_FrontalAslantTractR"
    assert A.bundle_in_question("Association_FrontalAslantTractR", q, both) == "Association_FrontalAslantTractR"
    both2 = both + ["UF_left", "UF_right"] + ["Association_UncinateFasciculusL", "Association_UncinateFasciculusR"]
    q = "what is the FA of the left uncinate"
    assert A.resolve_bundle(A.bundle_in_question("Association_UncinateFasciculusL", q, both2), both2, q) == ("ok", "UF_left")
    q = "FA of the left uncinate from autotrack"
    assert A.resolve_bundle(A.bundle_in_question("Association_UncinateFasciculusL", q, both2), both2, q) == ("ok", "Association_UncinateFasciculusL")
    q = "show the frontal aslant on the right"
    assert A.resolve_bundle(A.bundle_in_question("Association_FrontalAslantTractR", q, both2), both2, q) == ("ok", "Association_FrontalAslantTractR")


def test_viewer_and_run_requests():
    b = ["AF_left", "AF_right", "CST_left", "CST_right"]
    assert A.resolve_bundle(A.bundle_in_question("", "show tractography of AF", b), b, "show tractography of AF")[0] == "sides"
    assert A.resolve_bundle(A.bundle_in_question("AF_left", "Show Bundle of AF", b), b, "Show Bundle of AF")[0] == "sides"
    assert A.bundle_in_question("AF_left", "show left AF", b) == "AF_left"
    assert A.steps_named("can you run connectome analysis") == ["connectome"]
    assert set(A.steps_named("run autotrack and tract profiles")) == {"autotrack", "profiles"}
    p = A.describe_action("run_pipeline", {"scans": ["sub-001"], "preprocessing": False, "steps": ["connectome"]})
    assert p["request"]["options"]["connectome"] and p["request"]["options"]["skip_preproc"] and "connectome" in p["text"]
    from dmriplat.workflow.presets import analysis_from_options
    mods = [x["module"] for x in analysis_from_options(p["request"]["options"])["steps"]]
    assert "connectome.act" in mods and "fod.msmt_csd" in mods and "eddy" not in mods


def test_connectome_on_processed_scan_skips_preprocessing(ws):
    pre = Path(ws.out_dir("sub-001")) / "PREPROCESSED"
    pre.mkdir(parents=True, exist_ok=True)
    for ext in (".nii.gz", ".bval", ".bvec"):
        (pre / f"x_dwi_preproc{ext}").write_text("0")
    n, a = A.repair("run_pipeline", {"scans": ["sub-001"]}, "can you run connectome analysis (sub-001)", ws)
    assert a["steps"] == ["connectome"] and a["preprocessing"] is False
    n, a = A.repair("run_pipeline", {"scans": ["sub-001"]}, "preprocess again and run connectome (sub-001)", ws)
    assert "preprocessing" not in a


def test_tab_requests():
    t = A.tab_request
    assert t("show connectome (sub-001)") == ("connectome", "Connectome")
    assert t("can you show the connectivity matrix?") == ("connectome", "Connectome")
    assert t("open the QA report of this subject") == ("qa", "QA report")
    assert t("show all bundles") == ("bundles", "Bundles")
    assert t("show jobs") == ("jobs", "Jobs")
    assert t("show bundle of AF") is None
    assert t("show left AF") is None
    assert t("show the FA map") is None
    assert t("what is a connectome") is None


def test_show_connectome_opens_tab(ws, monkeypatch):
    monkeypatch.setattr(A, "_call_model", lambda m: (_ for _ in ()).throw(AssertionError("no model needed")))
    r = A.chat(ws, [{"role": "user", "content": "show connectome"}], selected="sub-002")
    assert r["actions"] == [{"action": "open_tab", "tab": "connectome", "scan": "sub-002"}]
    assert r["messages"][-1]["content"] == "Opening the Connectome tab for sub-002."


def test_connectome_questions(ws, monkeypatch):
    import json as _j
    d = Path(ws.out_dir("sub-001")) / "CONNECTOME"
    d.mkdir(parents=True, exist_ok=True)
    (d / "connectome.json").write_text(_j.dumps({"route": "T1", "tracking": {"seeds": 200000, "streamlines": 50000},
        "sift2": {"streamlines": 50000}, "parameters": {"seeding": "GM-WM interface"},
        "atlases": {"schaefer-100-7": {"nodes": 114, "global_efficiency": 0.0693, "modularity_Q": 0.442},
                    "schaefer-400-7": {"nodes": 414, "global_efficiency": 0.05, "modularity_Q": 0.5}}}))
    monkeypatch.setattr(A, "_call_model", lambda m: (_ for _ in ()).throw(AssertionError("no model needed")))
    for q in ["which atlas used?", "Which atlas did use for Connectome analysis?"]:
        t = A.chat(ws, [{"role": "user", "content": q}], selected="sub-001")["messages"][-1]["content"]
        assert "schaefer-100-7 (114 regions)" in t and "schaefer-400-7" in t and "50,000 streamlines" in t
    t = A.chat(ws, [{"role": "user", "content": "what is the modularity of the connectome?"}], selected="sub-001")["messages"][-1]["content"]
    assert "modularity 0.442" in t
    assert A.connectome_answer(ws, "what is a connectome?", "sub-001") is None
    assert A.connectome_answer(ws, "can you run connectome analysis", "sub-001") is None
    assert A.connectome_answer(ws, "which atlas was used?", "sub-002").startswith("sub-002 has no connectome")
    n, a = A.repair("run_pipeline", {"scans": ["sub-001"]}, "Which atlas did use for Connectome analysis? (sub-001)", ws)
    assert n != "run_pipeline"

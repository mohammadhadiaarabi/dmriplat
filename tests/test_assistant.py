"""The assistant's tools and conversation loop (dmriplat.assistant), with a scripted model."""

import json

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

    def fake(s, messages, with_tools=True):
        seen.append(messages)
        return replies.pop(0)
    monkeypatch.setattr(A, "_call_model", fake)
    return seen


def test_chat_runs_a_tool_then_answers(ws, monkeypatch):
    seen = _script(monkeypatch, [
        {"content": "", "tool_calls": [{"name": "get_measure", "arguments": {"scan": "sub-003", "measure": "FA"}}]},
        {"content": "sub-003's FA is 0.47.", "tool_calls": []}])
    r = A.chat(ws, [{"role": "user", "content": "FA of sub-003?"}])
    assert r["proposal"] is None and r["messages"][-1]["content"] == "sub-003's FA is 0.47."
    tool_msg = [m for m in seen[1] if m["role"] == "tool"][0]
    assert json.loads(tool_msg["content"])["value"] == pytest.approx(0.47)     # the model got the real value
    assert seen[0][0]["role"] == "system" and "Study context" in seen[0][0]["content"]


def test_chat_stops_at_a_proposal(ws, monkeypatch):
    _script(monkeypatch, [{"content": "", "tool_calls": [{"name": "run_pipeline", "arguments": {"scans": ["sub-005"]}}]}])
    r = A.chat(ws, [{"role": "user", "content": "process sub-005"}])
    assert r["proposal"]["tool"] == "run_pipeline" and r["proposal"]["request"]["scans"] == ["sub-005"]
    assert ws.get()["jobs"] == {}                       # nothing queued before approval


def test_chat_gui_actions(ws, monkeypatch):
    _script(monkeypatch, [
        {"content": "", "tool_calls": [{"name": "plot_tract_profile", "arguments": {"bundle": "AF_left", "metric": "FA", "group_by": "group"}}]},
        {"content": "Here is the plot.", "tool_calls": []}])
    r = A.chat(ws, [{"role": "user", "content": "plot"}])
    assert r["actions"][0]["action"] == "plot_tract_profile" and r["actions"][0]["group_by"] == "group"


def test_settings_and_status_without_server(ws):
    s = A.save_settings(ws, {"model": "gemma4:e4b", "url": "http://127.0.0.1:9", "bogus": 1})
    assert s["model"] == "gemma4:e4b" and "bogus" not in s
    st = A.status(ws)
    assert st["reachable"] is False and st["recommended"]["model"].startswith("gemma4")
    with pytest.raises(ValueError):
        A.save_settings(ws, {"api": "carrier-pigeon"})

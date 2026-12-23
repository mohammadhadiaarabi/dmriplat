"""Clearing the Jobs list keeps results and unfinished jobs."""
from dmriplat.gui.server import Workspace, clear_jobs, job_progress


def test_clear_keeps_unfinished_jobs_and_results(tmp_path):
    ws = Workspace(tmp_path)
    status = {"a": "done", "b": "failed", "c": "running", "d": "queued", "e": "cancelled"}
    ws.update(lambda d: d["jobs"].update({k: {"id": k, "subject": "s", "status": v, "created": 1} for k, v in status.items()}))
    for k in status:
        (tmp_path / "jobs" / f"{k}.log").write_text("log")
    res = tmp_path / "subjects" / "s" / "TENSOR" / "FA.nii.gz"
    res.parent.mkdir(parents=True)
    res.write_text("result")
    assert clear_jobs(ws, "c") == 0 and clear_jobs(ws, "nope") == 0        # a running job is never removed
    assert clear_jobs(ws, "a") == 1 and set(ws.get()["jobs"]) == {"b", "c", "d", "e"}
    assert clear_jobs(ws) == 2 and set(ws.get()["jobs"]) == {"c", "d"}
    assert sorted(f.stem for f in (tmp_path / "jobs").glob("*.log")) == ["c", "d"] and res.exists()


def test_last_line_of_a_finished_run(tmp_path):
    log = tmp_path / "x.log"
    log.write_text('── QA report  [10:28:21]\n{\n "modules": [\n  "import"\n ],\n "total_minutes": 1.5\n}\n', encoding="utf-8")
    assert job_progress(log)["last_line"] == "finished in 1.5 min"
    log.write_text("error: no such file\n", encoding="utf-8")
    assert job_progress(log)["last_line"] == "error: no such file"

from dmriplat.guide import GOALS, STEPS, plan, questions

MULTI = {"scheme": "multi-shell", "label": "multi-shell", "shells": [{"b": 1000}, {"b": 2000}]}
SINGLE = {"scheme": "single-shell", "label": "single-shell", "shells": [{"b": 1000}]}
ALL = {"tractseg": True, "brainchop": True, "synb0": True}


def _on(p):
    return {s["key"] for s in p["steps"] if s["on"]}


def test_tissue_only_multishell():
    p = plan(["tissue"], advice=MULTI, subject={"t1": "t1.nii.gz", "reverse": "rev.nii.gz"}, installed=ALL)
    on = _on(p)
    assert {"micro_dti", "micro_dki", "micro_noddi", "micro_fwdti", "sdc", "eddy", "qa"} <= on
    assert not on & {"csd", "tractseg", "connectome", "cerebellum"}   # not asked for
    assert p["options"]["micro_noddi"] and not p["options"]["connectome"]
    assert "quality" in p["goals"]


def test_single_shell_explains_what_is_impossible():
    p = plan(["tissue", "tracts"], advice=SINGLE, subject={}, installed=ALL)
    s = {x["key"]: x for x in p["steps"]}
    assert not s["micro_noddi"]["on"] and "one" in s["micro_noddi"]["reason"]
    assert s["csd"]["on"] and s["tractseg"]["on"] and s["tractometry"]["on"]
    assert not s["sdc"]["on"] and any("Distortion" in w for w in p["warnings"])


def test_network_and_cerebellum_need_t1_and_models():
    p = plan(["network", "cerebellum"], advice=MULTI, subject={"reverse": "r"}, installed={})
    s = {x["key"]: x for x in p["steps"]}
    assert s["connectome"]["on"] and not s["cerebellum"]["on"] and "T1" in s["cerebellum"]["reason"]
    assert not s["tractseg"]["on"] and "Models tab" in s["tractseg"]["reason"]
    assert any("T1" in w for w in p["warnings"])


def test_quick_and_preprocessed():
    q = plan(["tissue"], "quick", advice=MULTI, subject={"t1": "x", "reverse": "r"}, installed=ALL)
    assert not ({"micro_dki", "micro_noddi"} & _on(q)) and q["minutes"][1] <= 25
    p = plan(["tissue", "tracts"], advice=MULTI, subject={"t1": "x"}, installed=ALL, preprocessed=True)
    assert not ({"denoise", "eddy", "sdc"} & _on(p))
    mods = [st["module"] for st in p["options"]["workflow"]["steps"]]
    assert mods[0] == "tensor" and "bundles.tractseg" in mods and mods[-1] == "qa.report"


def test_every_step_and_goal_is_described():
    assert set(questions()["goals"]) == set(GOALS)
    for k, v in STEPS.items():
        assert len(v) == 6 and v[2].endswith(".")

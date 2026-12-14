from pathlib import Path

import yaml

from rdqa.config import REPO_ROOT, load_params
from rdqa.stages import _merge, params_for

ROOT = Path(REPO_ROOT)


def test_merge_is_deep_and_non_destructive():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    out = _merge(base, {"a": {"y": 5}, "c": 1})
    assert out == {"a": {"x": 1, "y": 5}, "b": 3, "c": 1}
    assert base["a"]["y"] == 2


def test_reduced_profile_overrides():
    full, red = load_params(), params_for("reduced")
    assert red["train"]["epochs"] < full["train"]["epochs"]
    assert red["kitti"]["max_frames"] and red["classes"] == full["classes"]
    assert red["gate"]["model_name"] != full["gate"].get("model_name")


def test_params_split_drives_are_disjoint():
    k = load_params()["kitti"]
    sets = [set(k["train_drives"]), set(k["eval_drives"]), set(k["newsite_drives"])]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])


def test_k8s_job_manifest():
    job = yaml.safe_load((ROOT / "k8s" / "pipeline-job.yaml").read_text())
    assert job["kind"] == "Job" and job["spec"]["backoffLimit"] == 0
    c = job["spec"]["template"]["spec"]["containers"][0]
    assert c["imagePullPolicy"] == "Never" and "--profile" in c["command"]
    mounts = {m["name"] for m in c["volumeMounts"]}
    vols = {v["name"] for v in job["spec"]["template"]["spec"]["volumes"]}
    assert mounts == vols


def test_dvc_stages_cover_pipeline():
    d = yaml.safe_load((ROOT / "dvc.yaml").read_text())
    assert list(d["stages"]) == ["ingest", "autolabel", "quality", "dataset", "train", "gate", "drift"]


def test_compose_services_use_prefixed_names_and_nondefault_ports():
    c = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    for name, svc in c["services"].items():
        assert svc["container_name"].startswith("rdqa-"), name
        for p in svc.get("ports", []):
            assert int(str(p).split(":")[0]) >= 14000

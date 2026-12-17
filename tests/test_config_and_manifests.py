import os
import re
import shutil
import string
import subprocess
from pathlib import Path

import pytest
import yaml

from rdqa.config import REPO_ROOT, load_params
from rdqa.stages import _merge, params_for

ROOT = Path(REPO_ROOT)

# config files that are templates over ${HOME} and ${REPO_ROOT}, rendered with envsubst by the run scripts
TEMPLATES = [".env.example", "k8s/kind-config.yaml", "k8s/pipeline-job.yaml"]
TEMPLATE_VARS = {"HOME": "/home/tester", "REPO_ROOT": "/work/rdqa"}


def _render(rel: str) -> str:
    return string.Template((ROOT / rel).read_text()).substitute(TEMPLATE_VARS)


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


def test_config_templates_have_no_local_paths():
    for rel in TEMPLATES:
        text = (ROOT / rel).read_text()
        assert "/home/" not in text, rel
        used = set(re.findall(r"\$\{(\w+)\}", text))
        assert used and used <= set(TEMPLATE_VARS), (rel, used)


def test_k8s_job_manifest():
    for job in (yaml.safe_load((ROOT / "k8s" / "pipeline-job.yaml").read_text()),
                yaml.safe_load(_render("k8s/pipeline-job.yaml"))):
        assert job["kind"] == "Job" and job["spec"]["backoffLimit"] == 0
        c = job["spec"]["template"]["spec"]["containers"][0]
        assert c["imagePullPolicy"] == "Never" and "--profile" in c["command"]
        mounts = {m["name"] for m in c["volumeMounts"]}
        vols = {v["name"] for v in job["spec"]["template"]["spec"]["volumes"]}
        assert mounts == vols


def test_rendered_k8s_paths_follow_home_and_repo_root():
    home, repo = TEMPLATE_VARS["HOME"], TEMPLATE_VARS["REPO_ROOT"]
    spec = yaml.safe_load(_render("k8s/pipeline-job.yaml"))["spec"]["template"]["spec"]
    c = spec["containers"][0]
    env = {e["name"]: e["value"] for e in c["env"]}
    assert c["workingDir"] == repo
    assert env["PATH"].startswith(f"{home}/venvs/rdqa/bin:")
    assert env["RDQA_DATA_DIR"].startswith(repo + "/") and env["RDQA_RESULTS_DIR"].startswith(repo + "/")
    host = {v["name"]: v["hostPath"]["path"] for v in spec["volumes"]}
    assert host["venv"] == f"{home}/venvs/rdqa" and host["repo"] == repo
    # every hostPath the Job mounts must exist on the kind node, i.e. be a containerPath in the kind config
    kind = yaml.safe_load(_render("k8s/kind-config.yaml"))
    node = {m["containerPath"] for n in kind["nodes"] for m in n["extraMounts"]}
    assert set(host.values()) <= node
    host_side = [m["hostPath"] for n in kind["nodes"] for m in n["extraMounts"]]
    assert all(h.startswith((home + "/", repo)) for h in host_side)


def test_rendered_env_example():
    pairs = dict(ln.split("=", 1) for ln in _render(".env.example").splitlines() if ln and not ln.startswith("#"))
    assert pairs["RDQA_REPO"] == TEMPLATE_VARS["REPO_ROOT"]
    for key in ("RDQA_VENV", "HF_CACHE", "KITTI_ROOT", "LEROBOT_ROOT", "TORCH_CACHE"):
        assert pairs[key].startswith(TEMPLATE_VARS["HOME"] + "/"), key


@pytest.mark.skipif(shutil.which("envsubst") is None, reason="envsubst (gettext) not installed")
def test_envsubst_render_matches():
    env = {**os.environ, **TEMPLATE_VARS}
    for rel in TEMPLATES:
        out = subprocess.run(["envsubst", "${HOME} ${REPO_ROOT}"], input=(ROOT / rel).read_text(),
                             capture_output=True, text=True, env=env, check=True).stdout
        assert out == _render(rel), rel


def test_dvc_stages_cover_pipeline():
    d = yaml.safe_load((ROOT / "dvc.yaml").read_text())
    assert list(d["stages"]) == ["ingest", "autolabel", "quality", "dataset", "train", "gate", "drift"]


def test_compose_services_use_prefixed_names_and_nondefault_ports():
    c = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    for name, svc in c["services"].items():
        assert svc["container_name"].startswith("rdqa-"), name
        for p in svc.get("ports", []):
            assert int(str(p).split(":")[0]) >= 14000

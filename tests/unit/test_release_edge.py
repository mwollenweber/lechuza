"""Check the edge release gates: only a real deploy, built from a cache only it writes."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _workflow(name):
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text())


GH_JOBS = """#!/bin/sh
[ -n "$MOCK_FAIL" ] && exit 1
cat "$MOCK_JOBS"
"""


def _check_deployed(tmp, jobs, fail=False):
    steps = _workflow("release-edge.yml")["jobs"]["check"]["steps"]
    step = next(s for s in steps if s.get("id") == "deployed")
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(GH_JOBS)
    (bin_dir / "gh").chmod(0o755)
    (tmp / "jobs.json").write_text(json.dumps({"jobs": jobs}))
    out = tmp / "out"
    out.write_text("")
    env = {
        **os.environ,
        **step["env"],
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "MOCK_JOBS": str(tmp / "jobs.json"),
        "RUN_ID": "7",
        "REPO": "owner/repo",
        "GITHUB_OUTPUT": str(out),
    }
    if fail:
        env["MOCK_FAIL"] = "1"
    proc = subprocess.run(  # noqa: S603 - the workflow's own step
        ["/bin/bash", "-e", "-c", step["run"]],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    return proc, out.read_text()


def test_the_release_looks_for_deploy_ymls_own_deploy_job():
    step = next(
        s
        for s in _workflow("release-edge.yml")["jobs"]["check"]["steps"]
        if s.get("id") == "deployed"
    )
    assert step["env"]["JOB"] == _workflow("deploy.yml")["jobs"]["deploy"]["name"]
    gate = next(
        s for s in _workflow("release-edge.yml")["jobs"]["check"]["steps"] if s.get("id") == "gate"
    )
    assert "steps.deployed.outputs.ok == '1'" in gate["if"]


@pytest.mark.parametrize(
    ("jobs", "ok"),
    [
        (
            [
                {"name": "Push api", "conclusion": "success"},
                {"name": "Deploy to AWS", "conclusion": "success"},
            ],
            True,
        ),
        # CI run by hand: every job of Deploy skipped, the run still a success.
        (
            [
                {"name": "Push api", "conclusion": "skipped"},
                {"name": "Deploy to AWS", "conclusion": "skipped"},
            ],
            False,
        ),
        ([{"name": "Deploy to AWS", "conclusion": "failure"}], False),
        ([], False),
    ],
)
def test_only_a_deploy_that_ran_is_released(tmp_path, jobs, ok):
    proc, out = _check_deployed(tmp_path, jobs)
    assert proc.returncode == 0, proc.stderr
    assert out == ("ok=1\n" if ok else "")
    if not ok:
        assert "::notice title=Nothing deployed::" in proc.stdout


def test_a_deploy_that_cannot_be_read_is_not_released(tmp_path):
    proc, out = _check_deployed(
        tmp_path, [{"name": "Deploy to AWS", "conclusion": "success"}], fail=True
    )
    assert proc.returncode != 0
    assert out == ""


def test_the_edge_build_cache_is_only_writable_by_the_release():
    # Any job on main can write any GitHub Actions cache key, outside the approval.
    release = _workflow("release-edge.yml")["jobs"]["release"]
    push = next(s for s in release["steps"] if s.get("name") == "Build and push")
    for key in ("cache-from", "cache-to"):
        assert "type=gha" not in push["with"][key]
        assert push["with"][key].startswith("type=registry,ref=${{ env.REPO }}:")


def test_a_run_that_releases_nothing_cannot_cancel_a_waiting_release():
    # Workflow-level concurrency takes in every run, even one whose jobs are
    # all skipped: a Deploy run that deployed nothing would cancel a release
    # awaiting approval. Only the release job, which such a run skips, may.
    workflow = _workflow("release-edge.yml")
    assert "concurrency" not in workflow
    assert "concurrency" not in workflow["jobs"]["check"]
    release = workflow["jobs"]["release"]
    assert release["concurrency"] == {"group": "release-edge", "cancel-in-progress": True}
    assert release["if"] == "needs.check.outputs.ready == '1'"

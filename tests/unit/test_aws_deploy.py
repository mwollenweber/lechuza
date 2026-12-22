"""Exercise the real deploy script with local AWS, Docker and host doubles."""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "infra/aws/deploy.sh"
DIGESTS = {
    name: "sha256:" + digit * 64
    for name, digit in zip(("api", "worker", "caddy"), "123", strict=True)
}
OUTPUTS = {
    "region": "us-test-1",
    "ecr_registry": "example.registry",
    **{f"ecr_{name}": f"example.registry/app/{name}" for name in DIGESTS},
    "cidrs_parameter": "/app/deploy/cidrs",
    "public_image_gb_per_day": 20,
    "bucket": "bucket",
    "face_queue": "queue",
    "api_secret_id": "api-secret",
    "worker_secret_id": "worker-secret",
    "log_group": "logs",
    "site": "test.invalid",
    "tls_issuer": "internal",
    "instance_id": "i-test",
}
# What Terraform keeps in Parameter Store; the host reads it, the runner never does.
CIDRS = (
    "LECHUZA_ALLOWED_CIDRS=192.168.0.0/16\n"
    "LECHUZA_PUBLIC_CIDRS=\n"
    "LECHUZA_AGENT_CIDRS=10.0.0.0/8 172.16.0.0/12"
)


def image(name, tag, timestamp="2026-11-01T00:00:00+00:00"):
    return {"imageTags": [tag], "imageDigest": DIGESTS[name], "imagePushedAt": timestamp}


@pytest.fixture(name="deploy_harness")
def make_deploy_harness(tmp_path):
    """Run external commands through harmless executables in an isolated PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    host = tmp_path / "host"
    host.mkdir()
    for name in ("compose.yml", "Caddyfile", ".env"):
        (host / name).write_text(f"old {name}\n")
    script = """#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys
name = pathlib.Path(sys.argv[0]).name
args = sys.argv[1:]
root = pathlib.Path(os.environ["MOCK_ROOT"])
with (root / "calls.jsonl").open("a") as f:
    f.write(json.dumps([name, *args]) + "\\n")
if name == "git":
    print("abc1234" if "rev-parse" in args else os.environ.get("MOCK_CHANGES", ""))
elif name == "aws":
    if args[:2] == ["ecr", "get-login-password"]:
        print("password")
    elif args[:2] == ["ecr", "describe-images"]:
        repo = args[args.index("--repository-name") + 1].split("/")[-1]
        if os.environ.get("MOCK_ECR_FAIL") == repo:
            print("ECR failed", file=sys.stderr); sys.exit(2)
        response = json.loads((root / (repo + ".json")).read_text())
        if "--image-ids" in args:
            tag = args[args.index("--image-ids") + 1].split("=", 1)[1]
            response["imageDetails"] = [item for item in response["imageDetails"]
                                        if tag in item.get("imageTags", [])]
        print(json.dumps(response))
    elif args[:2] == ["ssm", "get-parameter"]:
        if os.environ.get("MOCK_PARAMETER_FAIL"):
            print("ParameterNotFound", file=sys.stderr); sys.exit(254)
        print(os.environ["MOCK_CIDRS"])
    elif args[:2] == ["ssm", "send-command"]:
        params = json.loads(args[args.index("--parameters") + 1])
        script = params["commands"][0]
        (root / "host-script").write_text(script)
        print("command-id")
    elif args[:2] == ["ssm", "get-command-invocation"]:
        query = args[args.index("--query") + 1]
        if query == "Status":
            script = (root / "host-script").read_text().replace("/opt/lechuza", str(root / "host"))
            result = subprocess.run(["bash", "-c", script], text=True, capture_output=True)
            (root / "host-stdout").write_text(result.stdout)
            (root / "host-stderr").write_text(result.stderr)
            print("Success" if result.returncode == 0 else "Failed")
        else:
            print((root / "host-stdout").read_text())
            print((root / "host-stderr").read_text(), file=sys.stderr)
    else:
        sys.exit("unexpected aws command: " + repr(args))
elif name == "docker":
    phase = ""
    if args and args[0] == "login":
        sys.stdin.read()
    if args and args[0] == "compose":
        phase = next((item for item in ("config", "pull", "up", "ps") if item in args), "")
        if phase == "up" and "--force-recreate" in args:
            phase = "recreate"
    elif args and args[0] == "run":
        phase = "validate"
    if os.environ.get("MOCK_DOCKER_FAIL") == phase and phase:
        print("docker " + phase + " failed", file=sys.stderr)
        # As a real validator may, quote the env it was given in the complaint.
        if "--env-file" in args:
            print(pathlib.Path(args[args.index("--env-file") + 1]).read_text())
        sys.exit(1)
elif name == "flock":
    pass
elif name in ("cloud-init", "sleep"):
    pass
else:
    sys.exit("unexpected executable: " + name)
"""
    for command in ("aws", "docker", "git", "cloud-init", "sleep", "flock"):
        path = bin_dir / command
        path.write_text(script)
        path.chmod(0o755)
    # The actual host is Linux; macOS base64 uses -D instead of -d.
    base64 = bin_dir / "base64"
    base64.write_text("""#!/usr/bin/env python3
import base64, sys
raw = sys.stdin.buffer.read()
result = base64.b64decode(raw) if "-d" in sys.argv else base64.b64encode(raw) + b"\\n"
sys.stdout.buffer.write(result)
""")
    base64.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "MOCK_ROOT": str(tmp_path),
        "LECHUZA_TF_OUTPUTS": json.dumps(OUTPUTS),
        "MOCK_CIDRS": CIDRS,
        "SKIP_BUILD": "1",
    }
    env.pop("IMAGE_TAG", None)

    def run(repositories=None, **overrides):
        repositories = repositories or {name: [image(name, "release")] for name in DIGESTS}
        for name, details in repositories.items():
            (tmp_path / f"{name}.json").write_text(
                json.dumps(details if isinstance(details, dict) else {"imageDetails": details})
            )
        (tmp_path / "calls.jsonl").write_text("")
        proc = subprocess.run(  # noqa: S603 - the script and shell are local trusted test inputs
            ["/bin/bash", str(DEPLOY)],
            env={**env, **overrides},
            text=True,
            capture_output=True,
            check=False,
        )
        calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
        return proc, calls

    return run, host, tmp_path


def live(host):
    return {name: (host / name).read_text() for name in ("compose.yml", "Caddyfile", ".env")}


def test_single_complete_image_set_and_digest_pinning(deploy_harness):
    run, host, _ = deploy_harness
    repos = {name: [image(name, "release")] for name in DIGESTS}
    repos["api"].append(image("api", "incomplete", "2026-11-04T00:00:00Z"))
    proc, calls = run(repos)
    assert proc.returncode == 0, proc.stderr
    assert "deployed release " in proc.stdout
    # A tf_out that tf_load did not check fails even inside the heredoc.
    assert "error:" not in proc.stderr
    env = (host / ".env").read_text()
    for name, digest in DIGESTS.items():
        assert f"{name.upper()}_IMAGE=example.registry/app/{name}@{digest}" in env
    descriptions = [call for call in calls if call[1:3] == ["ecr", "describe-images"]]
    assert len(descriptions) == 3
    assert all("--page-size" in call and "--no-paginate" not in call for call in descriptions)


def test_analytics_id_reaches_the_host_and_defaults_to_none(deploy_harness):
    run, host, _ = deploy_harness
    # Outputs from before ga_measurement_id existed: the host gets an empty ID.
    proc, _ = run()
    assert proc.returncode == 0, proc.stderr
    assert "LECHUZA_GA_ID=\n" in (host / ".env").read_text()
    outputs = {**OUTPUTS, "ga_measurement_id": "G-AB12CD34EF"}
    proc, _ = run(LECHUZA_TF_OUTPUTS=json.dumps(outputs))
    assert proc.returncode == 0, proc.stderr
    assert "LECHUZA_GA_ID=G-AB12CD34EF\n" in (host / ".env").read_text()


def test_geocoder_reaches_the_host_and_defaults_to_none(deploy_harness):
    run, host, _ = deploy_harness
    # Outputs from before geocoder_url existed: the host is given no geocoder.
    proc, _ = run()
    assert proc.returncode == 0, proc.stderr
    assert "LECHUZA_GEOCODER_URL=\n" in (host / ".env").read_text()
    endpoint = "https://nominatim.openstreetmap.org/search"
    proc, _ = run(LECHUZA_TF_OUTPUTS=json.dumps({**OUTPUTS, "geocoder_url": endpoint}))
    assert proc.returncode == 0, proc.stderr
    assert f"LECHUZA_GEOCODER_URL={endpoint}\n" in (host / ".env").read_text()
    # And from the host's .env into the API's environment.
    compose = (Path(__file__).resolve().parents[2] / "infra/aws/host/compose.yml").read_text()
    assert "LECHUZA_GEOCODER_URL: ${LECHUZA_GEOCODER_URL:-}" in compose


def test_host_reads_the_address_lists_from_parameter_store(deploy_harness):
    run, host, root = deploy_harness
    proc, calls = run()
    assert proc.returncode == 0, proc.stderr
    env = (host / ".env").read_text()
    assert env.endswith(CIDRS + "\n")
    (read,) = [call for call in calls if call[1:3] == ["ssm", "get-parameter"]]
    assert read[read.index("--name") + 1] == "/app/deploy/cidrs"
    assert read[read.index("--region") + 1] == "us-test-1"
    # Only the host learns them: not the command sent to it, nor the deploy's output.
    sent = (root / "host-script").read_text()
    for address in ("192.168.0.0/16", "10.0.0.0/8", "172.16.0.0/12"):
        assert address in env
        assert address not in sent + proc.stdout + proc.stderr


@pytest.mark.parametrize(
    ("cidrs", "message"),
    [
        (None, "could not read the address lists from Parameter Store"),
        ("LECHUZA_AGENT_CIDRS=10.0.0.0/8", "have no LECHUZA_ALLOWED_CIDRS"),
        ("LECHUZA_ALLOWED_CIDRS=\nLECHUZA_AGENT_CIDRS=10.0.0.0/8", "have no LECHUZA_ALLOWED_CIDRS"),
        (
            "LECHUZA_ALLOWED_CIDRS=192.168.0.0/16\nLECHUZA_PUBLIC_CIDRS=\nLECHUZA_AGENT_CIDRS=",
            "have no LECHUZA_AGENT_CIDRS",
        ),
        # Without its line the public list would default to empty: home-only, unasked.
        (
            "LECHUZA_ALLOWED_CIDRS=192.168.0.0/16\nLECHUZA_AGENT_CIDRS=10.0.0.0/8",
            "have no LECHUZA_PUBLIC_CIDRS",
        ),
        (CIDRS + "\nLECHUZA_ALLOWED_CIDRS=0.0.0.0/0", "set LECHUZA_ALLOWED_CIDRS more than once"),
        # A list of spaces is no address either, and would have Caddy refuse everyone.
        (CIDRS.replace("192.168.0.0/16", " "), "have no LECHUZA_ALLOWED_CIDRS"),
        *(
            (
                CIDRS.replace("10.0.0.0/8", "10.0.0.0/8 " + junk),
                "LECHUZA_AGENT_CIDRS in Parameter Store holds something other than addresses",
            )
            for junk in ("${API_IMAGE}", "a", "dead", "/", ".", "10.0.0/8")
        ),
    ],
)
def test_unusable_address_lists_keep_live_files(deploy_harness, cidrs, message):
    run, host, _ = deploy_harness
    before = live(host)
    overrides = {"MOCK_PARAMETER_FAIL": "1"} if cidrs is None else {"MOCK_CIDRS": cidrs}
    proc, calls = run(**overrides)
    assert proc.returncode != 0
    assert message in proc.stderr
    assert "terraform apply" in proc.stderr
    for address in ("192.168.0.0/16", "10.0.0.0/8", "172.16.0.0/12"):
        assert address not in proc.stdout + proc.stderr
    assert live(host) == before
    assert "deployed " not in proc.stdout
    assert not any(call[:2] == ["docker", "compose"] for call in calls)
    assert sorted(p.name for p in host.iterdir()) == [
        ".deploy.lock",
        ".env",
        "Caddyfile",
        "compose.yml",
    ]


def test_only_the_address_lines_of_the_parameter_reach_the_env(deploy_harness):
    run, host, _ = deploy_harness
    proc, _ = run(MOCK_CIDRS="API_IMAGE=elsewhere/image\n" + CIDRS + "\nLECHUZA_TLS_ISSUER=other")
    assert proc.returncode == 0, proc.stderr
    env = (host / ".env").read_text()
    assert env.endswith(CIDRS + "\n")
    assert "elsewhere/image" not in env
    assert "LECHUZA_TLS_ISSUER=internal\n" in env
    assert "LECHUZA_TLS_ISSUER=other" not in env


def test_address_lists_may_be_ipv6_and_bare(deploy_harness):
    run, host, _ = deploy_harness
    cidrs = CIDRS.replace("192.168.0.0/16", "192.0.2.7 2001:DB8::1/64 ::/0")
    proc, _ = run(MOCK_CIDRS=cidrs)
    assert proc.returncode == 0, proc.stderr
    assert (host / ".env").read_text().endswith(cidrs + "\n")


@pytest.mark.parametrize(
    ("phase", "check"), [("config", "docker compose config"), ("validate", "caddy validate")]
)
def test_failed_check_of_the_lists_keeps_its_output_on_the_host(deploy_harness, phase, check):
    run, host, _ = deploy_harness
    before = live(host)
    proc, _ = run(MOCK_DOCKER_FAIL=phase)
    assert proc.returncode != 0
    assert f"error: {check} failed" in proc.stderr
    assert str(host / ".deploy-check.log") in proc.stderr
    # The check quoted its env, addresses included: that is on the host, for
    # root alone, and none of what it printed is in the deploy's output.
    log = host / ".deploy-check.log"
    assert f"docker {phase} failed" in log.read_text()
    assert "LECHUZA_ALLOWED_CIDRS=192.168.0.0/16" in log.read_text()
    assert log.stat().st_mode & 0o777 == 0o600
    assert f"docker {phase} failed" not in proc.stdout + proc.stderr
    for address in ("192.168.0.0", "10.0.0.0", "172.16.0.0"):
        assert address not in proc.stdout + proc.stderr
    assert live(host) == before
    # The next deploy that passes its checks clears it.
    proc, _ = run()
    assert proc.returncode == 0, proc.stderr
    assert not log.exists()


def test_ambiguous_complete_sets_require_explicit_tag(deploy_harness):
    run, host, _ = deploy_harness
    before = live(host)
    repos = {name: [image(name, "old"), image(name, "new")] for name in DIGESTS}
    repos["api"][1]["imageDigest"] = "sha256:" + "a" * 64
    # The same Caddy digest carries both tags; timestamps cannot order releases.
    proc, calls = run(repos)
    assert proc.returncode != 0
    assert "specify IMAGE_TAG" in proc.stderr
    assert live(host) == before
    assert not any(call[1:3] == ["ssm", "send-command"] for call in calls)
    proc, _ = run(repos, IMAGE_TAG="new")
    assert proc.returncode == 0, proc.stderr
    assert "deployed new " in proc.stdout


@pytest.mark.parametrize("missing", ["api", "worker", "caddy"])
def test_explicit_tag_missing_repository_stops_before_host(deploy_harness, missing):
    run, host, _ = deploy_harness
    before = live(host)
    repos = {name: [image(name, "release")] for name in DIGESTS}
    repos[missing] = []
    proc, calls = run(repos, IMAGE_TAG="release")
    assert proc.returncode != 0
    assert "not present in all three" in proc.stderr
    assert live(host) == before
    assert not any(call[1:3] == ["ssm", "send-command"] for call in calls)


@pytest.mark.parametrize("tag", ["", "bad/tag", "a" * 129, "-invalid"])
def test_invalid_explicit_tag_fails(deploy_harness, tag):
    run, _, _ = deploy_harness
    proc, calls = run(IMAGE_TAG=tag)
    assert proc.returncode != 0
    assert "invalid image tag" in proc.stderr
    assert not any(call[1:3] == ["ecr", "describe-images"] for call in calls)


@pytest.mark.parametrize("mode", ["failure", "partial", "no-complete"])
def test_registry_failures_and_incomplete_pagination_abort(deploy_harness, mode):
    run, host, _ = deploy_harness
    before = live(host)
    repos = {name: [image(name, "release")] for name in DIGESTS}
    overrides = {}
    if mode == "failure":
        overrides["MOCK_ECR_FAIL"] = "worker"
    elif mode == "partial":
        repos["caddy"] = {"imageDetails": repos["caddy"], "nextToken": "more"}
    else:
        repos["worker"] = [image("worker", "other")]
    proc, calls = run(repos, **overrides)
    assert proc.returncode != 0
    assert live(host) == before
    assert not any(call[1:3] == ["ssm", "send-command"] for call in calls)


@pytest.mark.parametrize("phase", ["config", "pull", "validate"])
def test_pre_promotion_failure_keeps_live_files(deploy_harness, phase):
    run, host, _ = deploy_harness
    before = live(host)
    proc, _ = run(MOCK_DOCKER_FAIL=phase)
    assert proc.returncode != 0
    assert live(host) == before
    assert "deployed " not in proc.stdout
    # A check of the address lists leaves what it printed on the host.
    kept = [".deploy-check.log"] if phase != "pull" else []
    printed = (host / kept[0]).read_text() if kept else proc.stderr
    assert f"docker {phase} failed" in printed
    assert sorted(p.name for p in host.iterdir()) == [
        *kept,
        ".deploy.lock",
        ".env",
        "Caddyfile",
        "compose.yml",
    ]


def test_success_promotes_same_project_and_recreates_caddy(deploy_harness):
    run, host, root = deploy_harness
    before = live(host)
    proc, calls = run(IMAGE_TAG="release")
    assert proc.returncode == 0, proc.stderr
    assert all(live(host)[name] != before[name] for name in before)
    compose_calls = [call for call in calls if call[:2] == ["docker", "compose"]]
    assert all(call[2:4] == ["--project-directory", str(host)] for call in compose_calls)
    staged = [call for call in compose_calls if "config" in call or "pull" in call]
    assert len(staged) == 2
    assert all("--env-file" in call and "-f" in call for call in staged)
    assert Path(staged[0][staged[0].index("-f") + 1]).parent == host
    assert staged[0][staged[0].index("-f") + 1] == staged[1][staged[1].index("-f") + 1]
    validate = next(call for call in calls if call[:2] == ["docker", "run"])
    up = next(call for call in compose_calls if "up" in call)
    assert calls.index(staged[0]) < calls.index(staged[1]) < calls.index(validate) < calls.index(up)
    assert all(
        "--pull" in call and call[call.index("--pull") + 1] == "never"
        for call in compose_calls
        if "up" in call
    )
    assert any("--force-recreate" in call and call[-1] == "caddy" for call in compose_calls)
    assert "deployed release" in proc.stdout
    assert "caddy validate" in (root / "host-script").read_text()


@pytest.mark.parametrize("phase", ["up", "recreate"])
def test_failed_up_reports_partial_rollout(deploy_harness, phase):
    run, host, _ = deploy_harness
    before = live(host)
    proc, _ = run(MOCK_DOCKER_FAIL=phase)
    assert proc.returncode != 0
    assert "partially updated" in proc.stderr
    assert "not automatically reversed" in proc.stderr
    assert "deployed " not in proc.stdout
    assert live(host) != before


def test_local_builds_use_unique_dirty_tags(deploy_harness):
    run, _, _ = deploy_harness
    # Unknown tags are unavailable in the registry double, so the script stops
    # after building and pushing; this still exercises generated tags twice.
    tags = []
    for _ in range(2):
        proc, calls = run(SKIP_BUILD="0", MOCK_CHANGES="?? infra/aws/host/caddy/extra")
        assert proc.returncode != 0
        builds = [call for call in calls if call[:2] == ["docker", "build"]]
        assert len(builds) == 3, proc.stderr
        image_ref = builds[0][builds[0].index("-t") + 1]
        tag = image_ref.rsplit(":", 1)[1]
        assert tag.startswith("abc1234-dirty-")
        assert all(call[call.index("-t") + 1].endswith(":" + tag) for call in builds)
        status = next(call for call in calls if call[:2] == ["git", "-C"] and "status" in call)
        assert "--untracked-files=all" in status
        assert "infra/aws/host/caddy" in status
        tags.append(tag)
    assert tags[0] != tags[1]


_ABSENT = object()


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("ecr_caddy", _ABSENT, "terraform output ecr_caddy is missing"),
        # Read for the host's .env, once inside a heredoc that set -e ignored.
        ("bucket", _ABSENT, "terraform output bucket is missing"),
        ("log_group", None, "terraform output log_group is missing"),
        # Read by ssm_run, after the images are resolved.
        ("instance_id", _ABSENT, "terraform output instance_id is missing"),
        ("cidrs_parameter", _ABSENT, "terraform output cidrs_parameter is missing"),
        ("cidrs_parameter", "", "terraform output cidrs_parameter is empty"),
    ],
)
def test_missing_or_empty_output_stops_before_building(deploy_harness, name, value, message):
    run, host, _ = deploy_harness
    outputs = {k: v for k, v in OUTPUTS.items() if k != name}
    if value is not _ABSENT:
        outputs[name] = value
    before = live(host)
    proc, calls = run(LECHUZA_TF_OUTPUTS=json.dumps(outputs))
    assert proc.returncode != 0
    assert message in proc.stderr
    if value != "":
        assert "github-vars.sh" in proc.stderr
    assert not calls
    assert live(host) == before


MOCKS = """#!/usr/bin/env python3
import json, os, sys
root = os.environ["MOCK_ROOT"]
name, args = os.path.basename(sys.argv[0]), sys.argv[1:]
record = [name, *args]
if name == "aws" and "--secret-string" in args:
    path = args[args.index("--secret-string") + 1].removeprefix("file://")
    record.append(json.load(open(path)))
with open(os.path.join(root, "calls.jsonl"), "a") as f:
    f.write(json.dumps(record) + "\\n")
state = json.load(open(os.path.join(root, "state.json")))
args = [a for a in args if not a.startswith("-chdir=")]
if name == "terraform" and os.environ.get("MOCK_TF_FAIL"):
    sys.exit("Error: No valid credential sources found")
if name == "terraform" and args == ["output", "-json"]:
    print(json.dumps(state))
elif name == "gh" and args[:2] == ["repo", "view"]:
    print("owner/repo")
elif name not in ("gh", "aws", "docker", "git"):
    sys.exit("unexpected: " + repr(sys.argv))
"""


@pytest.fixture(name="terraform_state")
def make_terraform_state(tmp_path):
    """terraform, gh, aws, docker and git on PATH that read a fake state and record calls."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command in ("terraform", "gh", "aws", "docker", "git"):
        (bin_dir / command).write_text(MOCKS)
        (bin_dir / command).chmod(0o755)

    def run(state, args, **env):
        (tmp_path / "state.json").write_text(json.dumps(state))
        (tmp_path / "calls.jsonl").write_text("")
        environ = {k: v for k, v in os.environ.items() if k != "LECHUZA_TF_OUTPUTS"}
        proc = subprocess.run(  # noqa: S603 - local scripts against local doubles
            ["/bin/bash", *args],
            cwd=ROOT,
            env={
                **environ,
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "MOCK_ROOT": str(tmp_path),
                **env,
            },
            text=True,
            capture_output=True,
            check=False,
        )
        calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
        return proc, calls

    return run


def state_of(**values):
    return {name: {"value": value, "sensitive": False} for name, value in values.items()}


def lib(script):
    return ["-c", f"set -euo pipefail; source infra/aws/lib.sh; {script}", "_"]


@pytest.mark.parametrize(("value", "ok"), [("example", True), ("", False)])
def test_tf_out_from_terraform_treats_empty_as_ci_does(terraform_state, value, ok):
    proc, _ = terraform_state(state_of(site=value), lib("tf_out site"))
    if ok:
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout == "example\n"
    else:
        assert proc.returncode != 0
        assert "terraform output site is empty" in proc.stderr


def test_tf_load_reads_terraform_once(terraform_state):
    script = 'tf_load a b; echo "$(tf_out a) $(tf_out b) $(tf_out_or c fallback) $(tf_out_or d x)"'
    proc, calls = terraform_state(state_of(a="1", b="2", d=""), lib(script))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "1 2 fallback \n"
    assert "terraform output c is not set" in proc.stderr
    assert [call for call in calls if call[0] == "terraform"] == [
        ["terraform", f"-chdir={ROOT}/infra/aws/terraform", "output", "-json"]
    ]


@pytest.mark.parametrize("source", ["state", "LECHUZA_TF_OUTPUTS"])
def test_tf_load_names_every_missing_or_empty_output(terraform_state, source):
    values = {"a": "", "c": "3"}
    env = {"LECHUZA_TF_OUTPUTS": json.dumps(values)} if source == "LECHUZA_TF_OUTPUTS" else {}
    proc, _ = terraform_state(state_of(**values), lib("tf_load a b c; echo loaded"), **env)
    assert proc.returncode != 0
    assert "loaded" not in proc.stdout
    assert "error: terraform output a is empty" in proc.stderr
    assert (
        f"error: terraform output b is missing from {'the state' if source == 'state' else source}"
        in proc.stderr
    )
    hint = "run terraform apply" if source == "state" else "run infra/aws/github-vars.sh"
    assert hint in proc.stderr
    assert "output c" not in proc.stderr


def test_tf_out_prints_values_as_terraform_raw_does(terraform_state):
    outputs = {"flag": True, "off": False, "n": 20, "f": 1.5, "l": ["x", "y"]}
    script = 'tf_load flag off n f l; for n in flag off n f l; do tf_out "$n"; done'
    proc, _ = terraform_state({}, lib(script), LECHUZA_TF_OUTPUTS=json.dumps(outputs))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == ["true", "false", "20", "1.5", '["x", "y"]']


def test_tf_out_refuses_a_name_tf_load_did_not_check(terraform_state):
    proc, _ = terraform_state(state_of(a="1", b="2"), lib('tf_load a; echo "$(tf_out b)"'))
    assert "error: tf_out b: add b to the script's tf_load" in proc.stderr
    assert proc.stdout == "\n"


def test_an_exported_tf_outputs_does_not_reach_child_processes(terraform_state):
    script = "tf_load a; python3 -c 'import os; print(\"TF_OUTPUTS\" in os.environ)'"
    proc, _ = terraform_state(state_of(a="secret"), lib(script), TF_OUTPUTS="stale")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "False\n"


@pytest.mark.parametrize("outputs", ["{not json", "[1, 2]"])
def test_tf_load_rejects_outputs_that_are_not_an_object(terraform_state, outputs):
    proc, _ = terraform_state({}, lib("tf_load a"), LECHUZA_TF_OUTPUTS=outputs)
    assert proc.returncode != 0
    assert proc.stderr.strip() == (
        "error: LECHUZA_TF_OUTPUTS is not a JSON object of Terraform outputs; "
        "rerun infra/aws/github-vars.sh (docs/DEPLOY.md)"
    )


def _put_secrets_state(**overrides):
    state = state_of(region="us-test-1", api_secret_id="api-secret")
    state["database_url"] = {"value": "postgresql://db", "sensitive": True}
    for name, value in overrides.items():
        if value is None:
            state.pop(name)
        else:
            state[name] = {"value": value, "sensitive": False}
    return state


def test_put_secrets_reads_the_state_even_with_the_actions_copy_set(terraform_state, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("LECHUZA_AGENT_KEY=agent\n")
    copy = json.dumps({"region": "us-test-1", "api_secret_id": "api-secret"})
    proc, calls = terraform_state(
        _put_secrets_state(),
        ["infra/aws/put-secrets.sh", str(env_file)],
        LECHUZA_TF_OUTPUTS=copy,
    )
    assert proc.returncode == 0, proc.stderr
    (put,) = [call for call in calls if call[0] == "aws"]
    assert put[1:3] == ["secretsmanager", "put-secret-value"]
    assert put[put.index("--region") + 1] == "us-test-1"
    assert put[put.index("--secret-id") + 1] == "api-secret"
    assert put[-1] == {"DATABASE_URL": "postgresql://db", "LECHUZA_AGENT_KEY": "agent"}
    assert "postgresql://db" not in proc.stdout + proc.stderr


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"database_url": None}, "terraform output database_url is missing from the state"),
        ({"database_url": ""}, "terraform output database_url is empty"),
        ({"api_secret_id": None}, "terraform output api_secret_id is missing from the state"),
    ],
)
def test_put_secrets_writes_nothing_without_its_outputs(
    terraform_state, tmp_path, override, message
):
    env_file = tmp_path / ".env"
    env_file.write_text("LECHUZA_AGENT_KEY=agent\n")
    proc, calls = terraform_state(
        _put_secrets_state(**override), ["infra/aws/put-secrets.sh", str(env_file)]
    )
    assert proc.returncode != 0
    assert message in proc.stderr
    assert not [call for call in calls if call[0] == "aws"]


def _declared_outputs():
    return {
        name
        for tf in (ROOT / "infra/aws/terraform").glob("*.tf")
        for name in re.findall(r'^output "([^"]+)"', tf.read_text(), re.MULTILINE)
    }


@pytest.mark.parametrize(
    ("missing", "allow", "ok"),
    [(None, "", True), ("ecr_caddy", "", False), ("ecr_caddy", "ecr_caddy ecr_edge", True)],
)
def test_github_vars_refuses_a_state_without_every_declared_output(
    terraform_state, missing, allow, ok
):
    declared = _declared_outputs()
    assert "ecr_caddy" in declared
    state = {
        name: {"value": "v", "sensitive": name == "database_url"}
        for name in declared
        if name != missing
    }
    # Left in the state by a configuration that still declared it.
    state["allowed_cidrs"] = {"value": "192.0.2.1/32", "sensitive": False}
    # A stale Actions copy in the shell must not be what gets published.
    proc, calls = terraform_state(
        state,
        ["infra/aws/github-vars.sh"],
        LECHUZA_TF_OUTPUTS=json.dumps({"region": "old"}),
        ALLOW_MISSING=allow,
    )
    sets = [call for call in calls if call[:3] == ["gh", "variable", "set"]]
    if ok:
        assert proc.returncode == 0, proc.stderr
        assert len([call for call in calls if call[0] == "terraform"]) == 1
        names = [call[3] for call in sets]
        assert names == ["AWS_DEPLOY_ROLE_ARN", "AWS_REGION", "LECHUZA_TF_OUTPUTS"]
        assert all(call[call.index("--body") + 1] for call in sets)
        published = json.loads(sets[2][sets[2].index("--body") + 1])
        assert "database_url" not in published
        assert "allowed_cidrs" not in published
        assert published["region"] == "v"
        if missing:
            assert "ecr_caddy" not in published
            assert "note: publishing without ecr_caddy (ALLOW_MISSING)" in proc.stderr
        else:
            assert published["ecr_caddy"] == "v"
    else:
        assert proc.returncode != 0
        assert "the Terraform state has no ecr_caddy; run terraform apply first" in proc.stderr
        assert "ALLOW_MISSING" in proc.stderr
        assert not sets


def test_github_vars_reports_a_terraform_failure_plainly(terraform_state):
    proc, calls = terraform_state({}, ["infra/aws/github-vars.sh"], MOCK_TF_FAIL="1")
    assert proc.returncode != 0
    assert "error: could not read the Terraform outputs" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not [call for call in calls if call[:3] == ["gh", "variable", "set"]]


@pytest.mark.parametrize(
    ("script", "missing"),
    [
        ("infra/aws/migrate-data.sh", "worker_secret_id"),
        ("infra/aws/migrate-data.sh", "instance_id"),
        ("infra/edge/build.sh", "ecr_edge"),
    ],
)
def test_scripts_stop_before_doing_anything_without_their_outputs(terraform_state, script, missing):
    values = dict.fromkeys(
        ("region", "bucket", "worker_secret_id", "site", "instance_id", "ecr_edge"), "v"
    )
    del values[missing]
    proc, calls = terraform_state(state_of(**values), [script])
    assert proc.returncode != 0
    assert f"terraform output {missing} is missing from the state" in proc.stderr
    assert [call[0] for call in calls] == ["terraform"]


def _workflow_repo_step():
    workflow = yaml.safe_load((ROOT / ".github/workflows/deploy.yml").read_text())
    return next(s for s in workflow["jobs"]["images"]["steps"] if s.get("id") == "repo")


GITHUB_VARS_HINT = "then run infra/aws/github-vars.sh (docs/DEPLOY.md)"


@pytest.mark.parametrize(
    ("outputs", "annotation"),
    [
        ({"ecr_caddy": "example.registry/app/caddy"}, None),
        (
            {"ecr_api": "x"},
            "::error title=ecr_caddy::terraform output ecr_caddy is missing from"
            f" LECHUZA_TF_OUTPUTS; apply the Terraform that adds it, {GITHUB_VARS_HINT}",
        ),
        (
            {"ecr_caddy": None},
            "::error title=ecr_caddy::terraform output ecr_caddy is missing from"
            f" LECHUZA_TF_OUTPUTS; apply the Terraform that adds it, {GITHUB_VARS_HINT}",
        ),
        ({"ecr_caddy": ""}, "::error title=ecr_caddy::terraform output ecr_caddy is empty"),
        (
            "{truncated",
            "::error title=ecr_caddy::LECHUZA_TF_OUTPUTS is not a JSON object of Terraform"
            " outputs; rerun infra/aws/github-vars.sh (docs/DEPLOY.md)",
        ),
        (
            None,
            "::error title=LECHUZA_TF_OUTPUTS not set::The repository variable"
            " LECHUZA_TF_OUTPUTS is empty or unset. Run infra/aws/github-vars.sh (docs/DEPLOY.md).",
        ),
    ],
)
def test_workflow_names_a_missing_repository_output(tmp_path, outputs, annotation):
    step = _workflow_repo_step()
    github_output = tmp_path / "out"
    github_output.write_text("")
    if outputs is None:
        variable = ""
    elif isinstance(outputs, str):
        variable = outputs
    else:
        variable = json.dumps(outputs)
    # As GitHub Actions runs a step's shell: bash --noprofile --norc -eo pipefail.
    proc = subprocess.run(  # noqa: S603 - the workflow's own step, run locally
        ["/bin/bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        cwd=ROOT,
        env={
            **os.environ,
            "LECHUZA_TF_OUTPUTS": variable,
            "KEY": "ecr_caddy",
            "GITHUB_OUTPUT": str(github_output),
        },
        text=True,
        capture_output=True,
        check=False,
    )
    if annotation is None:
        assert proc.returncode == 0, proc.stderr
        assert github_output.read_text() == "repo=example.registry/app/caddy\n"
    else:
        assert proc.returncode == 1
        assert proc.stdout.splitlines() == [annotation]
        assert github_output.read_text() == ""


def _workflow(name):
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text())


def test_only_an_approved_job_can_write_the_edge_repository():
    # Sites pull and run whatever stable names, beside the camera credentials.
    release = _workflow("release-edge.yml")["jobs"]["release"]
    assert release["environment"] == "edge-release"
    assert release["needs"] == "check"
    assert "needs.check.outputs.ready == '1'" in release["if"]
    push = next(s for s in release["steps"] if s.get("name") == "Build and push")
    assert ":stable" in push["with"]["tags"]

    # No other job of either workflow signs in to AWS with the release role or names the gate.
    check = _workflow("release-edge.yml")["jobs"]["check"]
    assert "environment" not in check
    assert check["permissions"].get("id-token") is None
    deploy = (ROOT / ".github/workflows/deploy.yml").read_text()
    assert "edge" not in deploy.replace("release-edge.yml", "").replace("edge sites", "")

    tf = (ROOT / "infra/aws/terraform/github.tf").read_text()
    deploy_policy = tf[tf.index('"github_deploy" {') : tf.index("# --- Edge release")]
    assert "aws_ecr_repository.edge" not in deploy_policy
    trust = tf[tf.index('"github_edge_release_assume"') : tf.index('"github_edge_release" {')]
    subjects = re.findall(r'values\s*=\s*\["(repo:[^"]+)"\]', trust)
    assert subjects == ["repo:${var.github_repo}:environment:edge-release"]


def test_the_deploy_run_is_named_after_the_commit_it_deploys():
    # release-edge.yml reads the commit from the name.
    run_name = _workflow("deploy.yml")["run-name"]
    assert run_name == "Deploy ${{ github.event.workflow_run.head_sha || github.sha }}"


def _resolve_release_commit(tmp, title, given):
    steps = _workflow("release-edge.yml")["jobs"]["check"]["steps"]
    step = next(s for s in steps if s.get("id") == "sha")
    out = tmp / "out"
    out.write_text("")
    proc = subprocess.run(  # noqa: S603 - the workflow's own step
        ["/bin/bash", "-euo", "pipefail", "-c", step["run"]],
        cwd=ROOT,
        env={**os.environ, "TITLE": title, "GIVEN": given, "GITHUB_OUTPUT": str(out)},
        text=True,
        capture_output=True,
        check=False,
    )
    return proc, out.read_text()


@pytest.mark.parametrize(
    ("title", "given", "ok"),
    [
        ("Deploy {head}", "", True),
        ("", "{head}", True),
        ("Deploy main", "", False),
        ("Deploy {head}; echo x", "", False),
        ("Deploy " + "0" * 40, "", False),  # 40 hex digits, but no commit of this branch
    ],
)
def test_the_release_takes_only_a_full_commit_of_the_branch(tmp_path, title, given, ok):
    head = subprocess.run(
        ["/usr/bin/git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True
    ).stdout.strip()
    proc, out = _resolve_release_commit(tmp_path, title.format(head=head), given.format(head=head))
    if ok:
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert out == f"sha={head}\n"
    else:
        assert proc.returncode != 0
        assert out == ""


GH_ENV = """#!/usr/bin/env python3
import json, os, sys
root = os.environ["MOCK_ROOT"]
args = sys.argv[1:]
with open(os.path.join(root, "gh.jsonl"), "a") as f:
    stdin = sys.stdin.read() if "--input" in args else ""
    f.write(json.dumps({"args": args, "stdin": stdin}) + "\\n")
if args[:2] == ["repo", "view"]:
    print("owner/repo")
elif args[:2] == ["api", "user"]:
    print("42")
elif args[1:2] == ["repos/owner/repo/environments/edge-release"]:
    if os.environ.get("MOCK_ENV_EXISTS"):
        print("1")
    else:
        sys.exit(1)
elif args[1:2] == ["repos/owner/repo/environments/edge-release/deployment-branch-policies"]:
    print(os.environ.get("MOCK_BRANCHES", ""))
"""


@pytest.mark.parametrize("exists", [False, True])
def test_github_environment_requires_a_reviewer_and_only_main(tmp_path, exists):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(GH_ENV)
    (bin_dir / "gh").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "MOCK_ROOT": str(tmp_path)}
    if exists:
        env |= {"MOCK_ENV_EXISTS": "1", "MOCK_BRANCHES": "main"}
    proc = subprocess.run(
        ["/bin/bash", "infra/aws/github-environment.sh"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    calls = [json.loads(line) for line in (tmp_path / "gh.jsonl").read_text().splitlines()]
    writes = [c for c in calls if "-X" in c["args"]]
    if exists:
        assert not writes
        assert "left as it is" in proc.stdout
        return
    put, post = writes
    assert put["args"][:4] == ["api", "-X", "PUT", "repos/owner/repo/environments/edge-release"]
    body = json.loads(put["stdin"])
    assert body["reviewers"] == [{"type": "User", "id": 42}]
    assert body["deployment_branch_policy"] == {
        "protected_branches": False,
        "custom_branch_policies": True,
    }
    assert post["args"][:3] == ["api", "-X", "POST"]
    assert "name=main" in post["args"]

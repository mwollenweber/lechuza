"""Exercise the edge site's automatic update with doubles for docker, crontab and sleep."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EDGE_DIR = ROOT / "infra/edge"
ECR_IMAGE = "123456789012.dkr.ecr.us-east-1.amazonaws.com/lechuza/edge:stable"
OLD = "sha256:" + "a" * 64
NEW = "sha256:" + "b" * 64

# A docker double: answers from state.json, records each call in calls.jsonl.
DOCKER = """#!/usr/bin/env python3
import json, os, pathlib, sys
root = pathlib.Path(os.environ["MOCK_ROOT"])
state = json.loads((root / "state.json").read_text())
args = sys.argv[1:]
with (root / "calls.jsonl").open("a") as f:
    f.write(json.dumps({"args": args, "EDGE_IMAGE": os.environ.get("EDGE_IMAGE")}) + "\\n")

def save():
    (root / "state.json").write_text(json.dumps(state))

if args[:1] == ["compose"]:
    rest = args[1:]
    if rest[:1] == ["ps"]:
        if "--status" in rest:
            status = rest[rest.index("--status") + 1]
            print(state["container"] if state.get(status) else "")
        else:
            print(state["container"])
    elif rest[:1] == ["up"]:
        state["running"] = True
        state["container"] = "c%d" % (int(state["container"][1:]) + 1)
        save()
elif args[:1] == ["inspect"]:
    fmt = args[args.index("--format") + 1]
    if fmt == "{{.Image}}":
        print(state["running_image"])
    else:
        health = state["health"]
        # The last answer repeats: a container stays in its final state.
        print((health.pop(0) if len(health) > 1 else health[0]) if health else "starting 0")
        save()
elif args[:2] == ["image", "inspect"]:
    print(state["pulled"])
elif args[:1] == ["run"]:
    print("password")
elif args[:1] == ["info"]:
    if (root / "stopped").exists() or (root / "half").exists():
        sys.exit(1)
    if "--format" in args:
        print(state.get("docker_host", "colima"))
sys.exit(0)
"""
CRONTAB = """#!/bin/sh
f="$MOCK_ROOT/crontab"
if [ "$1" = "-l" ]; then
  [ -f "$f" ] && cat "$f"
  exit 0
fi
cat >"$f"
"""
# Doubles for a Mac. vm.json is the VM's real size and vm.log what changes it.
# Like Colima 0.10.3, `colima list` shows the disk size last asked for (asked),
# and a start resizes the disk only to more than that, and is ignored while the
# VM runs (no "stopped" file). A start cut short leaves it running without Docker
# ("half"), which only a stop clears.
MAC = {
    "uname": "#!/bin/sh\necho Darwin\n",
    "sysctl": "#!/bin/sh\necho 18\n",
    "df": """#!/bin/sh
echo "Filesystem 1024-blocks Used Available Capacity Mounted"
echo "/dev/disk 1 1 $(($(cat "$MOCK_ROOT/mac_free") * 1048576)) 1% /"
""",
    "du": """#!/bin/sh
case "$2" in
  */datadisk) echo "$(($(cat "$MOCK_ROOT/vm_used") * 1048576)) $2" ;;
  *) echo "2097152 $2" ;;
esac
""",
    "brew": """#!/bin/sh
case "$*" in
  "services list") echo "colima $(cat "$MOCK_ROOT/service") mjw" ;;
  *)
    echo "brew $*" >>"$MOCK_ROOT/vm.log"
    [ ! -f "$MOCK_ROOT/no_$2" ] || exit 1
    # Loaded; whether its own start of the VM then works is another matter.
    [ "$2" != start ] || [ -f "$MOCK_ROOT/dead_service" ] || [ -f "$MOCK_ROOT/broken" ] ||
      rm -f "$MOCK_ROOT/stopped"
    ;;
esac
""",
    "colima": """#!/usr/bin/env python3
import json, os, pathlib, signal, sys
root = pathlib.Path(os.environ["MOCK_ROOT"])
vm = json.loads((root / "vm.json").read_text())
asked = root / "asked"
known = int(asked.read_text()) if asked.exists() else vm["disk"]
args = sys.argv[1:]
if args[0] == "list":
    print(json.dumps({"name": "other", "cpus": 1, "disk": 2**30}, separators=(",", ":")))
    print(json.dumps({"name": "default", **vm, "disk": known}, separators=(",", ":")))
    sys.exit(0)
with (root / "vm.log").open("a") as f:
    f.write(" ".join(["colima", *args]) + "\\n")
if args[0] == "stop":
    left = int((root / "no_vm_stop").read_text()) if (root / "no_vm_stop").exists() else 0
    if left:
        (root / "no_vm_stop").write_text(str(left - 1))
        (root / "half").touch()  # Docker is stopped before the VM is
        if (root / "cut").exists():
            (root / "cut").unlink()
            os.kill(os.getppid(), signal.SIGHUP)
        sys.exit(1)
    (root / "stopped").touch()
    (root / "half").unlink(missing_ok=True)
if args[0] == "start" and not (root / "stopped").exists():
    sys.exit(0)
if args[0] == "start" and (root / "broken").exists():
    sys.exit(1)
if args[0] == "start" and (root / "interrupt").exists():
    (root / "interrupt").unlink()
    (root / "stopped").unlink()
    (root / "half").touch()
    os.kill(os.getppid(), signal.SIGHUP)
    sys.exit(1)
if args[0] == "start" and "--cpu" in args:
    cpus = int(args[args.index("--cpu") + 1])
    disk = int(args[args.index("--disk") + 1]) * 2**30
    if disk > known and not (root / "fixed_disk").exists():
        vm["disk"] = disk  # before the VM starts, so also when it then does not
    started = not (root / "refuse").exists() or cpus != int((root / "refuse").read_text())
    if started:
        (root / "stopped").unlink()
        vm["cpus"] = cpus
        asked.write_text(str(disk))
    (root / "vm.json").write_text(json.dumps(vm))
    sys.exit(0 if started else 1)
""",
    "limactl": """#!/usr/bin/env python3
import json, os, pathlib, sys
root = pathlib.Path(os.environ["MOCK_ROOT"])
assert sys.argv[1:] == ["disk", "list", "--json"]
assert os.environ["LIMA_HOME"].endswith("/.colima/_lima")
if (root / "no_lima").exists():
    sys.exit(1)
size = json.loads((root / "vm.json").read_text())["disk"]
print(json.dumps({"name": "colima-other", "size": 2**30}, separators=(",", ":")))
print(json.dumps({"name": "colima", "size": size, "format": "raw"}, separators=(",", ":")))
""",
}


@dataclass
class Site:
    """A site directory with its doubles."""

    dir: Path
    root: Path
    env: dict[str, str]

    def state(self, **values: object) -> None:
        """Set what the docker double answers."""
        base: dict[str, object] = {
            "running": True,
            "container": "c1",
            "running_image": OLD,
            "pulled": OLD,
            "health": [],
        }
        (self.root / "state.json").write_text(json.dumps({**base, **values}))

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run a script of the site directory."""
        return subprocess.run(  # noqa: S603 - our own scripts, fixed arguments
            [str(self.dir / args[0]), *args[1:]],
            cwd=self.dir,
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )

    def calls(self) -> list[dict[str, object]]:
        """Every docker call, in order."""
        path = self.root / "calls.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def ups(self) -> list[object]:
        """The EDGE_IMAGE each ``docker compose up`` ran with."""
        return [c["EDGE_IMAGE"] for c in self.calls() if c["args"][:2] == ["compose", "up"]]

    def previous(self) -> str:
        """The tag this site keeps its previous image under, as update.sh derives it."""
        out = subprocess.run(
            ["/usr/bin/cksum"], input=str(self.dir), capture_output=True, text=True, check=True
        )
        return f"lechuza-edge:previous-{out.stdout.split()[0]}"

    def log(self) -> str:
        """The automatic update's log."""
        path = self.dir / "autoupdate.log"
        return path.read_text() if path.exists() else ""


@pytest.fixture(name="site")
def make_site(tmp_path: Path) -> Site:
    """A site directory as ``edge.sh setup`` leaves it, with an ECR image."""
    root = tmp_path / "mock"
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True)
    for name, body in (("docker", DOCKER), ("crontab", CRONTAB), ("sleep", "#!/bin/sh\n")):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    directory = tmp_path / "site"
    directory.mkdir()
    for name in ("update.sh", "edge.sh", "compose.yml"):
        shutil.copy2(EDGE_DIR / name, directory / name)
    (directory / ".env").write_text(f"EDGE_IMAGE={ECR_IMAGE}\nLECHUZA_AGENT_KEY=k\n")
    (directory / ".env").chmod(0o600)
    (directory / "pull.env").write_text(
        "ECR_REGION=us-east-1\nECR_ACCESS_KEY_ID=AKIDTEST\nECR_SECRET_ACCESS_KEY=s\n"
    )
    (directory / "edge.yaml").write_text("cameras: []\n")
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "MOCK_ROOT": str(root),
        "HOME": str(tmp_path),
    }
    created = Site(dir=directory, root=root, env=env)
    created.state()
    return created


def test_an_edge_already_on_the_latest_image_is_left_alone(site: Site) -> None:
    result = site.run("update.sh", "--auto")
    assert result.returncode == 0, result.stdout + result.stderr
    assert site.ups() == []
    assert f"up to date: {OLD}" in site.log()


def test_a_stopped_edge_is_never_started(site: Site) -> None:
    # Stopped by hand, or retired when the site moved: two boxes must not post the same cameras.
    site.state(running=False, pulled=NEW)
    assert site.run("update.sh", "--auto").returncode == 0
    assert site.ups() == []
    assert not any(c["args"][:2] == ["compose", "pull"] for c in site.calls())
    assert "never starts it" in site.log()


def test_a_new_image_that_comes_up_healthy_stays(site: Site) -> None:
    site.state(pulled=NEW, health=["starting 0", "starting 0", "healthy 0"])
    result = site.run("update.sh", "--auto")
    assert result.returncode == 0, site.log()
    assert site.ups() == [None]  # the image .env names
    tagged = [c["args"] for c in site.calls() if c["args"][:1] == ["tag"]]
    assert tagged == [["tag", OLD, site.previous()]]
    assert f"updated: {NEW} stayed healthy" in site.log()
    assert not (site.dir / ".hold").exists()
    assert not (site.dir / ".pending").exists()


def test_a_new_image_is_watched_for_the_whole_wait(site: Site) -> None:
    # Healthy at first, then restarted by its watchdog: cameras that send no
    # frames are only given up on minutes after the first healthy report.
    site.state(pulled=NEW, health=["healthy 0"] * 5 + ["starting 1"])
    result = site.run("update.sh", "--auto")
    assert result.returncode == 1, site.log()
    assert site.ups() == [None, site.previous()]
    assert (site.dir / ".hold").read_text().strip() == NEW


def test_the_previous_image_is_kept_per_site(site: Site, tmp_path: Path) -> None:
    assert site.previous().startswith("lechuza-edge:previous-")
    other = Site(dir=tmp_path / "site2", root=site.root, env=site.env)
    assert other.previous() != site.previous()


def test_the_pull_key_is_not_on_a_command_line(site: Site) -> None:
    # Arguments show in `ps` to every user of the box; the environment does not.
    site.state(pulled=NEW, health=["healthy 0"])
    assert site.run("update.sh", "--auto").returncode == 0
    runs = [c["args"] for c in site.calls() if c["args"][:1] == ["run"]]
    assert len(runs) == 1
    assert not any("AKIDTEST" in arg or arg.endswith("=s") for arg in runs[0])
    assert "-e" in runs[0]
    assert "AWS_SECRET_ACCESS_KEY" in runs[0]
    assert any("@sha256:" in arg for arg in runs[0])  # the CLI image, by digest


@pytest.mark.parametrize(
    "health",
    [
        ["starting 0", "unhealthy 0"],
        ["starting 1"],  # the watchdog restarted it while starting
        ["starting 0"] * 40,  # never healthy within the wait
    ],
)
def test_a_new_image_that_fails_is_rolled_back_and_held(site: Site, health: list[str]) -> None:
    site.state(pulled=NEW, health=health)
    result = site.run("update.sh", "--auto")
    assert result.returncode == 1
    assert site.ups() == [None, site.previous()]
    assert (site.dir / ".hold").read_text().strip() == NEW
    assert "rolling back" in site.log()

    # The next hourly run skips the held image instead of trying it again.
    site.state(running_image=OLD, pulled=NEW, container="c3")
    calls = len(site.calls())
    assert site.run("update.sh", "--auto").returncode == 0
    assert all(c["args"][:2] != ["compose", "up"] for c in site.calls()[calls:])
    assert "failed its health check before" in site.log()


def test_a_new_image_is_marked_pending_before_it_starts(site: Site) -> None:
    # A run stopped during the watch must leave a trace the next run can find.
    site.state(pulled=NEW, health=["healthy 0"])
    (site.root / "bin" / "sleep").write_text(
        '#!/bin/sh\ncat "$PWD/.pending" >>"$MOCK_ROOT/pending-seen" 2>/dev/null\n'
    )
    assert site.run("update.sh", "--auto").returncode == 0, site.log()
    assert NEW in (site.root / "pending-seen").read_text()
    assert not (site.dir / ".pending").exists()


def test_an_interrupted_check_is_finished_by_the_next_run(site: Site) -> None:
    # Rebooted during the watch: Docker restarted the new image, unchecked.
    (site.dir / ".pending").write_text(NEW + "\n")
    site.state(running_image=NEW, pulled=NEW, health=["healthy 0"])
    result = site.run("update.sh", "--auto")
    assert result.returncode == 0, site.log()
    assert "checking it again" in site.log()
    assert site.ups() == []
    assert not any(c["args"][:2] == ["compose", "pull"] for c in site.calls())
    assert not (site.dir / ".pending").exists()


def test_an_interrupted_check_that_fails_rolls_back(site: Site) -> None:
    (site.dir / ".pending").write_text(NEW + "\n")
    site.state(running_image=NEW, pulled=NEW, health=["healthy 0", "starting 1"])
    assert site.run("update.sh", "--auto").returncode == 1
    assert site.ups() == [site.previous()]
    assert (site.dir / ".hold").read_text().strip() == NEW
    assert not (site.dir / ".pending").exists()


def test_a_rollback_stopped_halfway_is_finished(site: Site) -> None:
    # The image had failed and was held, but the run stopped before the previous one was back.
    (site.dir / ".pending").write_text(NEW + "\n")
    (site.dir / ".hold").write_text(NEW + "\n")
    site.state(running_image=NEW, pulled=NEW, health=["healthy 0"])
    assert site.run("update.sh", "--auto").returncode == 1
    assert site.ups() == [site.previous()]
    assert not any(
        c["args"][:1] == ["inspect"] and "{{.Image}}" not in c["args"] for c in site.calls()
    )
    assert not (site.dir / ".pending").exists()


def test_an_interrupted_check_of_an_image_that_keeps_restarting_rolls_back(site: Site) -> None:
    # Docker reports a crash-looping container as restarting, not running.
    (site.dir / ".pending").write_text(NEW + "\n")
    site.state(running=False, restarting=True, running_image=NEW, pulled=NEW)
    assert site.run("update.sh", "--auto").returncode == 1
    assert "keeps restarting" in site.log()
    assert site.ups() == [site.previous()]
    assert (site.dir / ".hold").read_text().strip() == NEW
    assert not (site.dir / ".pending").exists()


def test_a_restarting_edge_that_no_run_started_is_left_alone(site: Site) -> None:
    site.state(running=False, restarting=True, pulled=NEW)
    assert site.run("update.sh", "--auto").returncode == 0
    assert "not running" in site.log()
    assert site.ups() == []

    # Nor one that restarts on an image other than the one a run was checking.
    (site.dir / ".pending").write_text(NEW + "\n")
    assert site.run("update.sh", "--auto").returncode == 0
    assert "dropping .pending" in site.log()
    assert site.ups() == []
    assert not any(c["args"][:2] == ["compose", "pull"] for c in site.calls())


def test_a_stale_pending_mark_is_dropped(site: Site) -> None:
    # Someone put another image on the box since: the mark no longer applies.
    (site.dir / ".pending").write_text(NEW + "\n")
    site.state(running_image=OLD, pulled=OLD)
    assert site.run("update.sh", "--auto").returncode == 0, site.log()
    assert "dropping .pending" in site.log()
    assert f"up to date: {OLD}" in site.log()
    assert not (site.dir / ".pending").exists()


def test_a_newer_image_than_the_held_one_is_tried(site: Site) -> None:
    (site.dir / ".hold").write_text(NEW + "\n")
    newer = "sha256:" + "c" * 64
    site.state(pulled=newer, health=["healthy 0"])
    assert site.run("update.sh", "--auto").returncode == 0
    assert site.ups() == [None]
    assert not (site.dir / ".hold").exists()


def test_paused_and_local_builds_are_not_updated(site: Site) -> None:
    env = site.dir / ".env"
    env.write_text(env.read_text() + "AUTOUPDATE=off\n")
    site.state(pulled=NEW)
    assert site.run("update.sh", "--auto").returncode == 0
    assert site.calls() == []
    assert "AUTOUPDATE=off" in site.log()

    env.write_text("EDGE_IMAGE=lechuza-edge:local\nLECHUZA_AGENT_KEY=k\n")
    assert site.run("update.sh", "--auto").returncode == 0
    assert site.calls() == []
    assert "not an ECR image" in site.log()


def test_a_second_run_waits_for_the_first(site: Site) -> None:
    (site.dir / ".autoupdate.lock").mkdir()
    site.state(pulled=NEW)
    assert site.run("update.sh", "--auto").returncode == 0
    assert site.calls() == []
    assert "another update is running" in site.log()
    assert (site.dir / ".autoupdate.lock").is_dir()  # not ours to remove


def test_a_lock_left_by_a_run_that_is_gone_is_removed(site: Site) -> None:
    # A reboot or a kill skips the trap: the lock stays, naming a run that is gone.
    with subprocess.Popen(["/usr/bin/true"]) as gone:
        gone.wait()
    lock = site.dir / ".autoupdate.lock"
    lock.mkdir()
    (lock / "pid").write_text(f"{gone.pid}\n")
    site.state(pulled=NEW, health=["healthy 0"])
    assert site.run("update.sh", "--auto").returncode == 0, site.log()
    assert "removing a stale lock" in site.log()
    assert site.ups() == [None]
    assert not lock.exists()


def test_a_lock_held_by_a_running_update_is_kept(site: Site, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "update.sh").write_text("#!/bin/sh\n/bin/sleep 30\n")
    (other / "update.sh").chmod(0o755)
    with subprocess.Popen([str(other / "update.sh")]) as holder:  # noqa: S603 - our own script
        try:
            lock = site.dir / ".autoupdate.lock"
            lock.mkdir()
            (lock / "pid").write_text(f"{holder.pid}\n")
            site.state(pulled=NEW)
            assert site.run("update.sh", "--auto").returncode == 0
            assert site.calls() == []
            assert "another update is running" in site.log()
            assert (lock / "pid").exists()
        finally:
            holder.kill()


def test_a_finished_run_leaves_no_lock(site: Site) -> None:
    assert site.run("update.sh", "--auto").returncode == 0
    assert not (site.dir / ".autoupdate.lock").exists()


def test_autoupdate_on_and_off_edit_only_this_sites_cron_line(site: Site) -> None:
    other = "5 4 * * * /usr/bin/true\n"
    (site.root / "crontab").write_text(other)
    result = site.run("edge.sh", "autoupdate", "on")
    assert result.returncode == 0, result.stderr
    lines = (site.root / "crontab").read_text().splitlines()
    assert lines[0] == other.strip()
    minute, hour, *_ = lines[1].split()
    assert 0 <= int(minute) < 60
    assert hour == "*"
    assert f"'{site.dir}/update.sh' --auto" in lines[1]

    # Turning it on again does not add a second line.
    assert site.run("edge.sh", "autoupdate", "on").returncode == 0
    assert len((site.root / "crontab").read_text().splitlines()) == 2
    assert "autoupdate: on" in site.run("edge.sh", "autoupdate", "status").stdout

    assert site.run("edge.sh", "autoupdate", "off").returncode == 0
    assert (site.root / "crontab").read_text() == other
    assert "autoupdate: off" in site.run("edge.sh", "autoupdate", "status").stdout


def test_a_site_whose_path_starts_like_anothers_keeps_its_cron_line(
    site: Site, tmp_path: Path
) -> None:
    # /x/site must not match /x/site2's line.
    longer = tmp_path / "site2"
    shutil.copytree(site.dir, longer)
    second = Site(dir=longer, root=site.root, env=site.env)
    assert second.run("edge.sh", "autoupdate", "on").returncode == 0
    assert site.run("edge.sh", "autoupdate", "on").returncode == 0
    lines = (site.root / "crontab").read_text().splitlines()
    assert len(lines) == 2
    assert "autoupdate: on" in second.run("edge.sh", "autoupdate", "status").stdout

    assert site.run("edge.sh", "autoupdate", "off").returncode == 0
    lines = (site.root / "crontab").read_text().splitlines()
    assert len(lines) == 1
    assert lines[0].endswith(str(longer))
    assert "autoupdate: on" in second.run("edge.sh", "autoupdate", "status").stdout
    assert "autoupdate: off" in site.run("edge.sh", "autoupdate", "status").stdout


def test_a_path_cron_cannot_quote_is_refused(site: Site, tmp_path: Path) -> None:
    odd = tmp_path / "50%site"
    shutil.copytree(site.dir, odd)
    result = Site(dir=odd, root=site.root, env=site.env).run("edge.sh", "autoupdate", "on")
    assert result.returncode != 0
    assert "cron cannot run it" in result.stderr
    assert not (site.root / "crontab").exists()


def test_autoupdate_needs_an_ecr_image(site: Site) -> None:
    (site.dir / ".env").write_text("EDGE_IMAGE=lechuza-edge:local\nLECHUZA_AGENT_KEY=k\n")
    result = site.run("edge.sh", "autoupdate", "on")
    assert result.returncode != 0
    assert "not an ECR image" in result.stderr
    assert not (site.root / "crontab").exists()


def test_the_heartbeat_names_the_commit_the_image_was_built_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from edge.agent import REVISION_ENV, agent_version  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    monkeypatch.delenv(REVISION_ENV, raising=False)
    plain = agent_version()
    assert "+" not in plain
    monkeypatch.setenv(REVISION_ENV, "564c992")
    assert agent_version() == f"{plain}+564c992"
    assert os.environ[REVISION_ENV] == "564c992"


def _setup(site: Site, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - our own script, fixed arguments
        [str(EDGE_DIR / "edge.sh"), "setup", str(site.dir), *args],
        env=site.env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_local_build_deletes_what_older_builds_left(site: Site) -> None:
    result = _setup(site, "--build")

    assert result.returncode == 0, result.stderr
    calls = [c["args"] for c in site.calls()]
    build = next(i for i, args in enumerate(calls) if args[:1] == ["build"])
    prunes = [(i, args) for i, args in enumerate(calls) if "prune" in args]
    assert [args for _, args in prunes] == [
        ["image", "prune", "-f"],
        ["builder", "prune", "-f", "--filter", "until=24h"],
    ]
    assert all(i > build for i, _ in prunes)


def test_clean_deletes_images_and_cache_but_never_volumes(site: Site) -> None:
    result = site.run("edge.sh", "clean")

    assert result.returncode == 0, result.stderr
    prunes = [c["args"] for c in site.calls() if "prune" in c["args"]]
    assert prunes == [["image", "prune", "-f"], ["builder", "prune", "-f"]]
    assert not any("volume" in str(arg) for c in site.calls() for arg in c["args"])


@pytest.fixture(name="mac")
def make_mac(site: Site) -> Site:
    """The site on an 18-CPU Mac whose Colima VM is the front gate's: 12 CPUs, 60 GB."""
    for name, body in MAC.items():
        path = site.root / "bin" / name
        path.write_text(body)
        path.chmod(0o755)
    (site.root / "vm.json").write_text(json.dumps({"cpus": 12, "disk": 60 * 2**30}))
    (site.root / "mac_free").write_text("300")
    (site.root / "service").write_text("none")
    (site.root / "vm_used").write_text("60")
    disk = site.dir.parent / ".colima/_lima/_disks/colima/datadisk"
    disk.parent.mkdir(parents=True)
    disk.touch()
    return site


def _vm(site: Site) -> tuple[int, int]:
    vm = json.loads((site.root / "vm.json").read_text())
    return vm["cpus"], vm["disk"] // 2**30


def _vm_log(site: Site) -> list[str]:
    path = site.root / "vm.log"
    return path.read_text().splitlines() if path.exists() else []


def test_setup_grows_a_small_vm_once(mac: Site) -> None:
    first = _setup(mac)
    assert first.returncode == 0, first.stderr
    assert _vm(mac) == (18, 150)
    log = _vm_log(mac)
    assert log == ["colima stop -p default", "colima start -p default --cpu 18 --disk 150"]

    assert _setup(mac).returncode == 0
    assert _vm_log(mac) == log


# "stopped": loaded, but it found the VM up already and has no process of its own.
@pytest.mark.parametrize("status", ["started", "stopped"])
def test_a_vm_run_by_the_login_service_is_handed_back_to_it(mac: Site, status: str) -> None:
    (mac.root / "service").write_text(status)
    result = _setup(mac)
    assert result.returncode == 0
    assert "does not start at login" not in result.stderr
    assert _vm_log(mac) == [
        "brew services stop colima",
        "colima stop -p default",
        "colima start -p default --cpu 18 --disk 150",
        "colima stop -p default",
        "brew services start colima",
    ]


def test_a_vm_that_will_not_start_bigger_goes_back(mac: Site) -> None:
    (mac.root / "refuse").write_text("18")
    result = _setup(mac)
    assert result.returncode == 0, result.stderr
    assert "going back to 12 and 60" in result.stderr
    assert _vm(mac) == (12, 150)  # the disk grew before the start and cannot shrink
    assert _vm_log(mac)[-1] == "colima start -p default --cpu 12 --disk 60"


@pytest.mark.parametrize(
    ("settings", "mac_free", "size"),
    [
        ("VM_CPUS=14\nVM_DISK_GB=100\n", 300, (14, 100)),
        ("VM_CPUS=64\n", 300, (18, 150)),  # no more than the Mac has
        ("VM_CPUS=0\nVM_DISK_GB=0\n", 300, (12, 60)),
        ("VM_CPUS=4\nVM_DISK_GB=20\n", 300, (12, 60)),  # never smaller
        ("", 70, (18, 110)),  # leaves the Mac 20 GB
        ("", 5, (18, 60)),
    ],
)
def test_the_vm_size_follows_the_site_and_the_mac(
    mac: Site, settings: str, mac_free: int, size: tuple[int, int]
) -> None:
    with (mac.dir / ".env").open("a") as env:
        env.write(settings)
    (mac.root / "mac_free").write_text(str(mac_free))
    assert _setup(mac).returncode == 0
    assert _vm(mac) == size


def test_docker_outside_colima_is_left_alone(mac: Site) -> None:
    mac.state(docker_host="docker-desktop")
    assert _setup(mac).returncode == 0
    assert _vm_log(mac) == []


def test_the_login_service_comes_back_when_the_vm_never_starts(mac: Site) -> None:
    (mac.root / "service").write_text("started")
    (mac.root / "broken").touch()
    result = _setup(mac)
    assert result.returncode == 1
    assert "the edge is down" in result.stderr
    assert _vm_log(mac)[-1] == "brew services start colima"


def test_the_login_service_comes_back_after_an_interrupted_resize(mac: Site) -> None:
    (mac.root / "service").write_text("started")
    (mac.root / "interrupt").touch()
    assert _setup(mac).returncode == 1
    assert _vm_log(mac) == [
        "brew services stop colima",
        "colima stop -p default",
        "colima start -p default --cpu 18 --disk 150",
        "brew services stop colima",
        "colima stop -p default",
        "colima start -p default --cpu 12 --disk 60",
        "brew services start colima",
    ]
    assert not (mac.dir / ".vm-tried").exists()  # the next setup tries again


@pytest.mark.parametrize(("used", "disk"), [(10, 60), (40, 90)])
def test_the_disk_limit_counts_what_the_vm_has_not_written_yet(
    mac: Site, used: int, disk: int
) -> None:
    (mac.root / "mac_free").write_text("70")
    (mac.root / "vm_used").write_text(str(used))
    assert _setup(mac).returncode == 0
    assert _vm(mac) == (18, disk)


def test_a_vm_disk_that_is_not_found_counts_as_empty(mac: Site) -> None:
    (mac.dir.parent / ".colima/_lima/_disks/colima/datadisk").unlink()
    (mac.root / "mac_free").write_text("100")
    assert _setup(mac).returncode == 0
    assert _vm(mac) == (18, 80)


@pytest.mark.parametrize("trouble", ["fixed_disk", "refuse"])
def test_a_size_the_vm_did_not_reach_is_reported_and_tried_once(mac: Site, trouble: str) -> None:
    (mac.root / trouble).write_text("18")
    first = _setup(mac)
    assert first.returncode == 0, first.stderr
    assert "the VM was not grown" in first.stderr
    log = _vm_log(mac)

    second = _setup(mac)
    assert second.returncode == 0
    assert "could not be grown" in second.stderr
    assert _vm_log(mac) == log

    (mac.root / trouble).unlink()
    with (mac.dir / ".env").open("a") as env:
        env.write("VM_DISK_GB=170\n")
    assert _setup(mac).returncode == 0
    assert _vm(mac) == (18, 170)
    assert not (mac.dir / ".vm-tried").exists()


def test_a_size_that_is_not_a_number_is_left_alone(mac: Site) -> None:
    with (mac.dir / ".env").open("a") as env:
        env.write("VM_CPUS=14 # leave some\nVM_DISK_GB=100GB\n")
    result = _setup(mac)
    assert result.returncode == 0
    assert "VM_CPUS in .env is not a whole number" in result.stderr
    assert "VM_DISK_GB in .env is not a whole number" in result.stderr
    assert _vm_log(mac) == []


def test_a_vm_that_is_big_enough_gets_no_warning_about_a_full_mac(mac: Site) -> None:
    (mac.root / "vm.json").write_text(json.dumps({"cpus": 18, "disk": 150 * 2**30}))
    (mac.root / "mac_free").write_text("5")
    result = _setup(mac)
    assert result.returncode == 0
    assert "too little" not in result.stderr
    assert _vm_log(mac) == []


def test_a_service_that_would_not_stop_once_does_not_block_the_next_setup(mac: Site) -> None:
    (mac.root / "service").write_text("started")
    (mac.root / "no_stop").touch()
    result = _setup(mac)
    assert result.returncode == 0
    assert "could not stop the Colima service" in result.stderr
    assert _vm_log(mac) == ["brew services stop colima", "brew services start colima"]

    (mac.root / "no_stop").unlink()
    assert _setup(mac).returncode == 0
    assert _vm(mac) == (18, 150)


def test_a_vm_whose_real_disk_size_is_unknown_is_left_alone(mac: Site) -> None:
    (mac.root / "no_lima").touch()
    result = _setup(mac)
    assert result.returncode == 0
    assert "could not read the size" in result.stderr
    assert _vm_log(mac) == []


def test_an_interrupted_resize_starts_the_vm_without_a_login_service(mac: Site) -> None:
    (mac.root / "interrupt").touch()
    assert _setup(mac).returncode == 1
    assert _vm_log(mac)[-2:] == [
        "colima stop -p default",
        "colima start -p default --cpu 12 --disk 60",
    ]
    assert not (mac.root / "stopped").exists()
    assert not (mac.root / "half").exists()
    assert not (mac.dir / ".vm-tried").exists()


@pytest.mark.parametrize("service", ["none", "started"])
def test_a_vm_that_would_not_stop_is_tried_again_at_the_next_setup(mac: Site, service: str) -> None:
    (mac.root / "service").write_text(service)
    (mac.root / "no_vm_stop").write_text("3")
    result = _setup(mac)
    assert result.returncode == 0
    assert "could not stop the Colima VM" in result.stderr
    assert _vm(mac) == (12, 60)
    assert not any("--cpu 18" in line for line in _vm_log(mac))
    assert ("brew services start colima" in _vm_log(mac)) == (service == "started")
    assert not (mac.root / "half").exists()  # Docker is back, at the old size

    assert _setup(mac).returncode == 0
    assert _vm(mac) == (18, 150)


def test_a_vm_that_stops_at_the_second_try_is_grown(mac: Site) -> None:
    (mac.root / "no_vm_stop").write_text("1")
    assert _setup(mac).returncode == 0
    assert _vm(mac) == (18, 150)


def test_a_mac_short_of_space_restarts_the_vm_twice_at_most(mac: Site) -> None:
    sizes, restarts = [], []
    for free in (70, 81, 92, 300):
        (mac.root / "mac_free").write_text(str(free))
        assert _setup(mac).returncode == 0
        sizes.append(_vm(mac)[1])
        restarts.append(_vm_log(mac).count("colima stop -p default"))
    assert sizes == [110, 110, 110, 150]
    assert restarts == [1, 1, 1, 2]
    assert not (mac.dir / ".vm-tried").exists()


def test_the_disk_limit_counts_the_root_disk(mac: Site) -> None:
    root_disk = mac.dir.parent / ".colima/_lima/colima/disk"
    root_disk.parent.mkdir()
    with root_disk.open("wb") as f:
        f.truncate(20 * 2**30)  # sparse; the du double says 2 GB are written
    (mac.root / "mac_free").write_text("70")
    assert _setup(mac).returncode == 0
    assert _vm(mac) == (18, 92)


def test_a_few_gb_do_not_restart_the_vm_and_setup_says_so(mac: Site) -> None:
    (mac.root / "vm.json").write_text(json.dumps({"cpus": 18, "disk": 145 * 2**30}))
    result = _setup(mac)
    assert result.returncode == 0
    assert "left at 145 GB; 5 GB more is not worth stopping the edge for" in result.stdout
    assert _vm_log(mac) == []


def test_the_vm_starts_at_its_new_size_when_the_login_service_does_not(mac: Site) -> None:
    (mac.root / "service").write_text("started")
    (mac.root / "no_start").touch()
    assert _setup(mac).returncode == 0
    assert _vm_log(mac)[-2] == "colima start -p default --cpu 18 --disk 150"
    assert not (mac.root / "stopped").exists()
    assert _vm(mac) == (18, 150)


def test_a_loaded_login_service_that_starts_nothing_does_not_leave_the_edge_down(
    mac: Site,
) -> None:
    (mac.root / "service").write_text("started")
    (mac.root / "dead_service").touch()
    result = _setup(mac)
    assert result.returncode == 0
    assert "starting the VM once more" in result.stderr
    assert not (mac.root / "stopped").exists()
    assert _vm(mac) == (18, 150)
    assert not (mac.dir / ".vm-tried").exists()


@pytest.mark.parametrize("service", ["none", "started"])
def test_an_interrupt_while_the_vm_stops_does_not_leave_docker_down(
    mac: Site, service: str
) -> None:
    (mac.root / "service").write_text(service)
    (mac.root / "no_vm_stop").write_text("1")
    (mac.root / "cut").touch()
    assert _setup(mac).returncode == 1
    assert not (mac.root / "half").exists()
    assert not (mac.root / "stopped").exists()
    assert not (mac.dir / ".vm-tried").exists()


def test_growing_only_the_cpus_keeps_the_disk_growth_for_later(mac: Site) -> None:
    (mac.root / "mac_free").write_text("5")
    assert _setup(mac).returncode == 0
    assert _vm(mac) == (18, 60)
    (mac.root / "mac_free").write_text("70")
    assert _setup(mac).returncode == 0
    assert _vm(mac) == (18, 110)

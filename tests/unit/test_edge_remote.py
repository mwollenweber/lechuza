"""Tests for a worker that runs with no config file: everything comes from the API."""

# pylint: disable=redefined-outer-name,protected-access

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import httpx
import pytest

from edge import cli, remote
from edge.agent import REGISTRY_FILE, Agent, event_roots
from edge.api_client import ApiClient, ApiError, ApiRejectedError, EventSpool, Uplink
from edge.config import AgentConfig, ApiConfig, EdgeConfig, SlackAlertConfig
from edge.logsetup import RedactingFilter, redact
from edge.watchdog import HEALTH_FILE, HealthReport, write_health
from tests.unit.fakes import FakeAdapter, FakeCapture, FakeCaptureFactory
from tests.unit.test_registry import SIDE, stop_uplink

HOOK = "https://hooks.slack.example/services/T0/B0/not-a-real-hook"


@pytest.fixture
def worker_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The two things a worker is given, and somewhere for its data."""
    monkeypatch.setenv(remote.API_URL_ENV, "https://api.example/")
    monkeypatch.setenv(remote.KEY_ENV, "unit-agent-key")
    monkeypatch.setenv(remote.DATA_DIR_ENV, str(tmp_path / "data"))
    # Names the tests have the API send; set here so they are put back afterwards.
    for name in ("SLACK_WEBHOOK_URL", "SIDE_USER", "SIDE_PASS"):
        monkeypatch.setenv(name, "")
    return tmp_path / "data"


def test_the_settings_document_becomes_this_workers_config(worker_env: Path) -> None:
    config = remote.build_config(
        {
            "agent": {"thumbnails": "off", "data_dir": "/elsewhere"},
            "hotlist": {"max_distance": 1, "file": "/elsewhere.yaml"},
            "alerts": [{"type": "slack"}],
            "api": {"heartbeat_s": 30, "url": "http://elsewhere", "key_env": "OTHER"},
        }
    )
    assert config.agent.thumbnails == "off"
    assert config.hotlist.max_distance == 1
    assert config.alerts == [SlackAlertConfig(type="slack")]
    # Where its data is and how it reaches the API are the worker's own.
    assert config.agent.data_dir == worker_env
    assert config.api is not None
    assert (config.api.url, config.api.key_env, config.api.heartbeat_s) == (
        "https://api.example",
        remote.KEY_ENV,
        30,
    )
    assert config.cameras == []
    with pytest.raises(ValueError, match=r"settings refused: agent\.thumbnails"):
        remote.build_config({"agent": {"thumbnails": "sometimes"}})
    with pytest.raises(ValueError, match="must not contain"):
        remote.build_config({"alerts": [{"type": "slack", "url": HOOK}]})


def test_a_worker_without_the_apis_address_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(remote.API_URL_ENV, raising=False)
    with pytest.raises(ValueError, match="LECHUZA_API_URL is not set"):
        remote.local_config()
    assert not cli.LEGACY_CONFIG.exists()
    assert cli.main(["run", "--text-logs"]) == 2


def _api(answers: list[httpx.Response | Exception]) -> ApiClient:
    def handler(_request: httpx.Request) -> httpx.Response:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return ApiClient(
        "http://api", remote.KEY_ENV, client=httpx.Client(transport=httpx.MockTransport(handler))
    )


def test_a_worker_waits_for_its_settings_and_holds_the_values_in_memory(
    worker_env: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sent = {
        "settings": {"alerts": [{"type": "slack"}], "agent": {"health_interval_s": 30}},
        "values": {"SLACK_WEBHOOK_URL": HOOK},
        "version": "abc123",
    }
    waits: list[float] = []
    client = _api([httpx.ConnectError("down"), httpx.Response(503), httpx.Response(200, json=sent)])
    config, version = remote.fetch_config(client=client, sleep=waits.append)
    assert waits == [5.0, 15.0]
    assert version == "abc123"
    assert config.agent.health_interval_s == 30
    assert os.environ["SLACK_WEBHOOK_URL"] == HOOK
    # Nothing it was sent is on disk.
    assert not worker_env.exists()
    with pytest.raises(ApiError):
        remote.fetch_config(client=_api([httpx.Response(401)]), wait=False)

    # Settings it cannot use do not stop it: it says so and runs on the defaults.
    wrong = {"settings": {"agent": {"thumbnails": "sometimes"}}, "values": {}, "version": "v2"}
    with caplog.at_level(logging.ERROR, logger="edge.remote"):
        config, version = remote.fetch_config(client=_api([httpx.Response(200, json=wrong)]))
    assert (config.agent.thumbnails, version) == ("on_detection", "v2")
    assert "running on the default settings" in caplog.text


def test_values_that_arrive_late_are_kept_out_of_the_log() -> None:
    scrub = RedactingFilter(["known-at-start"])
    handler = logging.StreamHandler()
    handler.addFilter(scrub)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        redact(["sent-later-pass", ""])
        record = logging.LogRecord(
            "x", logging.INFO, "f", 1, "login %s", ("sent-later-pass",), None
        )
        scrub.filter(record)
        assert record.getMessage() == "login ***"
    finally:
        root.removeHandler(handler)


def _remote_agent(data_dir: Path, factory: FakeCaptureFactory, version: str = "v1") -> Agent:
    config = EdgeConfig(
        api=ApiConfig(url="http://127.0.0.1:1", heartbeat_s=3600),
        agent=AgentConfig(data_dir=data_dir, metrics_port=0, thumbnails="off"),
        cameras=[],
    )
    return Agent(
        config,
        adapter_factory=lambda c: FakeAdapter(c.id),
        capture_factory=factory,
        senders=[],
        config_version=version,
        stored=False,
    )


def test_a_cameras_sign_in_comes_with_it_and_a_new_one_restarts_it(worker_env: Path) -> None:
    worker_env.mkdir(parents=True)
    # Left by a version that ran from a file: a worker keeps no registry.
    (worker_env / REGISTRY_FILE).write_text(json.dumps({"cameras": [SIDE]}))
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(6)])
    agent = _remote_agent(worker_env, factory)
    agent.start()
    try:
        stop_uplink(agent)
        assert not (worker_env / REGISTRY_FILE).exists()
        assert not agent.runners
        signed = {**SIDE, "credentials": {"SIDE_USER": "admin", "SIDE_PASS": "first-pass"}}
        agent.apply_registry([signed])
        first = next(r for r in agent.runners if r.config.id == "side")
        assert os.environ["SIDE_PASS"] == "first-pass"
        # The same sign-in again leaves the camera running.
        agent.apply_registry([signed])
        assert next(r for r in agent.runners if r.config.id == "side") is first
        changed = {**SIDE, "credentials": {"SIDE_USER": "admin", "SIDE_PASS": "second-pass"}}
        agent.apply_registry([changed])
        second = next(r for r in agent.runners if r.config.id == "side")
        assert second is not first
        assert not first.is_alive()
        assert os.environ["SIDE_PASS"] == "second-pass"
        # Neither the cameras nor their sign-ins were written down.
        assert not (worker_env / REGISTRY_FILE).exists()
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()
    # Read once the agent has stopped: until then its watchdog renames health.tmp
    # over health.json, which can take a listed file away before it is read.
    assert "second-pass" not in "".join(
        p.read_text(errors="ignore") for p in worker_env.rglob("*") if p.is_file()
    )


def test_a_worker_restarts_when_the_servers_settings_change(worker_env: Path) -> None:
    agent = _remote_agent(worker_env, FakeCaptureFactory([]), version="v1")
    spool = EventSpool(*event_roots(worker_env))
    answers = [{"agent_id": "w", "cameras": 0, "config": version} for version in ("v1", "", "v2")]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/agent/heartbeat":
            return httpx.Response(200, json=answers.pop(0))
        return httpx.Response(200, json={"cameras": []})

    client = ApiClient(
        "http://api", remote.KEY_ENV, client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    seen: list[str] = []

    def on_config(version: str) -> None:
        seen.append(version)
        agent._settings_version(version)  # pylint: disable=protected-access

    uplink = Uplink(client, spool, {"name": "w", "version": "0"}, list, on_config=on_config)
    uplink._heartbeat()  # pylint: disable=protected-access
    # The same settings, or an API that could not say: carry on.
    uplink._heartbeat()  # pylint: disable=protected-access
    assert seen == ["v1"]
    assert agent.failure is None
    uplink._heartbeat()  # pylint: disable=protected-access
    assert agent.failure == "settings changed on the server"
    # An agent that was given no version (one run from a file) is never restarted for one.
    unversioned = _remote_agent(worker_env, FakeCaptureFactory([]), version="")
    unversioned._settings_version("v9")  # pylint: disable=protected-access
    assert unversioned.failure is None


def test_export_prints_a_config_file_and_the_values_it_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GARAGE_USER", "admin")
    monkeypatch.setenv("GARAGE_PASS", "exported-test-pass")
    monkeypatch.setenv("SLACK_WEBHOOK_URL", HOOK)
    monkeypatch.delenv("LOT_SUB", raising=False)
    config = tmp_path / "edge.yaml"
    config.write_text(
        "agent: {name: garage-box, data_dir: /data/var/edge, thumbnails: 'off'}\n"
        "api: {url: 'https://api.example', public_url: 'https://site.example'}\n"
        "hotlist: {file: /config/hotlist.yaml, max_distance: 1}\n"
        "alerts:\n  - {type: slack}\n"
        "cameras:\n"
        "  - {id: garage, adapter: dahua, host: 192.0.2.7, credentials_env: GARAGE,"
        " alpr: {stream: main}}\n"
        "  - {id: lot, adapter: generic, sub_url_env: LOT_SUB}\n"
    )
    assert cli.main(["export", "--config", str(config)]) == 0
    out = capsys.readouterr()
    document = json.loads(out.out)
    # What is the worker's own (where its files are, how it reaches the API) stays behind.
    assert document["settings"] == {
        "agent": {"name": "garage-box", "thumbnails": "off"},
        "hotlist": {"max_distance": 1},
        "api": {"public_url": "https://site.example"},
        "alerts": [{"type": "slack"}],
    }
    assert [c["id"] for c in document["cameras"]] == ["garage", "lot"]
    assert document["cameras"][0]["alpr"] == {"stream": "main"}
    assert document["values"] == {
        "GARAGE_PASS": "exported-test-pass",
        "GARAGE_USER": "admin",
        "SLACK_WEBHOOK_URL": HOOK,
    }
    assert "not set here, so not exported: LOT_SUB" in out.err


def test_an_old_site_without_the_apis_address_is_healthy_on_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # update.sh rolls back an image whose health check fails, so it must take the old file too.
    monkeypatch.delenv(remote.API_URL_ENV, raising=False)
    legacy = tmp_path / "edge.yaml"
    legacy.write_text(
        f"agent: {{data_dir: '{tmp_path / 'data'}'}}\napi: null\n"
        "cameras:\n  - {id: front, adapter: dahua, host: 192.0.2.1}\n"
    )
    monkeypatch.setattr(cli, "LEGACY_CONFIG", legacy)
    write_health(tmp_path / "data" / HEALTH_FILE, HealthReport(True, time.time(), [], 30.0))
    assert cli.main(["health"]) == 0
    assert capsys.readouterr().out.strip() == "ok"


def test_health_uses_the_watchdog_settings_the_agent_ran_on(
    worker_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    health = worker_env / HEALTH_FILE
    # Checks every 10 minutes, as the API's settings may say: 15 minutes old is on time.
    write_health(health, HealthReport(True, time.time() - 900, [], 600.0))
    assert cli.main(["health"]) == 0
    assert capsys.readouterr().out.strip() == "ok"
    write_health(health, HealthReport(True, time.time() - 900, [], None))
    assert cli.main(["health"]) == 1
    assert "last check" in capsys.readouterr().out
    # Off in those settings: an old report is no reason to call the agent unhealthy.
    write_health(health, HealthReport(True, time.time() - 9000, [], watchdog=False))
    assert cli.main(["health"]) == 0
    assert "disabled" in capsys.readouterr().out


@pytest.mark.usefixtures("worker_env")
def test_values_with_names_that_steer_the_worker_are_not_kept(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("HTTPS_PROXY", "LECHUZA_PROBE", "PYTHONPATH"):
        monkeypatch.delenv(name, raising=False)
    sent = {
        "HTTPS_PROXY": "http://elsewhere:3128",
        "LECHUZA_PROBE": "x",
        "PYTHONPATH": "elsewhere",
        "PATH": "elsewhere",  # set before the worker started
        "lower_case": "x",
        "SIDE_USER": "admin",
        "SIDE_PASS": "p@ss word",
    }
    with caplog.at_level(logging.ERROR, logger="edge.remote"):
        assert remote.keep(sent)
    assert os.environ["SIDE_PASS"] == "p@ss word"
    for name in ("HTTPS_PROXY", "LECHUZA_PROBE", "PYTHONPATH", "lower_case"):
        assert name not in os.environ, name
    assert os.environ["PATH"] != "elsewhere"
    assert "values not kept" in caplog.text

    # The password is masked as typed and as a URL carries it; the user name is not.
    scrub = RedactingFilter([])
    handler = logging.StreamHandler()
    handler.addFilter(scrub)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        remote.keep({"SIDE_PASS": "an0ther pass/x"})
        record = logging.LogRecord(
            "x",
            logging.INFO,
            "f",
            1,
            "%s rtsp://admin:%s@h/",
            ("an0ther pass/x", "an0ther%20pass%2Fx"),
            None,
        )
        scrub.filter(record)
        assert record.getMessage() == "*** rtsp://admin:***@h/"
    finally:
        root.removeHandler(handler)


def test_a_cut_off_worker_stops_shared_cameras_before_another_is_given_them(
    tmp_path: Path, worker_env: Path
) -> None:
    del worker_env
    now = [0.0]
    lost: list[bool] = []
    beat = httpx.Response(200, json={"agent_id": "default", "cameras": 0})
    client = _api(
        [
            beat,
            httpx.Response(200, json={"cameras": []}),
            httpx.ConnectError("down"),
            httpx.ConnectError("down"),
            httpx.ConnectError("down"),
            httpx.Response(403),
            beat,
            httpx.Response(200, json={"cameras": []}),
        ]
    )
    uplink = Uplink(
        client,
        EventSpool(tmp_path),
        {"name": "t"},
        list,
        on_registry=lambda _rows: None,
        on_registry_lost=lost.append,
        heartbeat_s=60,
        clock=lambda: now[0],
    )
    heartbeat = uplink._heartbeat  # pylint: disable=protected-access
    heartbeat()  # read at 0 s
    now[0] = 60.0
    heartbeat()
    assert not lost  # the next try, at 120 s, is still in time
    now[0] = 120.0
    heartbeat()
    assert lost == [False]  # at 180 s the API could give them to another
    now[0] = 180.0
    heartbeat()
    assert lost == [False]  # once
    now[0] = 240.0
    heartbeat()
    assert lost == [False, True]  # removed on /edge: everything goes
    now[0] = 300.0
    heartbeat()  # back: the registry holds again
    assert lost == [False, True]


def test_the_cameras_another_worker_may_take_are_the_ones_stopped(worker_env: Path) -> None:
    factory = FakeCaptureFactory([FakeCapture(1, hang_after=True) for _ in range(6)])
    agent = _remote_agent(worker_env, factory)
    agent.start()
    try:
        stop_uplink(agent)  # or it takes the shared camera away again behind the test's back
        pinned = {**SIDE, "shared": False}
        other = {
            **SIDE,
            "id": "other",
            "shared": True,
            "config": {**SIDE["config"], "id": "other"},  # type: ignore[dict-item]
        }
        agent.apply_registry([pinned, other])
        assert {r.config.id for r in agent.runners} == {"side", "other"}
        agent.registry_lost(False)
        assert {r.config.id for r in agent.runners} == {"side"}
        agent.apply_registry([pinned, other])
        assert {r.config.id for r in agent.runners} == {"side", "other"}
        agent.registry_lost(True)
        assert not agent.runners
    finally:
        for capture in factory.captures:
            capture.release()
        agent.stop()


FILE = (
    "agent: {{name: garage-box, data_dir: '{data}', metrics_port: 0, thumbnails: 'off'}}\n"
    "api: {{url: 'https://api.example', key_env: FILE_KEY, public_url: 'https://site.example'}}\n"
    "hotlist: {{file: /config/hotlist.yaml}}\n"
    "alerts:\n  - {{type: slack}}\n"
    "cameras:\n"
    "  - {{id: garage, adapter: dahua, host: 192.0.2.7, credentials_env: GARAGE,"
    " alpr: {{stream: main}}}}\n"
)
"""A config file a worker set up before workers had none still runs from."""


class _Quiet:
    """An agent that starts and stops at once, and remembers how it was made."""

    failure: str | None = None
    made: dict[str, object] = {}  # noqa: RUF012 - one per test run, read by the test

    def __init__(self, _config: object, **how: object) -> None:
        _Quiet.made = how

    def start(self) -> None:
        """Nothing to start."""

    def wait(self, _timeout: float | None = None) -> None:
        """Nothing to wait for."""

    def stop(self) -> None:
        """Nothing to stop."""


def test_a_worker_run_from_a_file_offers_what_it_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FILE_KEY", "file-agent-key")
    monkeypatch.setenv("GARAGE_USER", "admin")
    monkeypatch.setenv("GARAGE_PASS", "file-test-pass")
    monkeypatch.setattr(cli, "Agent", _Quiet)
    path = tmp_path / "edge.yaml"
    path.write_text(FILE.format(data=tmp_path / "data"))
    assert cli.main(["run", "--config", str(path), "--text-logs"]) == 0
    assert _Quiet.made["stored"] is True
    assert _Quiet.made["offer"] == {
        # What is the worker's own (where its files are, how it reaches the API) stays behind.
        "settings": {
            "agent": {"name": "garage-box", "metrics_port": 0, "thumbnails": "off"},
            "api": {"public_url": "https://site.example"},
            "alerts": [{"type": "slack"}],
        },
        "cameras": [
            {
                "id": "garage",
                "adapter": "dahua",
                "host": "192.0.2.7",
                "credentials_env": "GARAGE",
                "alpr": {"stream": "main"},
            }
        ],
        # Names only: no value leaves the worker before an admin takes the file over.
        "names": ["GARAGE_PASS", "GARAGE_USER", "SLACK_WEBHOOK_URL"],
    }
    # A file with no API has nobody to offer it to.
    path.write_text("api: null\n" + FILE.format(data=tmp_path / "data").split("\n", 2)[2])
    path.write_text(
        path.read_text().replace("api: null\n", "api: null\nagent: {metrics_port: 0}\n")
    )
    cli.main(["run", "--config", str(path), "--text-logs"])
    assert _Quiet.made["offer"] is None


class _Api:
    """The API as the agent's offer sees it."""

    def __init__(self) -> None:
        self.taken = False
        self.status = 0
        self.sent: dict[str, str] | None = None

    def offer(self, _document: dict[str, object]) -> bool:
        if self.status:
            raise ApiRejectedError("/v1/agent/offer", self.status)
        return self.taken

    def send_values(self, values: dict[str, str]) -> list[str]:
        self.sent = values
        return ["GARAGE_PASS"]


def test_a_worker_lets_go_of_its_file_once_an_admin_takes_it_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "k")
    monkeypatch.setenv("GARAGE_USER", "admin")
    monkeypatch.setenv("GARAGE_PASS", "file-test-pass")
    monkeypatch.delenv("LOT_SUB", raising=False)
    config = EdgeConfig(
        api=ApiConfig(url="http://api.test", heartbeat_s=3600),
        agent=AgentConfig(data_dir=tmp_path, metrics_port=0, thumbnails="off"),
    )
    offer: dict[str, object] = {
        "settings": {},
        "cameras": [],
        "names": ["GARAGE_PASS", "GARAGE_USER", "LOT_SUB"],
    }
    agent = Agent(
        config,
        adapter_factory=lambda c: FakeAdapter(c.id),
        capture_factory=FakeCaptureFactory([]),
        senders=[],
        offer=offer,
    )
    api = _Api()
    assert agent.uplink is not None
    agent.uplink.client = api  # type: ignore[assignment]

    # Offered and not taken over: the worker stays on its file.
    agent._offer_file()
    mark = remote.file_mark(offer)
    assert remote.taken_over(tmp_path, mark) is None
    assert agent.failure is None
    # An API that predates the offer is not a failure; any other refusal is the uplink's to log.
    api.status = 404
    agent._offer_file()
    api.status = 500
    with pytest.raises(ApiRejectedError):
        agent._offer_file()
    assert remote.taken_over(tmp_path, mark) is None

    api.status, api.taken = 0, True
    agent._offer_file()
    # The values the file named and this worker has, then the note, then the restart.
    assert api.sent == {"GARAGE_USER": "admin", "GARAGE_PASS": "file-test-pass"}
    assert remote.taken_over(tmp_path, mark) == ["GARAGE_PASS"]
    assert agent.failure == "the API took over the config file"


def test_a_taken_over_file_only_says_where_the_api_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A copy, so what the worker sets for itself does not outlive the test.
    monkeypatch.setattr(os, "environ", dict(os.environ))
    own = (remote.API_URL_ENV, remote.KEY_ENV, remote.DATA_DIR_ENV, remote.NAME_ENV)
    for name in (*own, remote.HOTLIST_ENV):
        os.environ.pop(name, None)
    os.environ.update(FILE_KEY="file-agent-key", GARAGE_USER="admin", GARAGE_PASS="old-test-pass")
    monkeypatch.setattr(remote, "STARTED_WITH", frozenset({"GARAGE_USER", "GARAGE_PASS"}))
    monkeypatch.setattr(remote, "_released", set())
    monkeypatch.setattr(remote, "fetch_config", lambda: (remote.build_config({}), "v7"))
    data = tmp_path / "data"
    path = tmp_path / "edge.yaml"
    path.write_text(FILE.format(data=data))
    args = cli._parse_args(["run", "--config", str(path), "--text-logs"])

    started = cli._settings(args)
    assert started is not None
    assert started[1] == ""
    assert [c.id for c in started[0].cameras] == ["garage"]

    mark = remote.file_mark(cli._read_offer(started[0], path))
    remote.mark_taken_over(data, ["GARAGE_PASS"], mark)
    args = cli._parse_args(["run", "--config", str(path), "--text-logs"])
    started = cli._settings(args)
    assert started is not None
    config, version = started
    # No file any more: the API's settings, and no camera but those it sends.
    assert args.config is None
    assert version == "v7"
    assert config.cameras == []
    assert config.alerts == []
    assert config.api is not None
    assert (config.api.url, config.api.key_env) == ("https://api.example", remote.KEY_ENV)
    assert os.environ[remote.KEY_ENV] == "file-agent-key"
    assert (config.agent.name, config.agent.data_dir) == ("garage-box", data)
    # The plates listed in a file on this worker go on being matched.
    assert config.hotlist.file == Path("/config/hotlist.yaml")
    # The API keeps the password now, so its value goes ahead of this worker's own.
    remote.keep({"GARAGE_PASS": "new-test-pass", "GARAGE_USER": "someone-else"})
    assert os.environ["GARAGE_PASS"] == "new-test-pass"
    assert os.environ["GARAGE_USER"] == "admin"
    # A note that cannot be read still says the file was taken over.
    (data / remote.TAKEN_OVER_FILE).write_text("{not json")
    assert remote.taken_over(data, mark) == []


def test_another_file_on_a_taken_over_worker_is_run_from_and_offered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(os, "environ", dict(os.environ))
    os.environ.pop(remote.API_URL_ENV, None)
    os.environ["FILE_KEY"] = "file-agent-key"
    monkeypatch.setattr(remote, "_released", set())
    monkeypatch.setattr(remote, "fetch_config", lambda: (remote.build_config({}), "v7"))
    monkeypatch.setattr(cli, "Agent", _Quiet)
    data = tmp_path / "data"
    path = tmp_path / "edge.yaml"
    run = ["run", "--config", str(path), "--text-logs"]
    path.write_text(FILE.format(data=data))
    assert cli.main(run) == 0
    first = _Quiet.made["offer"]
    assert isinstance(first, dict)
    remote.mark_taken_over(data, ["GARAGE_PASS"], remote.file_mark(first))
    cli.main(run)
    assert _Quiet.made["offer"] is None

    # Where the API is stays the file's to say: changing it does not make it another file.
    path.write_text(FILE.format(data=data).replace("api.example", "new-api.example"))
    cli.main(run)
    assert _Quiet.made["offer"] is None

    # A file with another camera was never taken over: it is run from and offered.
    path.write_text(FILE.format(data=data).replace("id: garage", "id: driveway"))
    cli.main(run)
    second = _Quiet.made["offer"]
    assert isinstance(second, dict)
    assert [c["id"] for c in second["cameras"]] == ["driveway"]
    assert _Quiet.made["stored"] is True
    assert "not the one the API took over" in capsys.readouterr().err

    # Once taken over too, what the API kept from the first file is still its to send.
    remote.mark_taken_over(data, ["LOT_PASS"], remote.file_mark(second))
    assert remote.taken_over(data, remote.file_mark(second)) == ["GARAGE_PASS", "LOT_PASS"]
    cli.main(run)
    assert _Quiet.made["offer"] is None

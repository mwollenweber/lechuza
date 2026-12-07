"""Tests for the Dahua adapter against a mocked CGI endpoint."""

# pylint: disable=redefined-outer-name,unused-argument

from __future__ import annotations

import httpx
import pytest

from edge.adapters.base import AdapterError, Credentials, StreamProfile
from edge.adapters.dahua import DahuaCamera, parse_cgi_response

SYSTEM_INFO = "serialNumber=ABC123\r\ndeviceType=DH-SD3C405DB-GNY-AW-PV\r\nhardwareVersion=1.00\r\n"
DEVICE_TYPE = "type=DH-SD3C405DB-GNY-AW-PV\r\n"
SOFTWARE = "version=3.201.0000007.1.R, Build Date: 2025-06-01\r\n"
TINY_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 16 + b"\xff\xd9"


def _handler(request: httpx.Request) -> httpx.Response:
    # Only the read-only endpoints the adapter is allowed to use are served.
    if request.method != "GET":
        return httpx.Response(405)
    if request.url.path == "/cgi-bin/magicBox.cgi":
        action = request.url.params.get("action")
        body = {
            "getSystemInfo": SYSTEM_INFO,
            "getDeviceType": DEVICE_TYPE,
            "getSoftwareVersion": SOFTWARE,
        }.get(action)
        return httpx.Response(200, text=body) if body else httpx.Response(400, text="Error")
    if request.url.path == "/cgi-bin/snapshot.cgi":
        return httpx.Response(200, content=TINY_JPEG, headers={"Content-Type": "image/jpeg"})
    return httpx.Response(404)


@pytest.fixture
def camera() -> DahuaCamera:
    client = httpx.Client(base_url="http://cam.test", transport=httpx.MockTransport(_handler))
    return DahuaCamera("front", "cam.test", Credentials("mjw", "p@ss:word"), http_client=client)


def test_parse_cgi_response_handles_crlf_and_blank_lines() -> None:
    parsed = parse_cgi_response("a=1\r\n\r\nb = two words \r\nnoequals\n")
    assert parsed == {"a": "1", "b": "two words"}


def test_stream_urls_follow_dahua_layout_and_escape_credentials(camera: DahuaCamera) -> None:
    sub = camera.stream_url(StreamProfile.SUB)
    main = camera.stream_url(StreamProfile.MAIN)
    assert sub == "rtsp://mjw:p%40ss%3Aword@cam.test:554/cam/realmonitor?channel=1&subtype=1"
    assert main.endswith("subtype=0")


def test_repr_has_no_credentials(camera: DahuaCamera) -> None:
    assert "p@ss" not in repr(camera)
    assert "p%40ss" not in repr(camera)


def test_system_info_merges_three_queries(camera: DahuaCamera) -> None:
    info = camera.system_info()
    assert info["serialNumber"] == "ABC123"
    assert info["type"] == "DH-SD3C405DB-GNY-AW-PV"
    assert info["version"].startswith("3.201.0000007.1.R")


def test_snapshot_returns_jpeg(camera: DahuaCamera) -> None:
    assert camera.snapshot().startswith(b"\xff\xd8")


def test_health_reports_model_and_firmware(camera: DahuaCamera) -> None:
    status = camera.health()
    assert status.ok
    assert status.model == "DH-SD3C405DB-GNY-AW-PV"
    assert status.firmware is not None
    assert status.latency_ms is not None


def test_health_fetches_full_info_once_then_only_device_type() -> None:
    actions: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        actions.append(request.url.params.get("action", ""))
        return _handler(request)

    client = httpx.Client(base_url="http://cam.test", transport=httpx.MockTransport(handler))
    cam = DahuaCamera("front", "cam.test", Credentials("mjw", "x"), http_client=client)
    assert cam.health().ok
    assert actions == ["getSystemInfo", "getDeviceType", "getSoftwareVersion"]
    second = cam.health()
    assert second.ok
    assert second.firmware is not None  # cached from the first probe
    assert actions[3:] == ["getDeviceType"]


def test_from_env_reads_prefixed_variables(dahua_env: None) -> None:
    cam = DahuaCamera.from_env("front", "192.0.2.1")
    assert cam.stream_url(StreamProfile.SUB).startswith(
        "rtsp://unit-user:unit-secret-pw@192.0.2.1:554/"
    )


def test_unreachable_camera_gives_adapter_error_without_secret() -> None:
    def boom(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host")

    client = httpx.Client(base_url="http://cam.test", transport=httpx.MockTransport(boom))
    cam = DahuaCamera("front", "cam.test", Credentials("mjw", "topsecret"), http_client=client)
    with pytest.raises(AdapterError) as info:
        cam.system_info()
    assert "topsecret" not in str(info.value)
    status = cam.health()
    assert not status.ok
    assert "topsecret" not in status.detail


def test_non_jpeg_snapshot_is_rejected() -> None:
    def html(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>login</html>")

    client = httpx.Client(base_url="http://cam.test", transport=httpx.MockTransport(html))
    cam = DahuaCamera("front", "cam.test", Credentials("mjw", "x"), http_client=client)
    with pytest.raises(AdapterError, match="JPEG"):
        cam.snapshot()


def test_http_error_status_is_adapter_error() -> None:
    def unauthorized(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401)

    client = httpx.Client(base_url="http://cam.test", transport=httpx.MockTransport(unauthorized))
    cam = DahuaCamera("front", "cam.test", Credentials("mjw", "x"), http_client=client)
    with pytest.raises(AdapterError, match="401"):
        cam.magic_box("getDeviceType")

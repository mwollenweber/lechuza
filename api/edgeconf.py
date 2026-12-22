"""What the edge workers run on: their settings, and the secret values they need.

An edge worker keeps no configuration of its own. It starts with the API's
address and its key, and asks for the rest: its settings (``GET
/v1/agent/config``) and its cameras (``GET /v1/agent/cameras``). The settings
are one document for every worker, kept in the database (``EdgeSettings``).

The secret values (a camera's user name and password, a stream address with a
password in it, an alert channel's webhook) are kept in one Secrets Manager
secret (``lechuza/edge`` unless ``EDGE_SECRET_ID`` says otherwise), never in the
database, as one JSON object of names and values. A camera row and an alert
entry refer to a value by its name, as the edge config file referred to an
environment variable; a worker is sent the values with what refers to them and
holds them in memory only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Mapping
from typing import Any, Final

from api.models import Camera

log = logging.getLogger(__name__)

DEFAULT_SECRET_ID: Final = "lechuza/edge"  # noqa: S105 - a secret's name, not a value
NAME: Final = re.compile(r"^[A-Z][A-Z0-9_]{0,62}$")
"""A value's name: capitals, digits and underscores, as an environment variable's."""
MAX_VALUE: Final = 2048
MAX_VALUES: Final = 400
"""Most values kept; a Secrets Manager secret holds 64 KiB."""
MAX_SETTINGS: Final = 32 * 1024
LIVE_S: Final = 180.0
"""Seconds since its last heartbeat within which a worker counts as running. Three
heartbeats at the default minute: a worker that missed two is not yet given up on."""
CACHE_S: Final = 30.0

SECTIONS: Final = ("agent", "hotlist", "alerts", "api")
"""The parts of the edge config a settings document may hold. Cameras are rows."""
LOCAL: Final = {"agent": ("data_dir",), "hotlist": ("file",), "api": ("url", "key_env")}
"""Settings that say where things are on a worker; each worker's own, never the server's."""
ALERT_NAMES: Final = {
    "slack": {"url_env": "SLACK_WEBHOOK_URL"},
    "webhook": {"url_env": "ALERT_WEBHOOK_URL"},
    "email": {"username_env": "SMTP_USER", "password_env": "SMTP_PASS"},
}
"""The keys of an alert entry that name a value, with the name each defaults to on the edge."""


class EdgeSecretsError(RuntimeError):
    """Secrets Manager failed, or the secret does not hold names and values."""


class EdgeSecrets:
    """Reads and writes the named values the edge workers are sent.

    Args:
        secret_id: Secret name or ARN.
        endpoint_url: LocalStack endpoint locally; ``None`` on AWS.
        client: Injected Secrets Manager client for tests.
        cache_s: Seconds a read is reused. Every worker asks at every heartbeat.
    """

    def __init__(
        self,
        secret_id: str = DEFAULT_SECRET_ID,
        endpoint_url: str | None = None,
        *,
        client: Any = None,  # noqa: ANN401 - a boto3 client has no public type
        cache_s: float = CACHE_S,
    ) -> None:
        self.secret_id = secret_id
        self._endpoint_url = endpoint_url
        self._client = client
        self._cache_s = cache_s
        self._lock = threading.Lock()
        self._cached: tuple[float, dict[str, str]] | None = None

    def _sm(self) -> Any:  # noqa: ANN401 - a boto3 client has no public type
        if self._client is None:
            import boto3  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

            self._client = boto3.client("secretsmanager", endpoint_url=self._endpoint_url)
        return self._client

    def load(self, *, fresh: bool = False) -> dict[str, str]:
        """Every value by name; empty when the secret does not exist yet.

        Raises:
            EdgeSecretsError: If Secrets Manager fails or the value is malformed.
        """
        with self._lock:
            if not fresh and self._cached and time.monotonic() - self._cached[0] < self._cache_s:
                return dict(self._cached[1])
            values = self._read()
            self._cached = (time.monotonic(), values)
            return dict(values)

    def _read(self) -> dict[str, str]:
        client = self._sm()
        try:
            response = client.get_secret_value(SecretId=self.secret_id)
        except client.exceptions.ResourceNotFoundException:
            return {}
        except Exception as exc:  # pylint: disable=broad-exception-caught
            msg = f"could not read secret {self.secret_id}: {type(exc).__name__}"
            raise EdgeSecretsError(msg) from exc
        try:
            data = json.loads(response.get("SecretString") or "{}")
        except ValueError as exc:
            msg = f"secret {self.secret_id} is not JSON"
            raise EdgeSecretsError(msg) from exc
        if not isinstance(data, dict):
            msg = f"secret {self.secret_id} is not an object of names and values"
            raise EdgeSecretsError(msg)
        return {str(k): str(v) for k, v in data.items() if NAME.match(str(k))}

    def update(self, changes: Mapping[str, str | None]) -> None:
        """Set values by name; ``None`` removes one. Creates the secret on first use.

        Raises:
            ValueError: If a name or a value cannot be kept.
            EdgeSecretsError: If Secrets Manager refuses.
        """
        for name, value in changes.items():
            if not NAME.match(name):
                msg = f"{name[:64]!r}: a name is capitals, digits and _, starting with a letter"
                raise ValueError(msg)
            if value is not None and not 0 < len(value) <= MAX_VALUE:
                msg = f"{name}: a value is 1 to {MAX_VALUE} characters"
                raise ValueError(msg)
        with self._lock:
            values = self._read()
            for name, value in changes.items():
                if value is None:
                    values.pop(name, None)
                else:
                    values[name] = value
            if len(values) > MAX_VALUES:
                msg = f"no more than {MAX_VALUES} values are kept"
                raise ValueError(msg)
            self._write(values)
            self._cached = (time.monotonic(), values)
        log.info("edge values saved", extra={"secret": self.secret_id, "names": sorted(changes)})

    def _write(self, values: dict[str, str]) -> None:
        client = self._sm()
        body = json.dumps(values, sort_keys=True)
        try:
            try:
                client.put_secret_value(SecretId=self.secret_id, SecretString=body)
            except client.exceptions.ResourceNotFoundException:
                client.create_secret(
                    Name=self.secret_id,
                    SecretString=body,
                    Description="lechuza: camera credentials and alert channels the edge is sent",
                )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            msg = f"could not write secret {self.secret_id}: {type(exc).__name__}"
            raise EdgeSecretsError(msg) from exc


def camera_prefix(camera_id: str) -> str:
    """The start of the names a camera's own values are kept under: ``CAM_FRONT_GATE``."""
    return "CAM_" + camera_id.upper().replace("-", "_")[:48]


def camera_names(camera: Camera) -> tuple[str, ...]:
    """The names of the values a camera's connection refers to; none for a public stream."""
    adapter = camera.adapter or "dahua"
    if adapter == "dahua" and camera.credentials_env:
        return (f"{camera.credentials_env}_USER", f"{camera.credentials_env}_PASS")
    if adapter == "generic":
        return tuple(name for name in (camera.sub_url_env, camera.main_url_env) if name)
    return ()


def camera_credentials(camera: Camera, values: Mapping[str, str]) -> dict[str, str]:
    """The values a worker needs to open one camera, by name."""
    return {name: values[name] for name in camera_names(camera) if name in values}


def alert_names(settings: Mapping[str, object]) -> set[str]:
    """The names of the values the alert channels in a settings document refer to."""
    names: set[str] = set()
    alerts = settings.get("alerts")
    for alert in alerts if isinstance(alerts, list) else []:
        if not isinstance(alert, dict):
            continue
        for key, default in ALERT_NAMES.get(str(alert.get("type")), {}).items():
            name = alert.get(key, default)
            if isinstance(name, str) and name:
                names.add(name)
    return names


def check_settings(document: object) -> dict[str, object]:
    """A settings document that may be kept: the edge config file without its cameras.

    The edge checks every setting when it starts and runs on its defaults if
    one is wrong; here only the shape is checked, and that nothing in it
    says where a worker keeps its files or how it reaches the API.

    Raises:
        ValueError: Saying what is wrong.
    """
    if not isinstance(document, dict):
        msg = "settings: a JSON object with any of " + ", ".join(SECTIONS)
        raise ValueError(msg)
    unknown = sorted(set(document) - set(SECTIONS))
    if unknown:
        msg = f"settings: {', '.join(map(str, unknown))} cannot be set here; cameras are onboarded"
        raise ValueError(msg)
    for section, value in document.items():
        if section == "alerts":
            if not isinstance(value, list) or not all(isinstance(a, dict) for a in value):
                msg = "alerts: a list of channels, each an object with a type"
                raise ValueError(msg)
            continue
        if not isinstance(value, dict):
            msg = f"{section}: an object of settings"
            raise ValueError(msg)
        local = sorted(set(value) & set(LOCAL.get(section, ())))
        if local:
            msg = f"{section}.{local[0]}: each worker decides this for itself"
            raise ValueError(msg)
    if len(json.dumps(document)) > MAX_SETTINGS:
        msg = "settings: too long"
        raise ValueError(msg)
    return dict(document)


def version(settings: Mapping[str, object], values: Mapping[str, str]) -> str:
    """A fingerprint of what a worker started with; a worker restarts when it changes."""
    body = json.dumps([settings, dict(values)], sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


_RTSP = re.compile(r"^rtsps?://\S{1,2000}$")
SECRET_FIELDS = ("username", "password", "sub_url", "main_url")
"""Camera form fields that are kept as secret values and never as columns."""


def connection(raw: dict[str, str], cam: Camera | None) -> tuple[dict[str, str], dict[str, str]]:
    """Take a camera's sign-in off its form.

    A Dahua camera's user name and password, and another camera's stream
    addresses (which hold a password), are kept as secret values under names
    made from the camera's id; the camera row holds the names. A camera that
    already names its values (one imported from an edge config file) keeps
    its names. On an edit, a field left blank keeps the value there is.

    Returns:
        The form without those fields and with the names filled in, and the
        values to keep, by name.

    Raises:
        ValueError: If a new camera has no sign-in, or an address is not RTSP.
    """
    rest = {k: v for k, v in raw.items() if k not in SECRET_FIELDS}
    adapter = rest.get("adapter") or "dahua"
    prefix = camera_prefix(rest.get("id", ""))
    same = cam is not None and (cam.adapter or "dahua") == adapter
    values: dict[str, str] = {}
    if adapter == "dahua":
        name = cam.credentials_env if cam is not None and same and cam.credentials_env else prefix
        rest["credentials_env"] = name
        if raw.get("username", "").strip():
            values[f"{name}_USER"] = raw["username"].strip()
        if raw.get("password", ""):
            values[f"{name}_PASS"] = raw["password"]
        if not same and len(values) < 2:
            msg = "username: type the camera's user name and password"
            raise ValueError(msg)
    elif adapter == "generic":
        sub = (
            cam.sub_url_env if cam is not None and same and cam.sub_url_env else f"{prefix}_SUB_URL"
        )
        main = cam.main_url_env if cam is not None and same else ""
        if raw.get("main_url", "").strip():
            main = main or f"{prefix}_MAIN_URL"
        rest["sub_url_env"], rest["main_url_env"] = sub, main
        for field, name in (("sub_url", sub), ("main_url", main)):
            typed = raw.get(field, "").strip()
            if typed and not _RTSP.match(typed):
                msg = f"{field}: a stream address starts rtsp:// and has no spaces"
                raise ValueError(msg)
            if typed:
                values[name] = typed
        if not same and sub not in values:
            msg = "sub_url: type the camera's stream address, starting rtsp://"
            raise ValueError(msg)
    return rest, values


def own_names(cam: Camera) -> list[str]:
    """The names of a camera's values that are its alone, to drop when it is deleted."""
    prefix = camera_prefix(cam.id)
    return [name for name in camera_names(cam) if name.startswith(prefix)]

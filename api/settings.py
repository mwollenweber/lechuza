"""Runtime settings from environment variables.

Secrets (the database password inside ``DATABASE_URL``, the agent key, SMTP
and webhook credentials) live in one Secrets Manager secret named by
``LECHUZA_SECRETS_ID``; its keys are loaded into the environment first.
Locally the same secret can live in LocalStack, or ``.env`` supplies the
variables and no secret is named. Nothing is read from files here.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from api.localtime import DEFAULT_ZONE
from common.secrets import load_secrets_into_env


@dataclass(frozen=True)
class Settings:
    """Everything the API needs to know about its environment."""

    database_url: str
    s3_bucket: str
    aws_endpoint_url: str | None
    s3_endpoint_url: str | None
    """S3 endpoint when it differs from ``aws_endpoint_url`` (Compose serves S3 separately)."""
    s3_public_endpoint_url: str | None
    agent_key: str | None
    agent_id: str
    presign_ttl_s: int
    face_queue: str
    """SQS queue name for face jobs; empty disables dispatch (tests)."""
    face_threshold: float
    """Cosine similarity a face must reach to match an identity."""
    unknown_retention_days: int
    """How long auto identities and their embeddings live without a new sighting."""
    admin_username: str = "admin"
    admin_password: str | None = None
    """Creates the first admin at startup when no user by that name exists; never overwrites."""
    cookie_secure: bool = False
    """Mark the session cookie Secure; true wherever the UI is served over HTTPS."""
    session_ttl_hours: int = 168
    nest_secret_id: str = "lechuza/nest"  # noqa: S105 - a secret's name, not a value
    """Secrets Manager secret holding the Google Nest account, written from the UI."""
    ring_secret_id: str = "lechuza/ring"  # noqa: S105 - a secret's name, not a value
    """Secrets Manager secret holding the Ring account's grant, written from the UI."""
    edge_secret_id: str = "lechuza/edge"  # noqa: S105 - a secret's name, not a value
    """Secrets Manager secret holding the values edge workers are sent: camera
    credentials and alert channels, written from the UI (``api.edgeconf``)."""
    face_merge_threshold: float = 0.5
    """Cosine similarity of two identities' mean embeddings at which the worker merges them."""
    face_merge_interval_s: int = 600
    """Seconds between the worker's passes over unmatched faces and identities; 0 turns it off."""
    public_image_gb_per_day: float = 20.0
    """Gigabytes of images visitors may be sent in a UTC day; 0 sends none (``api.images``)."""
    timezone: str = DEFAULT_ZONE
    """IANA name of the zone the pages show times in and the stats count days in."""
    ga_measurement_id: str | None = None
    """GA4 measurement ID (``G-...``) for visitors' pages; unset sends Google nothing."""
    map_style: str = "https://tiles.openfreemap.org/styles/dark"
    """MapLibre style of the map page's basemap. The default is OpenFreeMap's, which
    needs no key; its host learns which area whoever opened the map looked at."""
    map_center: tuple[float, float] = (29.9511, -90.0715)
    """Latitude and longitude the map page opens on: New Orleans. The map shows
    this place until there are cameras to frame, and for good when none has
    coordinates, so it never opens on an empty box."""
    geocoder_url: str | None = None
    """Search endpoint of the Nominatim server that turns a street address typed on
    a camera form into coordinates (``api.geocode``). Unset sends addresses nowhere,
    and the forms take a latitude and longitude only."""

    @classmethod
    def from_env(cls) -> Settings:
        """Read settings, after loading the component's Secrets Manager secret if one is named.

        Local Compose defaults apply when a value is unset. ``DATABASE_URL``
        on AWS should carry ``?sslmode=require`` for RDS.
        """
        load_secrets_into_env()
        return cls(
            database_url=os.environ.get(
                "DATABASE_URL", "postgresql+psycopg://lechuza:lechuza@127.0.0.1:5433/lechuza"
            ),
            s3_bucket=os.environ.get("S3_BUCKET", "lechuza-crops"),
            aws_endpoint_url=os.environ.get("AWS_ENDPOINT_URL") or None,
            s3_endpoint_url=os.environ.get("S3_ENDPOINT_URL")
            or os.environ.get("AWS_ENDPOINT_URL")
            or None,
            s3_public_endpoint_url=os.environ.get("S3_PUBLIC_ENDPOINT_URL") or None,
            agent_key=os.environ.get("LECHUZA_AGENT_KEY") or None,
            agent_id=os.environ.get("LECHUZA_AGENT_ID", "default"),
            presign_ttl_s=int(os.environ.get("PRESIGN_TTL_S", "900")),
            face_queue=os.environ.get("FACE_QUEUE", "face-match"),
            face_threshold=float(os.environ.get("FACE_THRESHOLD", "0.45")),
            unknown_retention_days=int(os.environ.get("UNKNOWN_RETENTION_DAYS", "7")),
            admin_username=os.environ.get("LECHUZA_ADMIN_USER", "admin"),
            admin_password=os.environ.get("LECHUZA_ADMIN_PASSWORD") or None,
            cookie_secure=os.environ.get("LECHUZA_COOKIE_SECURE", "") == "1",
            session_ttl_hours=int(os.environ.get("LECHUZA_SESSION_TTL_HOURS", "168")),
            nest_secret_id=os.environ.get("NEST_SECRET_ID", "lechuza/nest"),
            ring_secret_id=os.environ.get("RING_SECRET_ID", "lechuza/ring"),
            edge_secret_id=os.environ.get("EDGE_SECRET_ID", "lechuza/edge"),
            face_merge_threshold=float(os.environ.get("FACE_MERGE_THRESHOLD", "0.5")),
            face_merge_interval_s=int(os.environ.get("FACE_MERGE_INTERVAL_S", "600")),
            public_image_gb_per_day=float(os.environ.get("PUBLIC_IMAGE_GB_PER_DAY", "20")),
            timezone=os.environ.get("LECHUZA_TIMEZONE") or DEFAULT_ZONE,
            ga_measurement_id=ga_measurement_id(os.environ.get("LECHUZA_GA_ID", "")),
            map_style=map_style(os.environ.get("LECHUZA_MAP_STYLE", "")),
            map_center=map_center(os.environ.get("LECHUZA_MAP_CENTER", "")),
            geocoder_url=geocoder_url(os.environ.get("LECHUZA_GEOCODER_URL", "")),
        )


_GA_ID = re.compile(r"^G-[A-Z0-9]{4,20}$")


def ga_measurement_id(value: str) -> str | None:
    """A GA4 measurement ID, or None when unset; anything else is refused at startup.

    The ID is written into the pages and a script URL, so only the
    ``G-`` form Google issues is accepted.
    """
    value = value.strip()
    if not value:
        return None
    if not _GA_ID.match(value):
        raise ValueError(f"LECHUZA_GA_ID must look like G-XXXXXXXXXX, not {value!r}")
    return value


def origin(url: str) -> str:
    """The scheme and host of ``url``, as a Content-Security-Policy source."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def map_style(value: str) -> str:
    """The basemap's style URL, or the default when unset; anything but HTTPS is refused.

    The URL is written into the map page and its origin into that page's
    Content-Security-Policy, so it must be a plain ``https://host/path``.
    """
    value = value.strip()
    if not value:
        return Settings.map_style
    parts = urlsplit(value)
    if parts.scheme != "https" or not re.fullmatch(r"[A-Za-z0-9.-]+(:\d+)?", parts.netloc):
        raise ValueError(f"LECHUZA_MAP_STYLE must be an https:// URL, not {value!r}")
    return value


def map_center(value: str) -> tuple[float, float]:
    """Where the map page opens, or the default when unset: ``latitude,longitude`` in degrees.

    Raises:
        ValueError: If the value is not two numbers a map can be centred on.
    """
    value = value.strip()
    if not value:
        return Settings.map_center
    try:
        lat, lon = (float(part) for part in value.split(","))
    except ValueError:
        lat = lon = float("nan")
    # A NaN fails both comparisons, so it is refused with the rest.
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"LECHUZA_MAP_CENTER must be latitude,longitude in degrees, not {value!r}")
    return lat, lon


# A host, an optional port and a path: no login, query or fragment.
_GEOCODER_URL = re.compile(r"^https://[A-Za-z0-9.-]+(:\d+)?/[A-Za-z0-9._~/-]+$")


def geocoder_url(value: str) -> str | None:
    """The geocoder's search endpoint, or None when unset; anything else is refused at startup.

    Addresses of cameras are sent to it, so it must be reached over HTTPS, and
    it is the endpoint by itself: the lookup adds the query.

    Raises:
        ValueError: If the value is not a plain ``https://host/path``.
    """
    value = value.strip()
    if not value:
        return None
    if not _GEOCODER_URL.match(value):
        raise ValueError(
            "LECHUZA_GEOCODER_URL must be the https:// search endpoint of a Nominatim server, "
            f"such as https://nominatim.openstreetmap.org/search, not {value!r}"
        )
    return value

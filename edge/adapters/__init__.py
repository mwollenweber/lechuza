"""Camera adapters: one interface over Dahua CGI, ONVIF, bare RTSP, Nest, Ring, and YouTube live."""

from edge.adapters.base import (
    AdapterError,
    CameraAdapter,
    CaptureSource,
    Credentials,
    HealthStatus,
    MissingCredentialsError,
    StreamProfile,
    credentials_from_env,
    mask_url,
)

__all__ = [
    "AdapterError",
    "CameraAdapter",
    "CaptureSource",
    "Credentials",
    "HealthStatus",
    "MissingCredentialsError",
    "StreamProfile",
    "credentials_from_env",
    "mask_url",
]

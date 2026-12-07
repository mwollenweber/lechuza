"""Secrets from AWS Secrets Manager, delivered as environment variables.

Every component names its secrets by environment variable (``DAHUA_PASS``,
``LECHUZA_AGENT_KEY``, ``DATABASE_URL``, ``SLACK_WEBHOOK_URL``, ...). On AWS
those values live in one Secrets Manager secret per component, a JSON
object keyed by variable name. At startup the component fetches it and
sets the variables, so the rest of the code never knows where a value came
from. Locally the same path runs against LocalStack, or the variables come
from ``.env`` and no secret is configured.

Values are never logged; only the variable names are.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

log = logging.getLogger(__name__)

SECRET_ID_VAR = "LECHUZA_SECRETS_ID"  # noqa: S105 - a variable name, not a value
"""Name (or ARN) of the component's secret. Unset means environment only."""


def load_secrets_into_env(
    secret_id: str | None = None,
    *,
    endpoint_url: str | None = None,
    client: Any = None,  # noqa: ANN401 - a boto3 client has no public type
    override: bool = True,
) -> list[str]:
    """Fetch a JSON secret and export its keys as environment variables.

    Args:
        secret_id: Secret name or ARN; defaults to ``LECHUZA_SECRETS_ID``.
        endpoint_url: LocalStack endpoint locally; ``None`` on AWS.
        client: Injected Secrets Manager client for tests.
        override: Replace variables that are already set. On AWS the secret
            is the source of truth; set ``False`` to let the environment win.

    Returns:
        The variable names that were set, for the log.

    Raises:
        RuntimeError: If the secret cannot be read or is not a JSON object.
            A component with a secret configured must not start without it.
    """
    secret_id = secret_id or os.environ.get(SECRET_ID_VAR) or None
    if not secret_id:
        return []
    if client is None:
        import boto3  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        client = boto3.client(
            "secretsmanager",
            endpoint_url=endpoint_url or os.environ.get("AWS_ENDPOINT_URL") or None,
        )
    try:
        response = client.get_secret_value(SecretId=secret_id)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        msg = f"could not read secret {secret_id}: {type(exc).__name__}"
        raise RuntimeError(msg) from exc
    try:
        values = json.loads(response.get("SecretString") or "{}")
    except ValueError as exc:
        msg = f"secret {secret_id} is not JSON"
        raise RuntimeError(msg) from exc
    if not isinstance(values, dict):
        msg = f"secret {secret_id} must be a JSON object keyed by variable name"
        raise RuntimeError(msg)
    applied: list[str] = []
    for name, value in values.items():
        if not isinstance(name, str) or not name.isidentifier() or not name.isupper():
            log.warning("secret key skipped, not a variable name", extra={"secret": secret_id})
            continue
        if not override and name in os.environ:
            continue
        os.environ[name] = str(value)
        applied.append(name)
    log.info("secrets loaded", extra={"secret": secret_id, "variables": sorted(applied)})
    return sorted(applied)

"""Tests for the Secrets Manager loader."""

# pylint: disable=redefined-outer-name

from __future__ import annotations

import json
import os

import boto3
import pytest
from moto import mock_aws

from common.secrets import load_secrets_into_env


@pytest.fixture
def aws(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/dev/null")
    with mock_aws():
        yield boto3.client("secretsmanager")


def test_secret_values_become_environment_variables(
    aws: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    aws.create_secret(  # type: ignore[attr-defined]
        Name="lechuza/edge",
        SecretString=json.dumps({"DAHUA_PASS": "s3cret", "LECHUZA_AGENT_KEY": "k", "bad key": "x"}),
    )
    monkeypatch.delenv("DAHUA_PASS", raising=False)
    monkeypatch.setenv("LECHUZA_AGENT_KEY", "from-env")
    applied = load_secrets_into_env("lechuza/edge", client=aws)
    assert applied == ["DAHUA_PASS", "LECHUZA_AGENT_KEY"]
    assert os.environ["DAHUA_PASS"] == "s3cret"
    assert os.environ["LECHUZA_AGENT_KEY"] == "k"  # the secret wins over the environment
    assert "bad key" not in os.environ


def test_environment_can_win_when_asked(aws: object, monkeypatch: pytest.MonkeyPatch) -> None:
    aws.create_secret(Name="s", SecretString=json.dumps({"DATABASE_URL": "from-secret"}))  # type: ignore[attr-defined]
    monkeypatch.setenv("DATABASE_URL", "from-env")
    assert load_secrets_into_env("s", client=aws, override=False) == []
    assert os.environ["DATABASE_URL"] == "from-env"


def test_no_secret_configured_is_a_no_op(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LECHUZA_SECRETS_ID", raising=False)
    assert load_secrets_into_env() == []


def test_missing_or_malformed_secret_fails_loudly(aws: object) -> None:
    with pytest.raises(RuntimeError, match="could not read secret"):
        load_secrets_into_env("nope", client=aws)
    aws.create_secret(Name="notjson", SecretString="hello")  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="not JSON"):
        load_secrets_into_env("notjson", client=aws)
    aws.create_secret(Name="list", SecretString="[1, 2]")  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="JSON object"):
        load_secrets_into_env("list", client=aws)


def test_secret_id_comes_from_the_environment(aws: object, monkeypatch: pytest.MonkeyPatch) -> None:
    aws.create_secret(Name="lechuza/api", SecretString=json.dumps({"SMTP_PASS": "p"}))  # type: ignore[attr-defined]
    monkeypatch.setenv("LECHUZA_SECRETS_ID", "lechuza/api")
    assert load_secrets_into_env(client=aws) == ["SMTP_PASS"]

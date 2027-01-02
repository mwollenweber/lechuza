"""What passes between the API and a worker that still runs from a config file.

The worker says what the file holds (``OfferIn``); once an admin takes it over
on the edge workers page, the worker sends the secret values the file named
(``ValuesIn``) and runs without the file from then on.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

MAX_OFFER_BYTES = 64 * 1024
"""Largest config file offer kept; a larger one is refused."""


class OfferIn(BaseModel):
    """Body of ``POST /v1/agent/offer``: what the config file a worker runs from holds.

    No secret value: the cameras and alert channels name theirs, and ``names``
    lists those names.
    """

    model_config = ConfigDict(extra="forbid")

    settings: dict[str, Any] = Field(default_factory=dict)
    cameras: list[dict[str, Any]] = Field(default_factory=list, max_length=200)
    names: list[str] = Field(default_factory=list, max_length=400)


class OfferOut(BaseModel):
    """Response to ``POST /v1/agent/offer``."""

    taken_over: bool
    """An admin took the file over: the worker is to run without it from now on."""


class ValuesIn(BaseModel):
    """Body of ``POST /v1/agent/values``: the secret values a taken-over file named."""

    model_config = ConfigDict(extra="forbid")

    values: dict[str, str] = Field(max_length=400)


class ValuesOut(BaseModel):
    """Response to ``POST /v1/agent/values``."""

    kept: list[str]
    """The names now kept here with the value the worker sent. The rest are another
    site's, or were not the file's to send; the worker keeps using its own for them."""

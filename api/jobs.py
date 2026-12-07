"""Job dispatch to the recognition workers over SQS.

Jobs are small JSON messages; the worker reads the crop from S3 and writes
its result to Postgres. Messages are idempotent on event or identity id,
so a redelivery is harmless.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import boto3

log = logging.getLogger(__name__)


class JobQueue:
    """Send face jobs to an SQS queue.

    Args:
        queue_name: Queue name; resolved to a URL on first use.
        endpoint_url: LocalStack endpoint locally; ``None`` on AWS.
    """

    def __init__(self, queue_name: str, endpoint_url: str | None = None) -> None:
        self.queue_name = queue_name
        self._client: Any = boto3.client("sqs", endpoint_url=endpoint_url)
        self._url: str | None = None

    def _queue_url(self) -> str:
        if self._url is None:
            self._url = str(self._client.get_queue_url(QueueName=self.queue_name)["QueueUrl"])
        return self._url

    def send(self, job: dict[str, object], delay_s: int = 2) -> bool:
        """Enqueue a job; returns ``False`` (and logs) if the queue is unreachable.

        The delay gives the API's transaction time to commit before the worker
        looks for the row.
        """
        try:
            self._client.send_message(
                QueueUrl=self._queue_url(), MessageBody=json.dumps(job), DelaySeconds=delay_s
            )
        except Exception:  # pylint: disable=broad-exception-caught
            # The event is stored either way; a failed dispatch is retried by
            # `api.jobs requeue` (see worker docs) rather than failing ingest.
            log.exception(
                "job dispatch failed", extra={"queue": self.queue_name, "job": job.get("type")}
            )
            return False
        return True


class NullQueue:
    """Stand-in when no queue is configured; records nothing."""

    queue_name = ""

    def send(self, job: dict[str, object]) -> bool:
        """Drop the job."""
        log.debug("no job queue configured; dropping job", extra={"job": job.get("type")})
        return False

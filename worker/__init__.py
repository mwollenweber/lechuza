"""Recognition workers: consume SQS jobs, read crops from S3, write results to Postgres.

One image, selected by ``--job``. ``face`` embeds face crops with InsightFace
and matches them against the gallery; ``alpr`` will host plate OCR once it
moves off the edge. Jobs are idempotent on event or identity id.
"""

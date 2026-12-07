"""Cloud-side API: camera and agent registry, event ingest, search, and the web UI.

Runs on ECS Fargate behind an ALB in AWS and in Docker Compose locally. The
only state is Postgres and S3; every request handler is stateless so tasks
can be replaced at will.
"""

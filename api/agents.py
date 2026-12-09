"""Edge agents from a shell: one per site box, each with its own key.

Keys are random, shown once, and stored only as SHA-256. Run inside the
API's environment (on AWS: ``docker compose exec api python -m api.agents``).
"""

from __future__ import annotations

import argparse
import re
import secrets
import sys

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.auth import hash_key
from api.db import make_engine, make_session_factory
from api.models import Agent
from api.settings import Settings

_AGENT_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


def new_key() -> str:
    """A fresh agent key: 64 hex characters."""
    return secrets.token_hex(32)


def create_agent(session: Session, agent_id: str, name: str = "") -> str:
    """Add an agent and return its key, which is not stored anywhere in clear."""
    if not _AGENT_ID.match(agent_id):
        msg = "agent id must be lower-case letters, digits and dashes, up to 64"
        raise ValueError(msg)
    if session.get(Agent, agent_id) is not None:
        msg = f"agent {agent_id} already exists"
        raise ValueError(msg)
    key = new_key()
    session.add(Agent(id=agent_id, name=name or agent_id, api_key_hash=hash_key(key)))
    return key


def rotate_key(session: Session, agent_id: str) -> str:
    """Replace an agent's key; the old one stops working at once."""
    agent = _get(session, agent_id)
    key = new_key()
    agent.api_key_hash = hash_key(key)
    return key


def delete_agent(session: Session, agent_id: str) -> None:
    """Remove an agent; its cameras become unassigned and its events stay."""
    session.delete(_get(session, agent_id))


def list_agents(session: Session) -> list[Agent]:
    """Every agent, oldest first."""
    return list(session.scalars(select(Agent).order_by(Agent.created_at)))


def _get(session: Session, agent_id: str) -> Agent:
    agent = session.get(Agent, agent_id)
    if agent is None:
        msg = f"no agent {agent_id}"
        raise ValueError(msg)
    return agent


def main(argv: list[str] | None = None) -> int:
    """Manage edge agents: add, rotate, delete, list."""
    parser = argparse.ArgumentParser(prog="python -m api.agents", description=main.__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="create an agent and print its key once")
    add.add_argument("agent_id")
    add.add_argument("--name", default="")
    sub.add_parser("rotate", help="print a new key; the old one stops working").add_argument(
        "agent_id"
    )
    sub.add_parser("delete", help="remove an agent").add_argument("agent_id")
    sub.add_parser("list", help="list agents")
    args = parser.parse_args(argv)

    sessions = make_session_factory(make_engine(Settings.from_env().database_url))
    try:
        with sessions() as session, session.begin():
            if args.command == "list":
                for agent in list_agents(session):
                    seen = f"{agent.last_seen_at:%Y-%m-%d %H:%M}" if agent.last_seen_at else "never"
                    version = agent.version or "unknown version"
                    print(f"{agent.id}\t{agent.name}\t{version}\tlast seen {seen}")  # noqa: T201
            elif args.command == "add":
                print(create_agent(session, args.agent_id, args.name))  # noqa: T201
            elif args.command == "rotate":
                print(rotate_key(session, args.agent_id))  # noqa: T201
            elif args.command == "delete":
                delete_agent(session, args.agent_id)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

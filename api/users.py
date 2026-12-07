"""People who sign in to the UI: accounts, passwords, sessions and roles.

Three kinds of visitor: an ``admin`` may change anything; a ``user`` is
signed in but, for now, may only view; anyone not signed in may view too,
except hot lists and what has been hidden (``require_user``).
Every non-GET request to the UI needs an admin, enforced once on the UI
router so a new form cannot be added without the check.

Passwords are Argon2id hashes. A session cookie holds a random token and
the table holds its SHA-256, so a database dump cannot be replayed as a
login. The cookie is HttpOnly and SameSite=Lax, and every write from
another origin is refused (``api.csrf``, for sign-in and sign-out too),
which together stop cross-site and cross-subdomain form posts.

Run ``python -m api.users --help`` to manage accounts from a shell.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import re
import secrets
import sys
from datetime import UTC, datetime, timedelta
from urllib.parse import quote, urlsplit

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, HTTPException, Request
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from api.auth import get_session
from api.db import make_engine, make_session_factory
from api.models import User, UserSession
from api.settings import Settings

ROLES = ("admin", "user")
COOKIE = "lechuza_session"
VIEW_ONLY_HEADER = "X-Lechuza-View-Only"
MIN_PASSWORD = 12
_USERNAME = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_hasher = PasswordHasher()
# Verified against when the username is unknown, so a miss takes as long as a hit.
_DUMMY_HASH = _hasher.hash(secrets.token_urlsafe(16))


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _check_password(password: str) -> None:
    if len(password) < MIN_PASSWORD:
        msg = f"password must be at least {MIN_PASSWORD} characters"
        raise ValueError(msg)


def _admins(session: Session) -> int:
    return session.scalar(select(func.count()).select_from(User).where(User.role == "admin")) or 0


def create_user(session: Session, username: str, password: str, role: str = "user") -> User:
    """Add an account.

    Raises:
        ValueError: If the name, password or role is unacceptable or the name is taken.
    """
    username = username.strip().lower()
    if not _USERNAME.match(username):
        msg = "username: 2-64 lowercase letters, digits, dot, dash or underscore"
        raise ValueError(msg)
    if role not in ROLES:
        msg = f"role must be one of {', '.join(ROLES)}"
        raise ValueError(msg)
    _check_password(password)
    if session.scalar(select(User).where(User.username == username)) is not None:
        msg = f"user {username} already exists"
        raise ValueError(msg)
    user = User(username=username, password_hash=_hasher.hash(password), role=role)
    session.add(user)
    session.flush()
    return user


def get_user(session: Session, username: str) -> User:
    """Look up an account by name.

    Raises:
        ValueError: If there is no such user.
    """
    user = session.scalar(select(User).where(User.username == username.strip().lower()))
    if user is None:
        msg = f"no user {username}"
        raise ValueError(msg)
    return user


def set_password(session: Session, user: User, password: str) -> None:
    """Replace a password and sign the account out everywhere.

    Raises:
        ValueError: If the password is too short.
    """
    _check_password(password)
    user.password_hash = _hasher.hash(password)
    session.execute(delete(UserSession).where(UserSession.user_id == user.id))


def set_role(session: Session, user: User, role: str) -> None:
    """Change a role, keeping at least one admin.

    Raises:
        ValueError: If the role is unknown or this would remove the last admin.
    """
    if role not in ROLES:
        msg = f"role must be one of {', '.join(ROLES)}"
        raise ValueError(msg)
    if user.role == "admin" and role != "admin" and _admins(session) <= 1:
        msg = "cannot demote the last admin"
        raise ValueError(msg)
    user.role = role


def delete_user(session: Session, user: User) -> None:
    """Remove an account and its sessions, keeping at least one admin.

    Raises:
        ValueError: If this is the last admin.
    """
    if user.role == "admin" and _admins(session) <= 1:
        msg = "cannot delete the last admin"
        raise ValueError(msg)
    session.delete(user)


def list_users(session: Session) -> list[User]:
    """Every account by name."""
    return list(session.scalars(select(User).order_by(User.username)))


def authenticate(session: Session, username: str, password: str) -> User | None:
    """The account if the password matches, else ``None``; upgrades old hashes."""
    user = session.scalar(select(User).where(User.username == username.strip().lower()))
    try:
        _hasher.verify(user.password_hash if user else _DUMMY_HASH, password)
    except VerificationError, InvalidHashError:
        return None
    if user is None:
        return None
    if _hasher.check_needs_rehash(user.password_hash):
        user.password_hash = _hasher.hash(password)
    user.last_login_at = datetime.now(tz=UTC)
    return user


def start_session(session: Session, user: User, ttl_hours: int) -> str:
    """Create a session and return the token for the cookie."""
    token = secrets.token_urlsafe(32)
    session.add(
        UserSession(
            token_hash=_token_hash(token),
            user_id=user.id,
            expires_at=datetime.now(tz=UTC) + timedelta(hours=ttl_hours),
        )
    )
    return token


def end_session(session: Session, token: str) -> None:
    """Forget a session token."""
    session.execute(delete(UserSession).where(UserSession.token_hash == _token_hash(token)))


def user_for_token(session: Session, token: str) -> User | None:
    """The signed-in account for a cookie token, or ``None`` if unknown or expired."""
    row = session.get(UserSession, _token_hash(token))
    if row is None:
        return None
    if row.expires_at <= datetime.now(tz=UTC):
        session.delete(row)
        return None
    return row.user


def bootstrap_admin(session: Session, username: str, password: str) -> None:
    """Create the first admin from the environment if that user does not exist yet.

    An existing account is left alone so a password changed in the UI is
    not reset on the next start; use ``python -m api.users passwd`` instead.
    """
    if session.scalar(select(User).where(User.username == username.strip().lower())) is None:
        create_user(session, username, password, role="admin")


def current_user(request: Request) -> User | None:
    """The signed-in account for this request, looked up once; nobody away from home."""
    if not hasattr(request.state, "user"):
        token = None if view_only(request) else request.cookies.get(COOKIE)
        request.state.user = user_for_token(get_session(request), token) if token else None
    return request.state.user  # type: ignore[no-any-return]


def view_only(request: Request) -> bool:
    """Whether the request comes from an address that may view and nothing else.

    The proxy sets ``VIEW_ONLY_HEADER`` on every request from outside
    ``allowed_cidrs`` and removes it from the rest (infra/aws/host/Caddyfile).
    It refuses those addresses the sign-in page and every write, sign-out
    included, and drops their cookies. A session therefore counts only at
    home: anywhere else its holder is a visitor, shown no sign-in link and
    none of an account's controls, which the proxy would refuse. Without
    the proxy (local Compose) nobody is view-only.
    """
    return request.headers.get(VIEW_ONLY_HEADER) == "1"


def safe_next(target: str, default: str = "/") -> str:
    """A same-site path to return to after signing in; anything else becomes ``default``."""
    if not target.startswith("/") or target.startswith("//") or "\\" in target:
        return default
    return target


def _login_redirect(request: Request) -> HTTPException:
    if view_only(request):
        # The proxy would answer the sign-in page with a bare 403.
        return HTTPException(403, "this page needs a sign-in, which is not offered at this address")
    if request.method in _SAFE_METHODS:
        # A page that needs a sign-in comes back to itself afterwards.
        path = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    else:
        back = request.headers.get("referer", "")
        path = urlsplit(back).path if back else "/"
    return HTTPException(
        status_code=303, headers={"Location": f"/login?next={quote(safe_next(path), safe='/')}"}
    )


def same_origin(request: Request) -> bool:
    """True only when the browser says the request came from this host.

    ``Origin`` decides when present; browsers send it on every POST. Without
    it the ``Referer`` must name this host (the site sends ``same-origin``
    referrers). A request with neither, or with ``Origin: null`` (sandboxed
    frames, opaque redirects), is refused. SameSite=Lax does not cover this:
    every ``*.perdidoinstitute.com`` page is the same site, so a form on a
    sibling subdomain would carry the session cookie.
    """
    host = request.headers.get("host", "")
    origin = request.headers.get("origin")
    if origin is not None:
        return origin != "null" and urlsplit(origin).netloc == host
    referer = request.headers.get("referer", "")
    return bool(referer) and urlsplit(referer).netloc == host


def require_admin(request: Request) -> User:
    """Dependency: the admin making this request.

    Not signed in sends the browser to the login page; signed in without
    the role is a 403.
    """
    if request.method not in _SAFE_METHODS and not same_origin(request):
        raise HTTPException(403, "cross-origin request refused")
    user = current_user(request)
    if user is None:
        raise _login_redirect(request)
    if user.role != "admin":
        raise HTTPException(403, "admins only")
    return user


def require_user(request: Request) -> User:
    """Dependency: any signed-in account; a visitor is sent to the login page."""
    user = current_user(request)
    if user is None:
        raise _login_redirect(request)
    return user


def writes_need_admin(request: Request, _session: Session = Depends(get_session)) -> None:  # noqa: B008
    """Router dependency: anyone may read; every other method needs an admin."""
    current_user(request)
    if request.method not in _SAFE_METHODS:
        require_admin(request)


def main(argv: list[str] | None = None) -> int:
    """Manage accounts from a shell: add, passwd, role, delete, list."""
    parser = argparse.ArgumentParser(prog="python -m api.users", description=main.__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="create an account (prompts for the password)")
    add.add_argument("username")
    add.add_argument("--role", choices=ROLES, default="user")
    sub.add_parser("passwd", help="set a password (prompts)").add_argument("username")
    role = sub.add_parser("role", help="change a role")
    role.add_argument("username")
    role.add_argument("role", choices=ROLES)
    sub.add_parser("delete", help="remove an account").add_argument("username")
    sub.add_parser("list", help="list accounts")
    args = parser.parse_args(argv)

    sessions = make_session_factory(make_engine(Settings.from_env().database_url))
    try:
        with sessions() as session, session.begin():
            if args.command == "list":
                for user in list_users(session):
                    print(f"{user.username}\t{user.role}")  # noqa: T201
            elif args.command == "add":
                create_user(session, args.username, _prompt_password(), role=args.role)
            elif args.command == "passwd":
                set_password(session, get_user(session, args.username), _prompt_password())
            elif args.command == "role":
                set_role(session, get_user(session, args.username), args.role)
            elif args.command == "delete":
                delete_user(session, get_user(session, args.username))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    return 0


def _prompt_password() -> str:
    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Again: "):
        msg = "passwords do not match"
        raise ValueError(msg)
    return password


if __name__ == "__main__":
    sys.exit(main())

"""Sign in and out, change your password, and (admins) manage accounts.

These routes sit outside the UI router's admin-for-writes rule: signing in
and out must work for anyone, and each route here checks what it needs.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session

from api import queries, users
from api.auth import get_session
from api.models import User
from api.routes.ui import PAGE_SIZE_COOKIE, _page
from api.throttle import LoginThrottle

router = APIRouter(tags=["account"])
# Account management: every route, reads included, needs an admin, checked
# before the form is parsed.
admin_router = APIRouter(tags=["account"], dependencies=[Depends(users.require_admin)])


def _signed_in(request: Request) -> User:
    user = users.current_user(request)
    if user is None:
        raise HTTPException(303, headers={"Location": "/login?next=/account"})
    return user


@router.get("/login", response_class=HTMLResponse)
def login_page(
    request: Request,
    next: str = "/",  # noqa: A002  # pylint: disable=redefined-builtin
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """The sign-in form."""
    return _page(
        request, session, "login.html", title="Sign in", next=users.safe_next(next), error=""
    )


@router.post("/login", response_model=None)
def login(
    request: Request,
    username: str = Form(),
    password: str = Form(),
    next: str = Form(default="/"),  # noqa: A002  # pylint: disable=redefined-builtin
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse | RedirectResponse:
    """Check the password, start a session, and go back where the visitor was."""
    if not users.same_origin(request):
        raise HTTPException(403, "cross-origin request refused")
    throttle: LoginThrottle = request.app.state.login_throttle
    address = request.client.host if request.client else ""
    wait = throttle.retry_after(username, address)
    if wait:
        # Refused before the password is checked, so guessing costs nothing to refuse.
        page = _login_error(
            request,
            session,
            next,
            username,
            f"Too many failed sign-ins. Try again in {(wait + 59) // 60} minutes.",
        )
        page.status_code = 429
        page.headers["Retry-After"] = str(wait)
        return page
    user = users.authenticate(session, username, password)
    if user is None:
        throttle.failed(username, address)
        page = _login_error(request, session, next, username, "Wrong username or password.")
        page.status_code = 401
        return page
    throttle.succeeded(username)
    settings = request.app.state.settings
    token = users.start_session(session, user, settings.session_ttl_hours)
    response = RedirectResponse(users.safe_next(next), status_code=303)
    response.set_cookie(
        users.COOKIE,
        token,
        max_age=settings.session_ttl_hours * 3600,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
    )
    return response


def _login_error(
    request: Request, session: Session, next_: str, username: str, error: str
) -> HTMLResponse:
    return _page(
        request,
        session,
        "login.html",
        title="Sign in",
        next=users.safe_next(next_),
        error=error,
        username=username,
    )


@router.post("/logout")
def logout(request: Request, session: Session = Depends(get_session)) -> RedirectResponse:  # noqa: B008
    """End this browser's session."""
    token = request.cookies.get(users.COOKIE)
    if token:
        users.end_session(session, token)
    response = RedirectResponse("/", status_code=303)
    response.delete_cookie(users.COOKIE)
    return response


@router.get("/account", response_class=HTMLResponse)
def account_page(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """Your account: role and password."""
    _signed_in(request)
    return _page(request, session, "account.html", title="Account", error="", done=False)


@router.post("/account/password", response_model=None)
def account_password(
    request: Request,
    current: str = Form(),
    password: str = Form(),
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse | RedirectResponse:
    """Change your own password; every session, this one included, is signed out."""
    user = _signed_in(request)
    throttle: LoginThrottle = request.app.state.login_throttle
    address = request.client.host if request.client else ""
    error = ""
    if throttle.retry_after(user.username, address):
        error = "Too many wrong passwords. Try again later."
    elif users.authenticate(session, user.username, current) is None:
        throttle.failed(user.username, address)
        error = "Current password is wrong."
    else:
        try:
            users.set_password(session, user, password)
        except ValueError as exc:
            error = str(exc).capitalize() + "."
    if error:
        page = _page(request, session, "account.html", title="Account", error=error, done=False)
        page.status_code = 400
        return page
    response = RedirectResponse("/login?next=/account", status_code=303)
    response.delete_cookie(users.COOKIE)
    return response


@router.post("/account/page-size")
def account_page_size(
    request: Request,
    size: int = Form(),
    back: str = Form(default="/timeline"),
) -> RedirectResponse:
    """Choose how many cards a timeline or search page shows in this browser, then go back."""
    _signed_in(request)
    if size not in queries.PAGE_SIZES:
        raise HTTPException(400)
    response = RedirectResponse(users.safe_next(back, "/timeline"), status_code=303)
    response.set_cookie(
        PAGE_SIZE_COOKIE,
        str(size),
        max_age=365 * 24 * 3600,
        httponly=True,
        samesite="lax",
        secure=request.app.state.settings.cookie_secure,
    )
    return response


@admin_router.get("/users", response_class=HTMLResponse)
def users_page(
    request: Request,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse:
    """Every account, with controls to add, change and remove them (admins only)."""
    return _users(request, session)


def _users(request: Request, session: Session, error: str = "", status: int = 200) -> HTMLResponse:
    page = _page(
        request,
        session,
        "users.html",
        title="Users",
        accounts=users.list_users(session),
        roles=users.ROLES,
        error=error,
    )
    page.status_code = status
    return page


def _account(session: Session, user_id: int) -> User:
    user = session.get(User, user_id)
    if user is None:
        raise HTTPException(404)
    return user


@admin_router.post("/users/new", response_model=None)
def user_create(
    request: Request,
    username: str = Form(),
    password: str = Form(),
    role: str = Form(default="user"),
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse | RedirectResponse:
    """Add an account."""
    try:
        users.create_user(session, username, password, role)
    except ValueError as exc:
        return _users(request, session, str(exc).capitalize() + ".", 400)
    return RedirectResponse("/users", status_code=303)


@admin_router.post("/users/{user_id}/role", response_model=None)
def user_role(
    request: Request,
    user_id: int,
    role: str = Form(),
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse | RedirectResponse:
    """Make an account an admin or a user."""
    try:
        users.set_role(session, _account(session, user_id), role)
    except ValueError as exc:
        return _users(request, session, str(exc).capitalize() + ".", 400)
    return RedirectResponse("/users", status_code=303)


@admin_router.post("/users/{user_id}/password", response_model=None)
def user_password(
    request: Request,
    user_id: int,
    password: str = Form(),
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse | RedirectResponse:
    """Set someone's password; their sessions end."""
    try:
        users.set_password(session, _account(session, user_id), password)
    except ValueError as exc:
        return _users(request, session, str(exc).capitalize() + ".", 400)
    return RedirectResponse("/users", status_code=303)


@admin_router.post("/users/{user_id}/delete", response_model=None)
def user_delete(
    request: Request,
    user_id: int,
    session: Session = Depends(get_session),  # noqa: B008
) -> HTMLResponse | RedirectResponse:
    """Remove an account."""
    try:
        users.delete_user(session, _account(session, user_id))
    except ValueError as exc:
        return _users(request, session, str(exc).capitalize() + ".", 400)
    return RedirectResponse("/users", status_code=303)

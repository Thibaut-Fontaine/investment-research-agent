import hashlib
import secrets

from fastapi import Depends, Header
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError
from app.db.models import User, UserRole
from app.db.session import get_db


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key(prefix: str = "ira") -> str:
    return f"{prefix}_{secrets.token_urlsafe(32)}"


def get_current_user(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User:
    if not x_api_key:
        raise AuthenticationError("Missing X-API-Key header.")
    user = db.scalar(select(User).where(User.api_key_hash == hash_api_key(x_api_key)))
    if user is None or not user.is_active:
        raise AuthenticationError("Invalid or disabled API key.")
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != UserRole.ADMINISTRATOR:
        from app.core.exceptions import PermissionDeniedError

        raise PermissionDeniedError("Administrator role required.")
    return user


def can_access_document(user: User, document_allowed_roles: list[str]) -> bool:
    if user.role == UserRole.ADMINISTRATOR:
        return True
    return user.role.value in document_allowed_roles


def visibility_filter(role: UserRole):
    """SQLAlchemy predicate enforcing document visibility for a role.

    Applied to every document/retrieval query, so restricted chunks never leave
    the database layer. Administrators bypass the filter.
    """
    from app.db.models import Document

    if role == UserRole.ADMINISTRATOR:
        return Document.id.is_not(None)
    return Document.allowed_roles.contains([role.value])

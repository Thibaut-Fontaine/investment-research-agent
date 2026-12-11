#!/usr/bin/env python
"""Seed the four RBAC demo users from environment variables.

Keys are hashed before storage. Set DEMO_*_KEY in .env; when a key is absent a
random one is generated and printed once (it cannot be recovered later).
"""

import logging

from sqlalchemy import select

from app.core.config import get_settings
from app.core.security import generate_api_key, hash_api_key
from app.db.models import User, UserRole
from app.db.session import get_session_factory

logger = logging.getLogger(__name__)

SEEDS = [
    ("equity_analyst", "Equity Analyst", "equity@example.com", "demo_equity_key"),
    ("esg_analyst", "ESG Analyst", "esg@example.com", "demo_esg_key"),
    ("credit_analyst", "Credit Analyst", "credit@example.com", "demo_credit_key"),
    ("administrator", "Administrator", "admin@example.com", "demo_admin_key"),
]


def main() -> None:
    settings = get_settings()
    session = get_session_factory()()
    try:
        for role_value, name, email, attr in SEEDS:
            raw_key = getattr(settings, attr).strip()
            if not raw_key:
                raw_key = generate_api_key(prefix=role_value.split("_")[0])
                print(f"{role_value}: generated key {raw_key} (store it now)")
            user = session.scalar(select(User).where(User.email == email))
            if user is None:
                user = User(
                    email=email,
                    name=name,
                    role=UserRole(role_value),
                    api_key_hash=hash_api_key(raw_key),
                )
                session.add(user)
            else:
                user.name = name
                user.role = UserRole(role_value)
                user.api_key_hash = hash_api_key(raw_key)
                user.is_active = True
            print(f"seeded {role_value}: {email}")
        session.commit()
    finally:
        session.close()


if __name__ == "__main__":
    main()

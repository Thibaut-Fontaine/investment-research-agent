#!/usr/bin/env python
"""Initialize the schema and seed demo users (used by Docker startup)."""

from seed_users import main as seed_main

from app.db.init import init_db


def main() -> None:
    init_db()
    seed_main()


if __name__ == "__main__":
    main()

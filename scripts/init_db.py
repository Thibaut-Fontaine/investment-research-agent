#!/usr/bin/env python
"""Create the pgvector extension, tables and retrieval indexes."""

import argparse

from app.core.logging import configure_logging
from app.db.init import init_db


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drop", action="store_true", help="Drop existing tables first (destructive)")
    args = parser.parse_args()
    configure_logging()
    init_db(drop=args.drop)
    print("Database schema ready.")


if __name__ == "__main__":
    main()

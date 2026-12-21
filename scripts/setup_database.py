#!/usr/bin/env python3
"""
Create SQLite tables. Run once before loading the catalog.

  python scripts/setup_database.py          # prompts if DB exists
  python scripts/setup_database.py --yes    # overwrite without prompt
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import get_settings
from backend.database.database import Base, get_db_context, get_engine
from backend.database.models import User


def setup_database(*, force: bool) -> bool:
    settings = get_settings()
    db_path = settings.database_url.replace("sqlite:///", "").replace("sqlite://", "")

    print("=" * 60)
    print("DATABASE SETUP")
    print("=" * 60)

    if os.path.exists(db_path):
        if not force:
            response = input(f"\nDatabase exists at {db_path}. Recreate? (y/N): ")
            if response.lower() != "y":
                print("Aborted.")
                return False
        try:
            os.remove(db_path)
            print("Removed existing database file.")
        except PermissionError:
            print("Error: database file is in use. Stop the API server and retry.")
            return False

    from backend.database import database as dbmod

    dbmod._engine = None
    dbmod._SessionFactory = None

    print("Creating tables...")
    Base.metadata.create_all(bind=get_engine())
    # A fixed local profile for the Streamlit demo and the operator importer.
    with get_db_context() as db:
        db.add(User(id="demo_user_123", username="demo", email="demo@example.invalid"))
    print("Done.\n")
    print("Next:")
    print("  python scripts/fetch_real_products.py")
    print("  uvicorn backend.api.main:app --host 127.0.0.1 --port 8000")
    print("  streamlit run frontend/app.py")
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--yes", "-y", action="store_true", help="Recreate DB without prompting")
    args = p.parse_args()
    ok = setup_database(force=args.yes)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

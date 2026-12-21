"""Operator-only local import. Run with python -m scripts.record_interaction."""

import argparse

from backend.api.schemas import InteractionRequest
from backend.database.database import init_db
from backend.services.training_events import record_interaction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("user_id")
    parser.add_argument("product_id")
    parser.add_argument("interaction_type")
    parser.add_argument("--rating", type=float)
    parser.add_argument("--duration-seconds", type=int)
    args = parser.parse_args()
    try:
        event = InteractionRequest(**vars(args))
        init_db()
        record_interaction(event)
    except ValueError as exc:
        parser.error(str(exc))
    print("Interaction recorded. Restart the demo to refresh collaborative recommendations.")


if __name__ == "__main__":
    main()

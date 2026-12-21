"""Trusted, bounded interaction records for the operator's local demo."""

from datetime import datetime, timedelta

from sqlalchemy import text

from backend.api.schemas import InteractionRequest
from backend.database.database import get_db_context
from backend.database.models import Product, User, UserInteraction

PROVENANCE = "operator-import-v1"
MAX_EVENTS = 4096
MAX_PER_USER = 128
MAX_USERS = 256
MAX_PRODUCTS = 1024
RETENTION = timedelta(days=90)


def operator_events(db):
    # Legacy HTTP writes could supply a source string, but never this metadata.
    return (
        db.query(UserInteraction)
        .join(User, User.id == UserInteraction.user_id)
        .join(Product, Product.id == UserInteraction.product_id)
        .filter(UserInteraction.metadata_json["provenance"].as_string() == PROVENANCE)
    )


def record_interaction(event: InteractionRequest) -> None:
    """Maintain one recent record per existing user, product and event type."""
    with get_db_context() as db:
        if db.get_bind().dialect.name != "sqlite":
            raise ValueError("The operator importer requires the local SQLite database.")
        db.execute(text("BEGIN IMMEDIATE"))
        if not db.get(User, event.user_id) or not db.get(Product, event.product_id):
            raise ValueError("Choose an existing user and an existing product.")

        now = datetime.utcnow()
        db.query(UserInteraction).filter(
            UserInteraction.metadata_json["provenance"].as_string() == PROVENANCE,
            UserInteraction.timestamp < now - RETENTION,
        ).delete(synchronize_session=False)
        events = operator_events(db)
        owned = events.filter(UserInteraction.user_id == event.user_id)
        record = owned.filter(
            UserInteraction.product_id == event.product_id,
            UserInteraction.interaction_type == event.interaction_type,
        ).one_or_none()
        if not record:
            if owned.count() >= MAX_PER_USER or events.count() >= MAX_EVENTS:
                raise ValueError("Interaction limit reached.")
            for column, identity, maximum in (
                (UserInteraction.user_id, event.user_id, MAX_USERS),
                (UserInteraction.product_id, event.product_id, MAX_PRODUCTS),
            ):
                if not events.filter(column == identity).first() and events.with_entities(column).distinct().count() >= maximum:
                    raise ValueError("Training population limit reached.")
            record = UserInteraction(**event.model_dump(), source="operator", metadata_json={"provenance": PROVENANCE})
            db.add(record)
        record.rating = event.rating
        record.duration_seconds = event.duration_seconds
        record.timestamp = now

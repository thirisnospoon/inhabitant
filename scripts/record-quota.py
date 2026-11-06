"""Record the operator-verified credit_balance_exhausted response; no API calls."""

import os
from pathlib import Path
from uuid import uuid4

from app.providers import ProviderQuotaExceeded
from app.storage import Store, now

store = Store(Path(os.environ["DATA_DIR"]))
with store.transaction() as db:
    previous = store.get(db, "last_error") or {}
    sources = [previous["source_event_id"]] if previous.get("source_event_id") else []
    operation = str(uuid4())
    store.event(
        db,
        "diagnostic",
        "Нет кредитов OpenAI API",
        ProviderQuotaExceeded.public_message,
        operation,
        "openai",
        {
            "epistemic": "provider_status",
            "http_status": 429,
            "error_code": "credit_balance_exhausted",
            "source_event_ids": sources,
        },
    )
    source_id = db.execute("SELECT id FROM events WHERE operation_id=?", (operation,)).fetchone()[0]
    store.set(db, "paused", True)
    store.set(
        db,
        "last_error",
        {
            "code": ProviderQuotaExceeded.failure_code,
            "message": ProviderQuotaExceeded.public_message,
            "at": now(),
            "source_event_id": source_id,
            "operation_id": operation,
        },
    )
print("Verified provider quota status saved; autonomy remains paused.")

"""Read metadata only; never loads provider configuration or request content."""

import json
import sqlite3

with sqlite3.connect("file:/data/live/api-budget.sqlite3?mode=ro", uri=True) as db:
    db.row_factory = sqlite3.Row
    rows = db.execute(
        "SELECT created_at,purpose,prompt_version,status,input_bytes,latency_ms,response_id "
        "FROM model_runs ORDER BY rowid DESC LIMIT 3"
    ).fetchall()
    print(json.dumps([dict(row) for row in rows]))

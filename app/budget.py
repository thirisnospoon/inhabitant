"""Durable conservative reservations, independent of the world's transactions.

UTC calendar limits govern locally estimated API costs, not provider invoices.
Unresolved calls keep their reservation even after restart or calendar rollover.
"""

import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import TypedDict, cast

BudgetRow = tuple[str, str, str | None, int, int, int]


class BudgetTotals(TypedDict):
    cost_usd: str
    daily_cost_usd: str
    monthly_cost_usd: str
    reserved_usd: str
    requests: int
    settled_requests: int
    unresolved_requests: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int


class BudgetUsage(BudgetTotals):
    daily_limit_usd: str
    monthly_limit_usd: str
    budget_usd: str
    daily_budget_usd: str
    monthly_budget_usd: str
    tokens: int
    budget_timezone: str
    accounting: str


class BudgetExceeded(Exception):
    """A new paid call would exceed the configured local allowance."""


class BudgetLedger:
    def __init__(self, path: Path, daily: Decimal, monthly: Decimal) -> None:
        self.path = path
        self.daily = daily
        self.monthly = monthly
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS requests ("
                "id TEXT PRIMARY KEY, created TEXT NOT NULL, reserved TEXT NOT NULL,"
                "cost TEXT, input_tokens INTEGER NOT NULL DEFAULT 0,"
                "cached_tokens INTEGER NOT NULL DEFAULT 0,"
                "output_tokens INTEGER NOT NULL DEFAULT 0)"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=15)
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _totals(rows: list[BudgetRow], now: str) -> BudgetTotals:
        daily = monthly = reserved = total = Decimal(0)
        inputs = cached = outputs = settled = 0
        for created, reservation, cost, input_tokens, cached_tokens, output_tokens in rows:
            if cost is None:
                reserved += Decimal(reservation)
                continue
            amount = Decimal(cost)
            total += amount
            settled += 1
            inputs += input_tokens
            cached += cached_tokens
            outputs += output_tokens
            if created[:10] == now[:10]:
                daily += amount
            if created[:7] == now[:7]:
                monthly += amount
        return {
            "cost_usd": str(total),
            "daily_cost_usd": str(daily),
            "monthly_cost_usd": str(monthly),
            "reserved_usd": str(reserved),
            "requests": len(rows),
            "settled_requests": settled,
            "unresolved_requests": len(rows) - settled,
            "input_tokens": inputs,
            "cached_input_tokens": cached,
            "output_tokens": outputs,
        }

    @staticmethod
    def _rows(db: sqlite3.Connection) -> list[BudgetRow]:
        return cast(
            list[BudgetRow],
            db.execute(
                "SELECT created,reserved,cost,input_tokens,cached_tokens,output_tokens FROM requests"
            ).fetchall(),
        )

    def reserve(self, amount: Decimal) -> str:
        if not amount.is_finite() or amount < 0:
            raise ValueError("Invalid reservation amount")
        now = datetime.now(UTC).isoformat()
        request_id = uuid.uuid4().hex
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            totals = self._totals(self._rows(db), now)
            held = Decimal(totals["reserved_usd"])
            if (
                Decimal(totals["daily_cost_usd"]) + held + amount > self.daily
                or Decimal(totals["monthly_cost_usd"]) + held + amount > self.monthly
            ):
                raise BudgetExceeded("Local API budget exhausted; new paid requests stopped")
            db.execute(
                "INSERT INTO requests (id,created,reserved) VALUES (?,?,?)",
                (request_id, now, str(amount)),
            )
        return request_id

    def settle(
        self, request_id: str, cost: Decimal, inputs: int, cached: int, outputs: int
    ) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE requests SET cost=?,input_tokens=?,cached_tokens=?,output_tokens=? "
                "WHERE id=? AND cost IS NULL",
                (str(cost), inputs, cached, outputs, request_id),
            )

    def usage(self) -> BudgetUsage:
        with self._connect() as db:
            totals = self._totals(self._rows(db), datetime.now(UTC).isoformat())
        return {
            **totals,
            "daily_limit_usd": str(self.daily),
            "monthly_limit_usd": str(self.monthly),
            "budget_usd": str(self.daily),
            "daily_budget_usd": str(self.daily),
            "monthly_budget_usd": str(self.monthly),
            "tokens": totals["input_tokens"] + totals["output_tokens"],
            "budget_timezone": "UTC",
            "accounting": "local conservative estimates; unresolved reservations remain held",
        }

    def pending_request_ids(self) -> list[str]:
        """Expose stable unresolved-operation IDs without releasing their budget holds."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT id FROM requests WHERE cost IS NULL ORDER BY created,id"
            ).fetchall()
        return [str(row[0]) for row in rows]

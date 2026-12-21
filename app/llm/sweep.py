"""Settle stale LLM budget reservations (R-08).

    python -m app.llm.sweep                       # settle by the configured action
    python -m app.llm.sweep --action release      # return them instead of charging
    python -m app.llm.sweep --older-than-minutes 30
    python -m app.llm.sweep --reset-orphaned-totals   # once, after upgrading

The call path already runs the sweeper every few minutes per process; this is
for an operator, a cron job, or the one-off repair after the migration that
added `llm_budget_reservations`.
"""

from __future__ import annotations

import argparse
from datetime import timedelta

from app.llm.ledger import ProjectBudgetLedger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.llm.sweep", description=__doc__)
    parser.add_argument(
        "--older-than-minutes",
        type=int,
        default=None,
        help="Age for kept reservations; open ones also wait out the longest call.",
    )
    parser.add_argument("--action", choices=("charge", "release"), default=None)
    parser.add_argument(
        "--reset-orphaned-totals",
        action="store_true",
        help="Recompute reserved totals from the reservation rows. No calls may be in flight.",
    )
    args = parser.parse_args(argv)

    ledger = ProjectBudgetLedger()
    if args.reset_orphaned_totals:
        print(f"ledger rows corrected: {ledger.recompute_reserved()}")
    older = (
        timedelta(minutes=args.older_than_minutes) if args.older_than_minutes is not None else None
    )
    result = ledger.sweep_stale(older_than=older, action=args.action)
    print(f"settled {result.settled} reservation(s) by {result.action}: {result.cost_inr}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

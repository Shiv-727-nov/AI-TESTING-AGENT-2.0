"""The suite must not grow the `llm_budget_ledger` it meters against.

`ProjectBudgetLedger` commits every write on its **own** connection, on purpose:
a reservation has to survive the rollback of the failed run that incurred it
(see `app.llm.ledger`). `db_session`'s rollback therefore cannot reach those
rows, and for a while nothing else removed them either - each of the 52 tests in
`test_llm_project_budget.py` and `test_llm_cost_guard.py` metered a freshly
generated scope and left one committed row behind for good, so the test database
gained 52 rows per full run without bound.

`ledger_scopes_cleaned` (in `conftest.py`) now removes them. These tests pin the
two properties that make that cleanup trustworthy, and they are deliberately
*about the fixture* rather than about the budget: the application's accounting
semantics are unchanged, so the thing worth regression-testing is the isolation.

Both drive a real pytest run in a subprocess, because a fixture's teardown is
not observable from inside the test it wraps - the row is still there while the
test that made it is running, which is exactly what lets those 52 tests assert
on it. No provider is called: the modules exercised here use `FakeProvider`.
"""

import os
import subprocess
import sys
import uuid
from pathlib import Path

import sqlalchemy as sa

from app.models.budget import LLMBudgetLedger

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LEDGER = LLMBudgetLedger.__table__

#: One real ledger module, run end to end. Enough to prove the property - every
#: test in it meters its own scope - without paying for both modules twice.
LEDGER_MODULE = "tests/test_llm_cost_guard.py"


def run_pytest(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run pytest in a clean interpreter against the same test database."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *arguments],
        cwd=PROJECT_ROOT,
        env=os.environ.copy(),  # carries DATABASE_URL, so the child meters the same rows
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout[-3000:]}\n{result.stderr[-2000:]}"
    return result


def scopes(engine: sa.Engine) -> set[str]:
    with engine.begin() as connection:
        return set(connection.execute(sa.select(LEDGER.c.scope)).scalars())


def test_repeated_runs_leave_no_ledger_rows_behind(db_engine: sa.Engine) -> None:
    """The reported defect, stated as a property: run it twice, gain nothing.

    Before the fixture existed this failed by 26 rows on the first run and 52 on
    the second, which is how an unbounded leak looks from the outside.
    """
    before = scopes(db_engine)

    run_pytest(LEDGER_MODULE)
    after_one = scopes(db_engine)
    run_pytest(LEDGER_MODULE)
    after_two = scopes(db_engine)

    assert after_one == before, "the first run left rows behind"
    assert after_two == before, "repeated runs accumulate rows"


def test_the_cleanup_only_removes_rows_the_test_created(db_engine: sa.Engine) -> None:
    """Scoped to test-owned data, by identity rather than by name.

    The fixture records the scopes present before a test and deletes only the
    ones that appeared during it. A `test-%` prefix match would have been
    shorter, but it would also be a standing rule about what a real scope may be
    called - and this is the test that would not have caught the difference.
    This sentinel is named like the suite's own rows precisely so that a
    prefix-matching implementation would delete it and fail here.
    """
    sentinel = f"test-sentinel-{uuid.uuid4().hex[:8]}"
    with db_engine.begin() as connection:
        connection.execute(sa.insert(LEDGER).values(scope=sentinel, calls_made=7))
    try:
        run_pytest(LEDGER_MODULE, "-k", "test_a_text_call_reserves_the_correct_inr")

        with db_engine.begin() as connection:
            survived = connection.execute(
                sa.select(LEDGER.c.calls_made).where(LEDGER.c.scope == sentinel)
            ).one_or_none()
        assert survived is not None, "the cleanup deleted a row it did not create"
        assert survived[0] == 7, "and it must not have been modified either"
    finally:
        # This module does not use `ledger_scopes_cleaned`, so it owns its own
        # row and removes it explicitly - including when the assertions fail.
        with db_engine.begin() as connection:
            connection.execute(sa.delete(LEDGER).where(LEDGER.c.scope == sentinel))

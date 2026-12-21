"""Server-side paging for list endpoints (R-R1).

Lists keep their existing response shape - a JSON array, or the object an
endpoint already returned - so no client has to change. Paging is two optional
query parameters, and the size of the whole list is reported in the
`X-Total-Count` header, so a client that wants every row can walk the pages and
one that never asks still gets the first `DEFAULT_LIMIT` rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, TypeVar

import sqlalchemy as sa
from fastapi import Depends, Query, Response

DEFAULT_LIMIT = 200
MAX_LIMIT = 1000
TOTAL_HEADER = "X-Total-Count"

S = TypeVar("S", bound=sa.Select)


@dataclass(frozen=True)
class PageParams:
    limit: int = DEFAULT_LIMIT
    offset: int = 0

    def apply(self, query: S) -> S:
        return query.limit(self.limit).offset(self.offset)


def page_params(
    limit: Annotated[
        int, Query(ge=1, le=MAX_LIMIT, description="Rows per page (default 200, at most 1000).")
    ] = DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0, description="Rows to skip.")] = 0,
) -> PageParams:
    return PageParams(limit=limit, offset=offset)


Page = Annotated[PageParams, Depends(page_params)]


def set_total(response: Response, total: int) -> None:
    """Report the size of the whole list, whatever page was asked for."""
    response.headers[TOTAL_HEADER] = str(total)

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base
from app.models.mixins import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.project import Project


class Website(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "websites"

    name: Mapped[str] = mapped_column(sa.String(255))
    base_url: Mapped[str] = mapped_column(sa.String(2048))

    projects: Mapped[list[Project]] = relationship(back_populates="website")

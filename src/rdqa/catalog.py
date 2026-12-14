"""Data catalog (PostgreSQL in the stack, SQLite in tests) defined with SQLAlchemy 2."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Asset(Base):
    """One ingested item: a camera frame or a robot episode."""

    __tablename__ = "assets"
    __table_args__ = (UniqueConstraint("uid", "variant", name="uq_asset_uid_variant"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))  # kitti_frame | episode
    source: Mapped[str] = mapped_column(String(32))  # kitti_raw | lerobot
    uid: Mapped[str] = mapped_column(String(128), index=True)
    variant: Mapped[str] = mapped_column(String(32), default="clean")  # clean | faulty
    split: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    group: Mapped[str | None] = mapped_column(String(64), nullable=True)  # drive / skill
    uri: Mapped[str] = mapped_column(String(512))
    sha256: Mapped[str] = mapped_column(String(64))
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_frames: Mapped[int | None] = mapped_column(Integer, nullable=True)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)
    qc_passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class QCResult(Base):
    __tablename__ = "qc_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), index=True)
    check: Mapped[str] = mapped_column(String(64))
    passed: Mapped[bool] = mapped_column(Boolean)
    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    detail: Mapped[str] = mapped_column(String(512), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Label(Base):
    __tablename__ = "labels"

    id: Mapped[int] = mapped_column(primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), index=True)
    cls: Mapped[str] = mapped_column(String(32))
    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    mask_fill: Mapped[float | None] = mapped_column(Float, nullable=True)  # SAM mask area / box area
    source: Mapped[str] = mapped_column(String(32), default="gdino")  # gdino | review
    status: Mapped[str] = mapped_column(String(16), default="auto")  # auto|accepted|fixed|deleted|added
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    def box(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


class ReviewItem(Base):
    __tablename__ = "review_queue"

    id: Mapped[int] = mapped_column(primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), unique=True)
    priority: Mapped[float] = mapped_column(Float)
    reasons: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(16), default="pending")  # pending | done
    reviewer: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class LabelCorrection(Base):
    __tablename__ = "label_corrections"

    id: Mapped[int] = mapped_column(primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), index=True)
    label_id: Mapped[int | None] = mapped_column(ForeignKey("labels.id"), nullable=True)
    action: Mapped[str] = mapped_column(String(16))  # accept | fix | delete | add
    old: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    new: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    reviewer: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class StageRun(Base):
    __tablename__ = "stage_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    stage: Mapped[str] = mapped_column(String(64))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    duration_s: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16))
    info: Mapped[dict] = mapped_column(JSON, default=dict)


_engines: dict[str, object] = {}


def get_engine(url: str):
    if url not in _engines:
        kw = {"future": True}
        if url.startswith("sqlite"):
            kw["connect_args"] = {"check_same_thread": False}
        else:
            kw["pool_pre_ping"] = True
        _engines[url] = create_engine(url, **kw)
    return _engines[url]


def init_db(url: str, drop: bool = False):
    eng = get_engine(url)
    if drop:
        Base.metadata.drop_all(eng)
    Base.metadata.create_all(eng)
    return eng


def session_factory(url: str) -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(url), expire_on_commit=False)


def assets_by_split(s: Session, split: str, kind: str = "kitti_frame", variant: str = "clean") -> list[Asset]:
    q = select(Asset).where(Asset.split == split, Asset.kind == kind, Asset.variant == variant).order_by(Asset.uid)
    return list(s.scalars(q))

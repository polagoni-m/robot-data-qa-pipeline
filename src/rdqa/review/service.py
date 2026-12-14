"""Review-queue operations shared by the web API and scripted reviewers."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..catalog import Asset, Label, LabelCorrection, ReviewItem

ACTIONS = {"accept", "fix", "delete", "add"}


class ReviewError(ValueError):
    pass


def list_queue(s: Session, status: str | None = "pending") -> list[dict]:
    q = select(ReviewItem, Asset).join(Asset, Asset.id == ReviewItem.asset_id).order_by(ReviewItem.priority.desc())
    if status:
        q = q.where(ReviewItem.status == status)
    return [{"asset_id": a.id, "uid": a.uid, "priority": r.priority, "reasons": r.reasons, "status": r.status}
            for r, a in s.execute(q)]


def frame_labels(s: Session, asset_id: int, min_score: float = 0.0) -> list[dict]:
    q = select(Label).where(Label.asset_id == asset_id, Label.status != "deleted").order_by(Label.id)
    out = []
    for lb in s.scalars(q):
        if lb.score is not None and lb.score < min_score and lb.status == "auto":
            continue
        out.append({"id": lb.id, "cls": lb.cls, "box": [round(v, 1) for v in lb.box()], "score": lb.score,
                    "mask_fill": lb.mask_fill, "status": lb.status, "source": lb.source})
    return out


def _box(v) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        raise ReviewError("box must be [x1, y1, x2, y2]")
    x1, y1, x2, y2 = (float(t) for t in v)
    if x2 <= x1 or y2 <= y1:
        raise ReviewError("box must have x2 > x1 and y2 > y1")
    return [x1, y1, x2, y2]


def apply_review(s: Session, asset_id: int, reviewer: str, actions: list[dict], classes: list[str]) -> dict:
    """Apply reviewer actions to one frame atomically and close its queue item."""
    item = s.scalars(select(ReviewItem).where(ReviewItem.asset_id == asset_id)).first()
    if item is None:
        raise ReviewError(f"asset {asset_id} is not in the review queue")
    counts = {a: 0 for a in ACTIONS}
    for act in actions:
        kind = act.get("action")
        if kind not in ACTIONS:
            raise ReviewError(f"unknown action {kind!r}")
        if kind == "add":
            cls = act.get("cls")
            if cls not in classes:
                raise ReviewError(f"unknown class {cls!r}")
            b = _box(act.get("box"))
            lb = Label(asset_id=asset_id, cls=cls, x1=b[0], y1=b[1], x2=b[2], y2=b[3], score=None,
                       source="review", status="added")
            s.add(lb)
            s.flush()
            s.add(LabelCorrection(asset_id=asset_id, label_id=lb.id, action="add", old=None,
                                  new={"cls": cls, "box": b}, reviewer=reviewer))
        else:
            lb = s.get(Label, act.get("label_id"))
            if lb is None or lb.asset_id != asset_id:
                raise ReviewError(f"label {act.get('label_id')} does not belong to asset {asset_id}")
            old = {"cls": lb.cls, "box": lb.box(), "status": lb.status}
            new = None
            if kind == "accept":
                lb.status = "accepted"
            elif kind == "delete":
                lb.status = "deleted"
            elif kind == "fix":
                b = _box(act.get("box") or lb.box())
                cls = act.get("cls") or lb.cls
                if cls not in classes:
                    raise ReviewError(f"unknown class {cls!r}")
                lb.x1, lb.y1, lb.x2, lb.y2 = b
                lb.cls = cls
                lb.status = "fixed"
                new = {"cls": cls, "box": b}
            s.add(LabelCorrection(asset_id=asset_id, label_id=lb.id, action=kind, old=old, new=new, reviewer=reviewer))
        counts[kind] += 1
    item.status = "done"
    item.reviewer = reviewer
    item.reviewed_at = datetime.now(timezone.utc)
    s.commit()
    return counts

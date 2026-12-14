"""Review web app: FastAPI JSON API + one static HTML/JS page.

Run: uvicorn rdqa.review.app:app --port 18080
"""

from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from ..catalog import Asset, init_db, session_factory
from ..config import Settings, get_settings, load_params
from ..storage import get_store
from .service import ReviewError, apply_review, frame_labels, list_queue

STATIC = Path(__file__).parent / "static"


class Action(BaseModel):
    action: str
    label_id: int | None = None
    cls: str | None = None
    box: list[float] | None = None


class ReviewIn(BaseModel):
    reviewer: str = Field(min_length=1, max_length=64)
    actions: list[Action]


def create_app(settings: Settings | None = None, store=None, classes: list[str] | None = None) -> FastAPI:
    settings = settings or get_settings()
    init_db(settings.db_url)
    Session = session_factory(settings.db_url)
    classes = classes or load_params()["classes"]
    app = FastAPI(title="rdqa review")
    state = {"store": store}

    def get_s():
        with Session() as s:
            yield s

    def get_store_():
        if state["store"] is None:
            state["store"] = get_store(settings)
        return state["store"]

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.get("/api/classes")
    def get_classes():
        return classes

    @app.get("/api/queue")
    def queue(status: str | None = "pending", s=Depends(get_s)):
        return list_queue(s, None if status == "all" else status)

    @app.get("/api/frames/{asset_id}")
    def frame(asset_id: int, s=Depends(get_s)):
        a = s.get(Asset, asset_id)
        if a is None:
            raise HTTPException(404, "no such asset")
        return {"asset_id": a.id, "uid": a.uid, "width": a.width, "height": a.height,
                "labels": frame_labels(s, asset_id, min_score=0.25)}

    @app.get("/api/frames/{asset_id}/image")
    def image(asset_id: int, s=Depends(get_s), store=Depends(get_store_)):
        a = s.get(Asset, asset_id)
        if a is None:
            raise HTTPException(404, "no such asset")
        return Response(store.get(a.meta["key"]), media_type="image/png")

    @app.post("/api/frames/{asset_id}/review")
    def review(asset_id: int, body: ReviewIn, s=Depends(get_s)):
        try:
            counts = apply_review(s, asset_id, body.reviewer, [a.model_dump() for a in body.actions], classes)
        except ReviewError as e:
            s.rollback()
            raise HTTPException(422, str(e)) from e
        return {"asset_id": asset_id, "applied": counts}

    return app


def __getattr__(name):  # lazy module-level app for `uvicorn rdqa.review.app:app`
    if name == "app":
        return create_app()
    raise AttributeError(name)

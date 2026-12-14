import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from rdqa.catalog import Asset, Label, LabelCorrection, ReviewItem, init_db, session_factory
from rdqa.config import Settings
from rdqa.review.app import create_app
from rdqa.storage import LocalStore

CLASSES = ["car", "pedestrian", "cyclist"]


@pytest.fixture()
def env(tmp_path):
    url = f"sqlite:///{tmp_path / 'cat.db'}"
    settings = Settings(storage_backend="local", local_store=tmp_path / "store", db_url=url)
    init_db(url)
    store = LocalStore(tmp_path / "store", "raw")
    buf = io.BytesIO()
    Image.fromarray(np.zeros((40, 80, 3), dtype=np.uint8)).save(buf, format="PNG")
    store.put("kitti/x.png", buf.getvalue())
    S = session_factory(url)
    with S() as s:
        a = Asset(kind="kitti_frame", source="kitti_raw", uid="d/0001", split="train_pool", uri="file://x",
                  sha256="0" * 64, width=80, height=40, meta={"key": "kitti/x.png"})
        b = Asset(kind="kitti_frame", source="kitti_raw", uid="d/0002", split="train_pool", uri="file://y",
                  sha256="1" * 64, meta={"key": "kitti/x.png"})
        s.add_all([a, b])
        s.flush()
        labels = [Label(asset_id=a.id, cls="car", x1=1, y1=1, x2=20, y2=20, score=0.9),
                  Label(asset_id=a.id, cls="car", x1=30, y1=1, x2=50, y2=20, score=0.4),
                  Label(asset_id=a.id, cls="pedestrian", x1=60, y1=1, x2=70, y2=30, score=0.3),
                  Label(asset_id=a.id, cls="car", x1=0, y1=0, x2=5, y2=5, score=0.1)]  # below display threshold
        s.add_all(labels)
        s.add(ReviewItem(asset_id=a.id, priority=3.0, reasons={"uncertain": 2, "loose": 0, "disagree": 1}))
        s.commit()
        ids = {"asset": a.id, "other": b.id, "labels": [lb.id for lb in labels]}
    client = TestClient(create_app(settings, store=store, classes=CLASSES))
    return client, S, ids


def test_index_and_queue(env):
    client, _, ids = env
    assert client.get("/").status_code == 200
    q = client.get("/api/queue").json()
    assert [it["asset_id"] for it in q] == [ids["asset"]]
    assert q[0]["reasons"]["disagree"] == 1


def test_frame_and_image(env):
    client, _, ids = env
    f = client.get(f"/api/frames/{ids['asset']}").json()
    assert len(f["labels"]) == 3  # the 0.1-score label is hidden
    r = client.get(f"/api/frames/{ids['asset']}/image")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert client.get("/api/frames/9999").status_code == 404


def test_review_writes_corrections_and_closes_item(env):
    client, S, ids = env
    l1, l2, l3, _ = ids["labels"]
    body = {"reviewer": "alice", "actions": [
        {"action": "accept", "label_id": l1},
        {"action": "fix", "label_id": l2, "box": [28, 2, 52, 22]},
        {"action": "delete", "label_id": l3},
        {"action": "add", "cls": "cyclist", "box": [5, 22, 15, 39]},
    ]}
    r = client.post(f"/api/frames/{ids['asset']}/review", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["applied"] == {"accept": 1, "fix": 1, "delete": 1, "add": 1}
    with S() as s:
        st = {lb.id: lb for lb in s.scalars(select(Label))}
        assert st[l1].status == "accepted"
        assert st[l2].status == "fixed" and st[l2].box() == [28, 2, 52, 22]
        assert st[l3].status == "deleted"
        added = [lb for lb in st.values() if lb.status == "added"]
        assert len(added) == 1 and added[0].cls == "cyclist" and added[0].source == "review"
        corr = list(s.scalars(select(LabelCorrection)))
        assert len(corr) == 4 and {c.reviewer for c in corr} == {"alice"}
        item = s.scalars(select(ReviewItem)).one()
        assert item.status == "done" and item.reviewer == "alice"
    assert client.get("/api/queue").json() == []
    assert len(client.get("/api/queue?status=all").json()) == 1


@pytest.mark.parametrize("action", [
    {"action": "rename", "label_id": 1},
    {"action": "add", "cls": "truck", "box": [0, 0, 5, 5]},
    {"action": "add", "cls": "car", "box": [10, 10, 5, 5]},
    {"action": "fix", "label_id": 99999, "box": [0, 0, 5, 5]},
])
def test_invalid_actions_rejected_without_side_effects(env, action):
    client, S, ids = env
    r = client.post(f"/api/frames/{ids['asset']}/review", json={"reviewer": "bob", "actions": [action]})
    assert r.status_code == 422
    with S() as s:
        assert s.scalars(select(ReviewItem)).one().status == "pending"
        assert list(s.scalars(select(LabelCorrection))) == []


def test_frame_not_in_queue_rejected(env):
    client, _, ids = env
    r = client.post(f"/api/frames/{ids['other']}/review", json={"reviewer": "bob", "actions": []})
    assert r.status_code == 422

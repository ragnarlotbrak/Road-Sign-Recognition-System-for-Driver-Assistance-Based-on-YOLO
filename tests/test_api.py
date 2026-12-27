import csv
import os
import time

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.jobs import JobQueue
from app.signs import NAMES


@pytest.fixture
def client(tracker, tmp_path):
    client = TestClient(main.create_app(JobQueue(lambda: tracker, tmp_path / "up", tmp_path / "res")))
    client.dirs = tmp_path
    return client


def wait(client, job_id):
    for _ in range(200):
        job = client.get(f"/api/v1/videos/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def post(client, data, name="road.mp4"):
    return client.post("/api/v1/videos", files={"file": (name, data)})


def test_core_scenario(client, video):
    r = post(client, video.read_bytes())
    assert r.status_code == 202
    job = wait(client, r.json()["id"])
    assert job["status"] == "done"
    assert [w["sign"] for w in job["result"]["warnings"]] == ["Stop"]
    assert client.get(f"/api/v1/videos/{job['id']}/video").headers["content-type"] == "video/mp4"


def test_wrong_type(client):
    assert post(client, b"text", "notes.txt").status_code == 415


def test_empty_file(client):
    assert post(client, b"").status_code == 400


def test_too_large_file_is_removed(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_BYTES", 10)
    assert post(client, b"x" * 11).status_code == 413
    assert list((client.dirs / "up").iterdir()) == []


def test_damaged_file_and_server_still_works(client, video):
    job = wait(client, post(client, b"broken" * 500).json()["id"])
    assert job["status"] == "failed" and "damaged" in job["error"]
    assert wait(client, post(client, video.read_bytes()).json()["id"])["status"] == "done"


def test_client_file_name_is_not_used_as_path(client, video):
    job = wait(client, post(client, video.read_bytes(), "../../evil.mp4").json()["id"])
    assert job["status"] == "done"
    assert not list(client.dirs.rglob("evil*")) and not (client.dirs.parent / "evil.mp4").exists()


def test_upload_is_deleted_after_processing(client, video):
    wait(client, post(client, video.read_bytes()).json()["id"])
    time.sleep(0.1)
    assert list((client.dirs / "up").iterdir()) == []


def test_unknown_job(client):
    assert client.get("/api/v1/videos/nope").status_code == 404


def test_page_is_served_and_has_a_picture_for_every_sign(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert [name for name in NAMES.values() if f'"{name}": ' not in r.text] == []


def test_csv_has_the_same_rows_as_the_result(client, video):
    job = wait(client, post(client, video.read_bytes()).json()["id"])
    r = client.get(f"/api/v1/videos/{job['id']}/warnings.csv")
    assert r.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(r.text.splitlines()))
    assert rows == [{k: str(v) for k, v in w.items()} for w in job["result"]["warnings"]] and len(rows) == 1


def test_csv_and_video_of_an_unknown_job(client):
    assert [client.get(f"/api/v1/videos/nope/{part}").status_code for part in ("warnings.csv", "video")] == [404, 404]


def test_part_of_the_video_can_be_requested(client, video):
    """Browsers need it to jump to a warning."""
    job = wait(client, post(client, video.read_bytes()).json()["id"])
    r = client.get(f"/api/v1/videos/{job['id']}/video", headers={"Range": "bytes=0-9"})
    assert r.status_code == 206 and len(r.content) == 10


def test_only_own_old_files_are_deleted(client, tracker, tmp_path):
    queue = JobQueue(lambda: tracker, tmp_path / "up", tmp_path / "res")
    old, new, upload = queue.results / f"{'a' * 32}.mp4", queue.results / f"{'b' * 32}.mp4", queue.uploads / f"{'c' * 32}.avi"
    foreign = queue.results / "my holiday.mp4"
    for path in (old, new, upload, foreign):
        path.write_bytes(b"x")
        if path != new:
            os.utime(path, (time.time() - 25 * 3600,) * 2)
    queue.delete_old_files()
    assert [p.exists() for p in (old, upload, new, foreign)] == [False, False, True, True]

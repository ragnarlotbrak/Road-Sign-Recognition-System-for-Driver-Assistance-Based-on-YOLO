import csv
import io
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from app.detector import YoloSignTracker
from app.jobs import JobQueue

ALLOWED = {".mp4", ".avi", ".mov"}
MAX_BYTES = 300 * 1024 * 1024
CHUNK = 1024 * 1024
PAGE = Path(__file__).parent / "static" / "index.html"
CSV_COLUMNS = ["time_s", "first_seen_s", "sign", "confidence", "track_id"]


def create_app(queue=None):
    queue = queue or JobQueue(YoloSignTracker)

    @asynccontextmanager
    async def lifespan(app):
        queue.clean_every_hour()
        yield

    app = FastAPI(title="Road Sign Recognition API", version="0.3.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(PAGE)

    @app.post("/api/v1/videos", status_code=202)
    def upload_video(file: UploadFile = File(...)):
        extension = Path(file.filename or "").suffix.lower()
        if extension not in ALLOWED:
            raise HTTPException(415, f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED))}.")
        job_id, path = queue.new_upload(extension)
        size = 0
        with open(path, "wb") as target:
            while chunk := file.file.read(CHUNK):
                size += len(chunk)
                if size > MAX_BYTES:
                    break
                target.write(chunk)
        if size == 0 or size > MAX_BYTES:
            path.unlink()
            raise HTTPException(*((413, "The file is larger than 300 MB.") if size else (400, "The file is empty.")))
        return queue.submit(job_id, path)

    @app.get("/api/v1/videos/{job_id}")
    def job_status(job_id: str):
        job = queue.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown job.")
        return job

    def finished(job_id):
        job = queue.get(job_id)
        if job is None or job["status"] != "done":
            raise HTTPException(404, "The result is not ready.")
        return job

    @app.get("/api/v1/videos/{job_id}/warnings.csv")
    def job_csv(job_id: str):
        text = io.StringIO()
        writer = csv.DictWriter(text, CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(finished(job_id)["result"]["warnings"])
        return Response(text.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="warnings.csv"'})

    @app.get("/api/v1/videos/{job_id}/video")
    def job_video(job_id: str):
        finished(job_id)
        return FileResponse(queue.video_path(job_id), media_type="video/mp4")

    return app


app = create_app()

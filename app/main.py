from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.detector import YoloSignTracker
from app.jobs import JobQueue

ALLOWED = {".mp4", ".avi", ".mov"}
MAX_BYTES = 300 * 1024 * 1024
CHUNK = 1024 * 1024


def create_app(queue=None):
    app = FastAPI(title="Road Sign Recognition API", version="0.2.0")
    queue = queue or JobQueue(YoloSignTracker)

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

    @app.get("/api/v1/videos/{job_id}/video")
    def job_video(job_id: str):
        job = queue.get(job_id)
        if job is None or job["status"] != "done":
            raise HTTPException(404, "The result is not ready.")
        return FileResponse(queue.video_path(job_id), media_type="video/mp4")

    return app


app = create_app()

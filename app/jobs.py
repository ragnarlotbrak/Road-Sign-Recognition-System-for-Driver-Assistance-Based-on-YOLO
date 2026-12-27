"""In-process job queue (ADR-003): one worker, one video at a time, state kept in memory."""
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.cv_pipeline import InvalidVideo, process_video

log = logging.getLogger(__name__)


class JobQueue:
    def __init__(self, tracker_factory, uploads=Path("uploads"), results=Path("results")):
        self._tracker_factory, self._tracker = tracker_factory, None
        self.uploads, self.results = Path(uploads), Path(results)
        self.uploads.mkdir(exist_ok=True)
        self.results.mkdir(exist_ok=True)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._jobs = {}

    def new_upload(self, extension):
        """Server-side name for an upload. The name sent by the client is never used as a path (SEC-01)."""
        job_id = uuid.uuid4().hex
        return job_id, self.uploads / f"{job_id}{extension}"

    def submit(self, job_id, input_path):
        self._jobs[job_id] = {"id": job_id, "status": "queued"}
        self._pool.submit(self._run, job_id, input_path)
        return self._jobs[job_id]

    def get(self, job_id):
        return self._jobs.get(job_id)

    def video_path(self, job_id):
        return self.results / f"{job_id}.mp4"

    def _run(self, job_id, input_path):
        self._jobs[job_id] = {"id": job_id, "status": "processing"}
        try:
            if self._tracker is None:
                self._tracker = self._tracker_factory()
            result = process_video(input_path, self._tracker, self.video_path(job_id))
            self._jobs[job_id] = {"id": job_id, "status": "done", "model": self._tracker.model_path,
                                  "placeholder_model": self._tracker.is_placeholder, "result": result}
        except InvalidVideo as e:
            self._jobs[job_id] = {"id": job_id, "status": "failed", "error": str(e)}
        except Exception:
            log.exception("job %s failed", job_id)
            self._jobs[job_id] = {"id": job_id, "status": "failed", "error": "Internal processing error."}
        finally:
            Path(input_path).unlink(missing_ok=True)  # SEC-03: uploaded videos are not kept

import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from server.jobs import Job, JobManager
from server.schemas import RunConfig


def config(name: str, device: str = "cpu") -> RunConfig:
    return RunConfig(name=name, count=10, steps=1, n_samples=1, device=device)


class JobManagerTests(unittest.TestCase):
    def test_failed_job_does_not_stop_later_queued_job(self):
        manager = JobManager()
        completed = threading.Event()
        observed = []

        def run(job):
            observed.append((job.config.name, job.config.device))
            if job.config.name == "bad":
                raise RuntimeError("intentional failure")
            job.update(status="done")
            completed.set()

        with patch.object(manager, "_run", side_effect=run):
            bad = manager.submit(config("bad", "cuda"))
            good = manager.submit(config("good", "cpu"))
            self.assertTrue(completed.wait(2), "later queued job did not run")
            self.assertEqual([("bad", "cuda"), ("good", "cpu")], observed)
            self.assertEqual("failed", bad.status)
            self.assertIn("intentional failure", bad.error)
            self.assertEqual("done", good.status)

    def test_stderr_is_drained_while_progress_is_read(self):
        manager = JobManager()
        job = Job(config("noisy"))
        # The child emits substantially more than a typical pipe buffer before
        # writing its JSONL progress line.  Reading stderr only after wait would
        # deadlock this test.
        script = (
            "import sys; sys.stderr.write('x'*200000); sys.stderr.flush(); "
            "print('{\\\"type\\\": \\\"progress\\\", \\\"step\\\": 1, "
            "\\\"total\\\": 1, \\\"mmd\\\": 0.25}', flush=True)"
        )
        real_popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as directory, \
                patch("server.jobs.EXPERIMENTS_ROOT", Path(directory)), \
                patch("server.jobs.subprocess.Popen",
                      side_effect=lambda *args, **kwargs: real_popen(
                          [sys.executable, "-c", script], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True)):
            manager._run(job)
        self.assertEqual("done", job.status)
        self.assertEqual([1], job.curve_steps)
        self.assertEqual([0.25], job.curve_mmd)


if __name__ == "__main__":
    unittest.main()

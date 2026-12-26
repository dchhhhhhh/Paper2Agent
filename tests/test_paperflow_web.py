"""Network-free HTTP tests. Optional web dependencies and httpx are required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    from fastapi.testclient import TestClient
    import httpx
    from paperflow.web import build_app
except ImportError:
    build_app = None

from paperflow.store import Job, atomic, canonical
from paperflow.presentation import progress, summarize
from run_experiment import exclusive_run


class PersistenceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Job.create(Path(tmp.name), "dkd")

    def test_abandoned_worker_is_not_permanently_running(self):
        self.job.event("verify", "running", "Checking")
        with exclusive_run(self.job.path):
            self.assertEqual(summarize(self.job)["status"], "running")
        self.assertEqual(summarize(Job(self.job.path))["status"], "interrupted")

    def test_transient_windows_reader_does_not_interrupt_a_step(self):
        original = Path.replace
        count = []
        def transient(file, target):
            count.append(target)
            if len(count) < 3:
                raise PermissionError("reader holds previous state")
            return original(file, target)
        with patch.object(Path, "replace", transient):
            self.job.event("review", "ready", "saved")
        self.assertEqual(len(count), 3)
        self.assertEqual(Job(self.job.path).state["status"], "ready")
        self.assertEqual(list(self.job.path.glob("*.tmp")), [])

    def test_permanent_failure_keeps_last_complete_state(self):
        with patch.object(Path, "replace", side_effect=PermissionError()), \
                patch("paperflow.store.time.sleep"), self.assertRaises(PermissionError):
            self.job.event("review", "ready", "not saved")
        self.assertEqual(Job(self.job.path).state["status"], "created")
        self.assertEqual(list(self.job.path.glob("*.tmp")), [])

    def test_training_progress_is_not_a_test_result(self):
        out = self.job.path/"training/cpu"
        atomic(out/"progress.json", canonical({"updates": 32, "total_updates": 782, "epoch": 1}))
        self.assertAlmostEqual(progress(self.job)["fraction"], 32/782)
        self.assertFalse(self.job.has("result.json"))


@unittest.skipUnless(build_app, "Install requirements-web.txt and httpx to exercise the local UI")
class WebTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app = build_app(self.root)
        self.client = TestClient(self.app, base_url="http://127.0.0.1:8765")
        self.addCleanup(self.close)
        token = self.client.get("/api/desk").json()["token"]
        self.headers = {"x-paperflow": token}

    def close(self):
        self.app.state.desk.pool.shutdown(wait=True)
        self.client.close()

    def post(self, url, data, **kwargs):
        return self.client.post(url, data=data, headers=self.headers, **kwargs)

    def test_guard(self):
        self.assertEqual(self.client.get("/api/desk", headers={"host": "foreign.test"}).status_code, 403)
        self.assertEqual(self.client.get("/api/desk", headers={"origin": "https://example.org"}).status_code, 403)
        self.assertEqual(self.client.post("/api/tasks", data={"profile": "dkd"}).status_code, 403)
        self.assertEqual(self.post("/api/tasks", {"profile": "unknown"}).status_code, 422)
        self.assertEqual(self.client.get("/api/tasks/unknown").status_code, 404)

    def test_nonmatching_upload_zero_calls_survives_restart(self):
        with patch("paperflow.reading.invoke_model") as model:
            added = self.post("/api/tasks", {"profile": "dkd", "mode": "live"},
                              files={"paper": ("untrusted.pdf", b"%PDF-different", "application/pdf")})
            self.assertEqual(added.status_code, 202)
            url = "/api/tasks/"+added.json()["id"]
            self.app.state.desk.pool.shutdown(wait=True)
            before = self.client.get(url).json()
            model.assert_not_called()
        self.assertEqual(before["status"], "waiting_for_input")
        self.assertFalse(before["calls"])
        self.assertFalse(before["approved"])
        self.assertEqual(self.client.get(url+"/paper").status_code, 409)
        second = build_app(self.root)
        with TestClient(second, base_url="http://localhost") as reconnected:
            self.assertEqual(reconnected.get(url).json()["events"], before["events"])
        self.assertEqual(self.client.get(url+"/report").status_code, 200)

    def test_no_arbitrary_read_or_training(self):
        job = Job.create(self.root, "itransformer")
        job.put("r0.py", b"test")
        job.put("secret.json", {"private": True})
        job.flush()
        url = "/api/tasks/"+job.path.name
        self.assertEqual(self.client.get(url+"/assets/secret.json").status_code, 404)
        self.assertEqual(self.client.get(url+"/assets/r0.py").content, b"test")
        self.assertEqual(self.client.get(url+"/assets/last_error.json").status_code, 404)
        self.assertEqual(self.client.get(url+"/kit").status_code, 409)
        self.assertEqual(self.post(url+"/action", {"command": "train"}).status_code, 409)
        self.assertEqual(self.post(url+"/action", {"command": "challenge"}).status_code, 409)
        job.file("r0.py").write_bytes(b"tampered")
        self.assertEqual(self.client.get(url+"/assets/r0.py").status_code, 422)

    def test_active_lock_and_invalid_input_member(self):
        job = Job.create(self.root, "dkd")
        url = "/api/tasks/"+job.path.name
        with exclusive_run(job.path):
            self.assertEqual(self.post(url+"/action", {"command": "continue"}).status_code, 409)
        job.event("inputs", "waiting_for_input", "Invalid paper")
        result = self.post(url+"/material", {"field": "verifier"},
                           files={"file": ("verifier.py", b"not code", "text/plain")})
        self.assertEqual(result.status_code, 400)

    def test_static_entry(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Paper2Agent", response.text)
        self.assertIn("frame-ancestors 'none'", response.headers["content-security-policy"])
        for name in ("app.css", "app.js", "panels.js", "ui.js", "mark.svg"):
            self.assertEqual(self.client.get("/assets/"+name).status_code, 200)


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest

from pathlib import Path
from PIL import Image

from state import reconcile, verify_output, read_jsonl, write_jsonl


class StateTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = [{"job_id": "test_job"}]

    def tearDown(self):
        self.temp.cleanup()

    def evaluate(self, state, exit_code="0:0", output=None):
        attempts = {
            "test_job": [{
                "slurm_job_id": "123",
                "output_path": output,
            }]
        }

        return reconcile(
            self.manifest,
            attempts,
            {"123": (state, exit_code)},
            self.root,
        )[0]["status"]

    def test_pending(self):
        result = reconcile(
            self.manifest, {}, {}, self.root
        )
        self.assertEqual(result[0]["status"], "pending")

    def test_submitted(self):
        self.assertEqual(
            self.evaluate("PENDING"), "submitted"
        )

    def test_running(self):
        self.assertEqual(
            self.evaluate("RUNNING"), "running"
        )

    def test_completed(self):
        Image.new("RGB", (32, 32)).save(
            self.root / "image.png"
        )

        self.assertEqual(
            self.evaluate("COMPLETED", output="image.png"),
            "completed"
        )

    def test_missing_output(self):
        self.assertEqual(
            self.evaluate("COMPLETED"),
            "needs_review"
        )

    def test_corrupted_output(self):
        path = self.root / "corrupted.png"
        path.write_text("invalid image")

        self.assertFalse(verify_output(path))

        self.assertEqual(
            self.evaluate("COMPLETED", output=path.name),
            "needs_review"
        )

    def test_retry(self):
        self.assertEqual(
            self.evaluate("NODE_FAIL", "1:0"),
            "retry"
        )

    def test_failed(self):
        self.assertEqual(
            self.evaluate("FAILED", "1:0"),
            "failed"
        )

    def test_cancelled(self):
        self.assertEqual(
            self.evaluate("CANCELLED by 123"),
            "needs_review"
        )

    def test_unknown(self):
        self.assertEqual(
            self.evaluate("UNKNOWN"),
            "needs_review"
        )

    def test_retry_limit(self):
        attempts = {
            "test_job": [
                {"slurm_job_id": str(i)}
                for i in range(1, 4)
            ]
        }

        result = reconcile(
            self.manifest,
            attempts,
            {"3": ("NODE_FAIL", "1:0")},
            self.root,
            max_retries=2,
        )

        self.assertEqual(result[0]["status"], "failed")

    def test_jsonl_roundtrip(self):
        path = self.root / "state.jsonl"

        write_jsonl(path, self.manifest)

        self.assertEqual(
            read_jsonl(path),
            self.manifest
        )


if __name__ == "__main__":
    unittest.main()

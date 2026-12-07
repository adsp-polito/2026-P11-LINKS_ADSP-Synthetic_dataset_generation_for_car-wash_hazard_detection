import tempfile
import unittest

from pathlib import Path
from resume import can_start


class ResumeTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def evaluate(self, state=None, count=1):

        history = [
            {"slurm_job_id": str(i)}
            for i in range(count)
        ] if state else []

        states = {
            str(count - 1): (state, "1:0")
        } if state else {}

        return can_start(
            history,
            states,
            self.root,
            ["output"],
            max_retries=2,
        )[0]

    def test_new_job(self):
        self.assertTrue(self.evaluate())

    def test_transient_failure(self):
        self.assertTrue(self.evaluate("NODE_FAIL"))

    def test_preempted(self):
        self.assertTrue(self.evaluate("PREEMPTED"))

    def test_completed(self):
        self.assertFalse(self.evaluate("COMPLETED"))

    def test_running(self):
        self.assertFalse(self.evaluate("RUNNING"))

    def test_pending(self):
        self.assertFalse(self.evaluate("PENDING"))

    def test_unknown(self):
        self.assertFalse(self.evaluate("UNKNOWN"))

    def test_permanent_failure(self):
        self.assertFalse(self.evaluate("FAILED"))

    def test_oom(self):
        self.assertFalse(self.evaluate("OUT_OF_MEMORY"))

    def test_retry_limit(self):
        self.assertFalse(self.evaluate("NODE_FAIL", 3))

    def test_existing_output(self):
        (self.root / "output").mkdir()
        self.assertFalse(self.evaluate("NODE_FAIL"))


if __name__ == "__main__":
    unittest.main()

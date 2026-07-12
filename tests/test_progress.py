from __future__ import annotations

import io
import unittest

from seed_transfer.progress import ProgressReporter


class _LogStream(io.StringIO):
    def isatty(self) -> bool:
        return False


class ProgressTests(unittest.TestCase):
    def test_non_tty_output_is_compact(self) -> None:
        stream = _LogStream()
        reporter = ProgressReporter(stream=stream)
        with reporter.task("fit", 3, unit="epochs") as task:
            task.update(1, detail="loss=1.0")
            task.update(2, detail="loss=0.5")
            task.update(3, detail="loss=0.2")
        lines = stream.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("progress:start", lines[0])
        self.assertIn("progress:done", lines[1])
        self.assertIn("loss=0.2", lines[1])

    def test_disabled_reporter_is_silent(self) -> None:
        stream = _LogStream()
        reporter = ProgressReporter(enabled=False, stream=stream)
        with reporter.task("fit", 2) as task:
            task.update(2)
        self.assertEqual(stream.getvalue(), "")


if __name__ == "__main__":
    unittest.main()

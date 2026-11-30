import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class WatchdogTests(unittest.TestCase):
    def run_child(self, folder, cancel):
        scripts = str(Path(__file__).resolve().parents[1] / 'scripts')
        code = (
            'import sys,time; from pathlib import Path; '
            f'sys.path.insert(0, {scripts!r}); '
            'from passive_serial_capture import start_watchdog; '
            f't=start_watchdog(0.2,Path({str(folder)!r}),'
            "{'stage':'simulated_block','received_bytes':0}); "
            + ('t.cancel(); ' if cancel else '')
            + 'time.sleep(0.5)'
        )
        return subprocess.run([sys.executable, '-u', '-c', code], capture_output=True, timeout=5)

    def test_blocked_worker_times_out_and_retains_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_child(Path(directory), False)
            self.assertEqual(result.returncode, 124, result.stderr.decode(errors='replace'))
            report = json.loads((Path(directory) / 'capture-summary.json').read_text())
            self.assertEqual(report['stage'], 'simulated_block')
            self.assertEqual(report['status'], 'hard_timeout')
            self.assertTrue((Path(directory) / 'blocked-stack.txt').exists())

    def test_cancelled_watchdog_allows_normal_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_child(Path(directory), True)
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
            self.assertFalse((Path(directory) / 'capture-summary.json').exists())


if __name__ == '__main__':
    unittest.main()

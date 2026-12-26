"""Exercise the Colab supervisor with real short-lived CPU subprocesses."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest

import r6_colab_driver as driver


@unittest.skipUnless(os.name == 'posix', 'Colab uses POSIX process groups')
class SupervisorTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)
        self.script('fetch_r6_models', "Path('versions.json').touch()")
        self.script('r5_acquire', "Path('r5_raw').mkdir(); Path('r5_raw/raw.done').touch()")
        self.script('nyu', "Path('nyu').mkdir(); Path('nyu/done').touch()")
        self.script('groundtruth', "Path('gt.done').touch()")
        self.script('motion_truth', "Path('tracks').mkdir()")
        self.script('r6_teachers', "Path('r6_prepared').mkdir(); Path('r6_prepared/done').touch()")
        (self.work / 'r5_manifest.json').write_text('{}')

    def script(self, name, body):
        (self.work / (name + '.py')).write_text('from pathlib import Path\nimport os,time\n' + body)

    def prepare(self, timeout=10):
        driver.prepare(self.work, 'r6_prepared', 1, timeout, poll_interval=0.02)

    def test_all_stages(self):
        self.prepare()
        self.assertTrue((self.work / 'tracks/done').exists())
        self.assertTrue((self.work / 'r6_prepared/done').exists())

    def test_failed_child_aborts_and_reaps_sleeping_sibling(self):
        self.script('nyu', "Path('pid').write_text(str(os.getpid())); time.sleep(30)")
        self.script('groundtruth', "while not Path('pid').exists(): time.sleep(.01)\nprint('TUM failed'); exit(2)")
        with self.assertRaisesRegex(RuntimeError, 'groundtruth.*2.*TUM failed'):
            self.prepare()
        with self.assertRaises(ProcessLookupError):
            os.kill(int((self.work / 'pid').read_text()), 0)

    def test_exit_zero_without_marker_is_error(self):
        self.script('fetch_r6_models', 'pass')
        with self.assertRaisesRegex(RuntimeError, 'versions.json'):
            self.prepare()

    def test_stale_marker_does_not_mask_missing_output(self):
        (self.work / 'versions.json').write_text('stale')
        self.script('fetch_r6_models', 'pass')
        with self.assertRaisesRegex(RuntimeError, 'versions.json'):
            self.prepare()

    def test_timeout(self):
        self.script('r5_acquire', 'time.sleep(30)')
        with self.assertRaises(TimeoutError):
            self.prepare(timeout=0.4)

    def test_missing_dependency_fails_before_launch(self):
        (self.work / 'motion_truth.py').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'motion_truth.py'):
            self.prepare()
        self.assertFalse((self.work / 'versions.json').exists())


if __name__ == '__main__':
    unittest.main()

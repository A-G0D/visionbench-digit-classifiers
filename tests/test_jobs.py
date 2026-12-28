from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

from datasets import parse
from jobs import Lab, engine


class JobsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.lab = Lab(self.directory, demo=False)
        self.cfg = dict(dataset=self.lab.default, seed=5, percent=25, methods=["centroid"], passes=1, fresh=False)

    def tearDown(self):
        self.lab.close()

    def wait(self, uid, status):
        for _ in range(250):
            row = next(j for j in self.lab.state()['jobs'] if j['id']==uid)
            if row["status"] == status:
                return row
            time.sleep(.02)
        self.fail(str(row))

    def test_options(self):
        for invalid in [dict(dataset='unknown'), dict(seed=-1), dict(percent=True), dict(methods=[]),
                        dict(methods=['ridge']*2), dict(passes=11), dict(fresh='no')]:
            with self.assertRaises(ValueError):
                self.lab.submit(self.cfg | invalid)
        with self.assertRaisesRegex(RuntimeError, 'already owns'):
            Lab(self.directory)

    def test_worker_failure_restart(self):
        with patch("engine.fit", side_effect=ValueError("test fault")), patch("jobs.traceback.print_exc"):
            uid = self.lab.submit(self.cfg)["id"]
            self.assertEqual(self.wait(uid, 'failed')['error'], 'test fault')
        self.lab.action(uid, 'resume')
        self.wait(uid, 'complete')
        report = parse(self.lab.report(uid))
        self.assertEqual(report["stages"][0]["status"], "hit")
        self.assertEqual(report["attempts"], 2)
        with self.assertRaises(ValueError):
            self.lab.action(uid, 'resume')
        self.lab.close()
        with self.lab.connect() as db:
            db.execute("INSERT INTO jobs(config,created,status) SELECT config,created,'running' FROM jobs")
        self.lab = Lab(self.directory)
        self.wait(uid+1, 'interrupted')
        self.lab.action(uid+1, 'resume')
        self.wait(uid+1, 'complete')
        self.assertEqual(parse(self.lab.report(uid+1))["models"]["centroid"]["model"],
                         report["models"]["centroid"]["model"])

    def test_active_and_queued_cancel(self):
        entered, release = Event(), Event()
        real = engine.fit
        def paused(*args):
            entered.set()
            release.wait(4)
            return real(*args)
        with patch("engine.fit", side_effect=paused):
            uid = self.lab.submit(self.cfg)["id"]
            self.assertTrue(entered.wait(4))
            other = self.lab.submit(self.cfg)["id"]
            self.lab.action(other, "cancel")
            self.wait(other, "canceled")
            self.lab.action(uid, "cancel")
            self.wait(uid, "canceling")
            release.set()
            self.wait(uid, "canceled")
        with self.assertRaises(KeyError):
            self.lab.report(uid)
        self.lab.action(uid, 'resume')
        self.wait(uid, 'complete')
        self.assertEqual(parse(self.lab.report(uid))["stages"][0]["status"], "hit")

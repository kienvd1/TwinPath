"""Jobs on another server: the helpers that run there, and a coordinator that reaches a stand-in for it.

The stand-in is this machine. A script in place of ssh runs the command in a local shell, and the worker has a run
folder of its own, so rsync copies files between two folders as it would between two servers. Standard library only.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import run
from twinpath import config as settings, remote

UNIX = os.name == "posix" and shutil.which("sh") and shutil.which("rsync")
FAKE_SSH = """import subprocess, sys
args = sys.argv[1:]
while args and args[0].startswith("-"):
    args = args[2:] if args[0] in ("-o", "-p", "-i", "-l") else args[1:]
raise SystemExit(subprocess.call(["sh", "-c", " ".join(args[1:])]))
"""


class HelperTest(unittest.TestCase):
    def test_worker_names_and_gpus(self):
        self.assertEqual(run.worker_spec("gpu-b"), ("gpu-b", None))
        self.assertEqual(run.worker_spec("me@gpu-b:0"), ("me@gpu-b", ["0"]))
        self.assertEqual(run.worker_spec("10.0.0.2:0,1"), ("10.0.0.2", ["0", "1"]))

    def test_manifest_lists_only_new_and_changed_outputs(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            for name in ("data/train.jsonl", "models/a/w.bin", "done/x.json"):
                (folder/name).parent.mkdir(parents=True, exist_ok=True)
                (folder/name).write_text("old")
            before = remote.snapshot(folder)
            (folder/"models/a/w.bin").write_text("changed and longer")
            for name in ("scores/s.npz", "models/b.tmp/w.bin", "x.json.tmp", ".cluster/b.files", "done/y.json"):
                (folder/name).parent.mkdir(parents=True, exist_ok=True)
                (folder/name).write_text("new")
            self.assertEqual(remote.changes(before, remote.snapshot(folder)), ["models/a/w.bin", "scores/s.npz"])

    def test_code_fingerprint_ignores_line_endings_only(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root/"configs").mkdir()
            (root/"run.py").write_bytes(b"a = 1\nb = 2\n")
            (root/"configs/x.json").write_bytes(b"{}\n")
            first = remote.fingerprint(root)
            (root/"run.py").write_bytes(b"a = 1\r\nb = 2\r\n")
            self.assertEqual(remote.fingerprint(root), first)
            (root/"configs/x.json").write_bytes(b'{"a": 1}\n')
            self.assertNotEqual(remote.fingerprint(root), first)

    def test_pinned_packages_and_code_must_match(self):
        own = {"code": "x", "python": "3.12.4", "packages": {"torch": "2.10.0", "numpy": "2.1.0", "lm-eval": "0.4.13"}}
        other = {"code": "x", "python": "3.12.7", "packages": {"torch": "2.9.0", "numpy": "2.1.1", "lm-eval": "0.4.13"}}
        fatal, minor = remote.differences(own, other, remote.pinned(settings.ROOT))
        self.assertEqual(len(fatal), 1)
        self.assertIn("torch", fatal[0])
        self.assertIn("numpy", minor[0])
        self.assertIn("lm-eval", remote.pinned(settings.ROOT))
        fatal, _ = remote.differences(own, other | {"code": "y", "python": "3.11.9"}, set())
        self.assertEqual(len(fatal), 2)

    def test_claim_binds_a_worker_folder_to_one_run(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)/"7b1b"
            remote.claim(folder, "a")
            remote.claim(folder, "a")
            with self.assertRaises(SystemExit):
                remote.claim(folder, "b")
            (Path(root)/"14b8b/models").mkdir(parents=True)
            with self.assertRaises(SystemExit):
                remote.claim(Path(root)/"14b8b", "a")

    def test_remove_stays_inside_the_run_folder(self):
        with tempfile.TemporaryDirectory() as root:
            folder, outside = Path(root)/"run", Path(root)/"keep.txt"
            (folder/"eval/m").mkdir(parents=True)
            (folder/"eval/m/x.json").write_text("{}")
            outside.write_text("keep")
            remote.remove(folder, ["eval/m", "done/missing.json"])
            self.assertFalse((folder/"eval/m").exists())
            with self.assertRaises(SystemExit):
                remote.remove(folder, ["../keep.txt"])
            self.assertTrue(outside.exists())


class PlacementTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.cfg = settings.namespace({"pair": "tiny", "run_name": "tiny"})
        self.cfg.out = Path(self.temp.name)/"tiny"
        worker = run.Worker("w", ["0"], "/repo", "/runs", "/repo/.venv/bin/python", shared=True)
        self.cluster = run.Cluster([worker], settle=60)
        jobs = [run.Job("a", []), run.Job("b", [], ["a"])]
        self.scheduler = run.Scheduler(self.cfg, jobs, [run.Slot("0"), run.Slot("0", "w")], cluster=self.cluster)
        self.b = self.scheduler.jobs["b"]

    def tearDown(self):
        self.temp.cleanup()

    def test_shared_storage_gives_files_time_to_show_on_the_other_server(self):
        self.scheduler.ended["a"] = (None, time.time())
        self.assertTrue(self.scheduler.ready_on(self.b, None))
        self.assertFalse(self.scheduler.ready_on(self.b, "w"))
        self.assertEqual(self.scheduler.choose(self.b, self.scheduler.gpus), run.Slot("0"))
        self.assertIsNone(self.scheduler.choose(self.b, [run.Slot("0", "w")]))
        self.scheduler.ended["a"] = (None, time.time()-61)
        self.assertTrue(self.scheduler.ready_on(self.b, "w"))

    def test_a_job_goes_where_its_inputs_were_made_then_here(self):
        self.scheduler.hosts["a"] = "w"
        self.assertEqual(self.scheduler.choose(self.b, self.scheduler.gpus), run.Slot("0", "w"))
        self.assertEqual(self.scheduler.choose(self.b, [run.Slot("0")]), run.Slot("0"))   # never waits for a GPU
        self.scheduler.hosts["a"] = None
        self.assertEqual(self.scheduler.choose(self.b, list(reversed(self.scheduler.gpus))), run.Slot("0"))

    def test_without_shared_storage_nothing_waits(self):
        self.cluster.workers["w"].shared = False
        scheduler = run.Scheduler(self.cfg, list(self.scheduler.jobs.values()), self.scheduler.gpus, cluster=self.cluster)
        scheduler.ended["a"] = (None, time.time())
        self.assertTrue(scheduler.ready_on(self.b, "w"))


@unittest.skipUnless(UNIX, "needs sh and rsync")
class RemoteTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        (base/"ssh.py").write_text(FAKE_SSH)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("TWINPATH_RUNS", None)   # jobs here use the folder of this test
        self.here = base/"here"/"tiny"
        self.cfg = settings.namespace({"pair": "tiny", "run_name": "tiny"})
        self.cfg.out = self.here
        worker = run.Worker("w", ["0"], settings.ROOT.as_posix(), (base/"there").as_posix(), sys.executable)
        self.cluster = run.Cluster([worker], ssh=[sys.executable, str(base/"ssh.py")], settle=0, sync_code=False)
        self.worker, self.there = worker, base/"there"/"tiny"

    def tearDown(self):
        self.temp.cleanup()

    def job(self, name, code, needs=(), gpu=True):
        """A job that writes into the run folder of the server it runs on."""
        script = (f"import os, pathlib; out = pathlib.Path(os.environ.get('TWINPATH_RUNS', {str(self.here.parent)!r}))"
                  f"/'tiny'; {code}")
        return run.Job(name, [sys.executable, "-c", script], list(needs), gpu)

    def scheduler(self, jobs):
        return run.Scheduler(self.cfg, jobs, [run.Slot("0", "w")], cluster=self.cluster)

    def test_a_copy_gets_the_inputs_and_returns_the_results(self):
        self.cluster.prepare_run(self.cfg)
        self.assertFalse(self.worker.shared)
        jobs = [self.job("a", "(out/'a.txt').write_text('made here')", gpu=False),
                self.job("b", "(out/'sub').mkdir(); (out/'sub/b.txt').write_text((out/'a.txt').read_text()+', used there')",
                         ["a"]),
                self.job("c", "(out/'c.txt').write_text((out/'sub/b.txt').read_text()+', back here')", ["b"], gpu=False)]
        self.assertTrue(self.scheduler(jobs).run())
        self.assertEqual((self.here/"c.txt").read_text(), "made here, used there, back here")
        self.assertTrue((self.there/"a.txt").exists())
        self.assertFalse((self.there/"c.txt").exists() or (self.there/"done").exists())
        self.assertEqual((self.there/".cluster/b.files").read_text(), "sub/b.txt\n")
        self.assertEqual(settings.read_json(self.here/"done/b.json")["host"], "w")
        self.assertIn("1 new or changed files", (self.here/"logs/b.log").read_text())

    def test_a_failed_job_there_brings_nothing_back(self):
        self.cluster.prepare_run(self.cfg)
        jobs = [self.job("b", "(out/'b.txt').write_text('half'); raise SystemExit(3)"),
                self.job("c", "(out/'c.txt').write_text('never')", ["b"], gpu=False)]
        self.assertFalse(self.scheduler(jobs).run())
        self.assertFalse((self.here/"b.txt").exists() or (self.here/"c.txt").exists())
        self.assertEqual(set(settings.read_json(self.here/"status.json")["failed"]), {"b"})

    def test_a_worker_that_sees_the_run_folder_writes_into_it(self):
        self.worker.runs = self.here.parent.as_posix()
        self.cluster.prepare_run(self.cfg)
        self.assertTrue(self.worker.shared)
        self.assertTrue(self.scheduler([self.job("b", "(out/'b.txt').write_text('there')")]).run())
        self.assertEqual((self.here/"b.txt").read_text(), "there")
        self.assertFalse((self.here/".cluster/b.files").exists())

    def test_redo_and_cleanup_reach_the_copy(self):
        self.cluster.prepare_run(self.cfg)
        (self.there/"eval/m").mkdir(parents=True)
        (self.there/"eval/m/x.json").write_text("{}")
        self.cluster.remove(self.cfg, ["eval/m"])
        self.assertFalse((self.there/"eval/m").exists())
        tidy = self.job("tidy", "(out/'old.txt').unlink(missing_ok=True)", gpu=False)
        tidy.everywhere = True
        (self.there/"old.txt").write_text("old")
        self.assertTrue(self.scheduler([tidy]).run())
        self.assertFalse((self.there/"old.txt").exists())

    def test_a_copy_of_another_run_is_refused(self):
        self.cluster.prepare_run(self.cfg)
        (self.here/"run.json").write_text(json.dumps({"id": "another"}))
        with self.assertRaises(SystemExit):
            self.cluster.prepare_run(self.cfg)

    def test_a_finished_job_ends_cleanly_while_the_coordinator_still_listens(self):
        self.there.mkdir(parents=True)
        wrapper = subprocess.Popen([sys.executable, "-m", "twinpath.remote", "run", "--run-dir", str(self.there), "--",
                                    "-c", "print('done')"], cwd=settings.ROOT, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:   # the input stays open, as over ssh, until the wrapper has ended
            self.assertEqual(wrapper.wait(timeout=60), 0, wrapper.stderr.read().decode(errors="replace"))
            self.assertEqual(wrapper.stdout.read().strip(), b"done")
        finally:
            for pipe in (wrapper.stdin, wrapper.stdout, wrapper.stderr):
                pipe.close()

    def test_the_job_stops_when_the_coordinator_goes(self):
        folder = self.there
        folder.mkdir(parents=True)
        pid = folder/"pid"
        script = f"import os, pathlib, time; pathlib.Path({str(pid)!r}).write_text(str(os.getpid())); time.sleep(300)"
        wrapper = subprocess.Popen([sys.executable, "-m", "twinpath.remote", "run", "--run-dir", str(folder), "--", "-c",
                                    script], cwd=settings.ROOT, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        for _ in range(300):
            if pid.exists() and pid.read_text():
                break
            time.sleep(.1)
        wrapper.stdin.close()   # what a broken connection looks like on the worker
        self.assertNotEqual(wrapper.wait(timeout=30), 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)


if __name__ == "__main__":
    unittest.main()

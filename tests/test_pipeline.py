"""The job graph, the scheduler, the selection rule and the report, without any model."""
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run
from twinpath import analysis, check, config as settings, evaluate
from twinpath.judge import compare
from twinpath.paper import TABLE2, TASKS, row
from twinpath.choose import choose, choose_final


class GraphTest(unittest.TestCase):
    def test_repeats_get_separate_output_folders_and_fixed_evaluation(self):
        with patch.dict(os.environ, TWINPATH_TRAIN_SEED="0"):
            first = settings.load("7b1b")
        with patch.dict(os.environ, TWINPATH_TRAIN_SEED="1"):
            second = settings.load("7b1b")
        self.assertEqual((first.seed, second.seed), (0, 0))
        self.assertEqual((first.train_seed, second.train_seed), (0, 1))
        self.assertEqual((first.out.name, second.out.name), ("7b1b", "7b1b-seed1"))
        self.assertEqual(second.run_name, second.out.name)

    def test_bounded_candidate_uses_the_pair_learning_rate(self):
        for pair, lr in (("14b8b", 1e-6), ("7b1b", 3e-6)):
            cfg = settings.load(pair)
            candidate = cfg.twinpath.grid.tp_bounded
            self.assertEqual((candidate.lr, candidate.max_shift, candidate.alpha), (lr, 1.5, 1.))
            self.assertIn("tp_bounded", next(j for j in run.graph(cfg) if j.name == "eval_tp_bounded").needs)

    def test_data_marker_needs_all_split_files(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = settings.load("smoke")
            cfg.out = Path(root)
            scheduler = run.Scheduler(cfg, run.graph(cfg), [])
            settings.write_json(scheduler.marker("data"), {})
            self.assertFalse(scheduler.is_done("data"))
            for split in ("train", "dev", "test", "cal"):
                settings.write_jsonl(cfg.out/"data"/f"{split}.jsonl", [{"id": split}])
            self.assertTrue(scheduler.is_done("data"))

    def test_models_of_both_pairs_are_pinned_to_the_measured_revisions(self):
        for pair in ("7b1b", "14b8b", "light"):
            cfg = settings.load(pair)
            for name in (cfg.teacher, cfg.student_base, cfg.student_sft):
                self.assertRegex(settings.REVISIONS[name], r"^[0-9a-f]{40}$")
        self.assertEqual(settings.local("runs/7b1b/models/tp_main"), "runs/7b1b/models/tp_main")

    def test_every_pair_has_a_complete_graph(self):
        for pair in ("smoke", *settings.pairs()):
            cfg = settings.load(pair)
            names = [j.name for j in run.graph(cfg)]
            self.assertEqual(len(names), len(set(names)))
            if pair == "smoke":
                self.assertEqual({n for n in names if n.startswith("eval_")}, {"eval_teacher", "eval_base", "eval_sft",
                                 "eval_teacher_dpo", "eval_dpo", "eval_ctpd_origin", "eval_ctpd_nll",
                                 "eval_tp_main", "eval_tp_span", "eval_tp_full", "eval_tp_kd"})
                continue
            for model in ("ctpd_origin", "ctpd_random", "ctpd_average", "ctpd_student_est", "ctpd_teacher_student",
                          "ctpd_student_ref", "tisdpo", "dpo", "dpo_nll", "tp_main", "tp_joint"):
                self.assertIn(f"eval_{model}", names)
            self.assertIn("tp_main_r1" if cfg.twinpath.rounds > 1 else "tp_main", names)
            self.assertNotIn("check", [j.name for j in run.graph(cfg, skip_check=True)])

    def test_span_candidate_reuses_three_scores_and_final_choice_precedes_test(self):
        for pair in ("smoke", *settings.pairs()):
            jobs = {j.name: j for j in run.graph(settings.load(pair))}
            self.assertEqual({x.split(".")[0] for x in jobs["tp_span"].needs},
                             {"score_student_sft", "score_teacher_sft", "score_teacher_pos"})
            self.assertIn("select_final", jobs["judge_test"].needs)
            self.assertEqual({x.split(".")[0] for x in jobs["tp_full"].needs},
                             {"score_student_main", "score_teacher_sft", "score_teacher_pos"})
            self.assertEqual(jobs["score_student_main.0"].needs, ["tp_main"])
            for name in ("ctpd_origin", "ctpd_nll", "tp_span", "tp_main", "tp_full"):
                self.assertIn(name, jobs["judge_finalists"].needs)
                self.assertIn("select_final", jobs[f"eval_{name}"].needs)

    def test_control_has_its_own_rollouts_and_all_rounds(self):
        for pair in ("light", "smoke", *settings.pairs()):
            cfg = settings.load(pair)
            jobs = {j.name: j for j in run.graph(cfg, dev_only=True)}
            self.assertEqual(set(jobs["judge_dev"].needs), {"tp_twin", "tp_twin_stop"})
            self.assertEqual(jobs["read_k1.0"].needs, ["sample_r1"])
            self.assertEqual(jobs["sample_k2"].needs, ["tp_kd_r1"])
            self.assertIn("tp_kd", jobs["judge_finalists"].needs)
            self.assertIn("tp_kd", jobs["cleanup"].needs)
            for name in settings.CONTROLS:
                self.assertTrue({name, name+"_lr2"} <= set(jobs["judge_finalists"].needs))
            for k in range(1, cfg.twinpath.rounds+1):
                name = "tp_kd" if k == cfg.twinpath.rounds else f"tp_kd_r{k}"
                self.assertTrue({f"read_k{k}.0", f"read_b{k}.0"} <= set(jobs[name].needs))
                self.assertNotIn("teacher_pos", jobs[f"read_b{k}.0"].needs)
            full = {j.name: j for j in run.graph(cfg)}
            if pair == "light":
                self.assertFalse({"dpo_neg", "score_student_pos.0", "score_student_neg.0"} & full.keys())
                self.assertIn("--origin-only", full["weights"].command)
            self.assertIn("tp_kd", full["judge_test"].command[-1].split(","))
            self.assertIn("select_final", full["eval_tp_kd"].needs)

    def test_light_check_requires_only_the_configured_tasks(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = settings.load("light")
            cfg.out = Path(root)
            for name in check.ROLES:
                for task in cfg.eval.tasks:
                    settings.write_json(cfg.out/f"eval/{name}/{task}.json", {"value": .1, "stderr": .01})
            with patch.object(check, "load", return_value=cfg):
                check.main(["--pair", "light"])
            self.assertNotIn("average", evaluate.summary(cfg, "teacher"))
            self.assertFalse(settings.read_json(cfg.out/"results/model_check.json")["gating"])

    def test_extra_tasks_never_enter_paper_comparison(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = settings.load("smoke")
            cfg.out = Path(root)
            for name in check.ROLES:
                for task in [*cfg.eval.tasks, *cfg.eval.extra]:
                    settings.write_json(cfg.out/f"eval/{name}/{task}.json", {"value": .9, "stderr": .01})
            with patch.object(check, "load", return_value=cfg):
                check.main(["--pair", "smoke"])
            result = settings.read_json(cfg.out/"results/model_check.json")
            self.assertNotIn("ifeval", result["teacher"]["paper"])
            self.assertEqual(result["teacher"]["ours"]["average"], 90.)

    def test_the_check_gates_all_training(self):
        jobs = {j.name: j for j in run.graph(settings.load("14b8b"))}

        def needs(name, seen):
            for n in jobs[name].needs:
                if n not in seen:
                    seen.add(n)
                    needs(n, seen)
            return seen
        for name, job in jobs.items():
            if name not in ("data", "eval_teacher", "eval_base", "eval_sft", "check"):
                self.assertIn("check", needs(name, set()), name)

    def test_development_run_excludes_test_evaluation_and_keeps_all_dependencies(self):
        for pair in ("smoke", *settings.pairs()):
            jobs = {j.name: j for j in run.graph(settings.load(pair), dev_only=True)}
            self.assertTrue({"select_final", "cleanup", "tp_main", "tp_span", "tp_full", "ctpd_nll"} <= jobs.keys())
            self.assertFalse({"check", "judge_test", "analysis", "tp_joint", "ctpd_random"} & jobs.keys())
            self.assertFalse(any(n.startswith("eval_") for n in jobs))
            self.assertTrue(all(set(j.needs) <= jobs.keys() for j in jobs.values()))


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name)/"tiny"
        self.record = Path(self.temp.name)/"order"
        self.cfg = settings.namespace({"pair": "tiny"})
        self.cfg.out = self.out

    def tearDown(self):
        self.temp.cleanup()

    def job(self, name, needs=(), gpu=True, code=0, seconds=0.2):
        # Concurrent appends from different processes can overwrite a line on Windows.
        script = (f"import os, time, pathlib; time.sleep({seconds}); "
                  f"folder = pathlib.Path({str(self.record)!r}); folder.mkdir(exist_ok=True); "
                  f"(folder / (str(time.monotonic_ns())+'-'+str(os.getpid()))).write_text("
                  f"{name!r}+' '+os.environ['CUDA_VISIBLE_DEVICES']); "
                  f"raise SystemExit({code})")
        return run.Job(name, [sys.executable, "-c", script], list(needs), gpu)

    def lines(self):
        files = sorted(self.record.iterdir(), key=lambda p: int(p.name.split("-")[0]))
        return [p.read_text().split() for p in files]

    def test_order_gpus_failures_and_resume(self):
        jobs = [self.job("a"), self.job("b", ["a"]), self.job("c", ["a"]), self.job("cpu", gpu=False),
                self.job("broken", ["b"], code=1), self.job("after", ["broken"]), self.job("d", ["b", "c"])]
        ok = run.Scheduler(self.cfg, jobs, ["0", "1"]).run()
        self.assertFalse(ok)
        order = [line[0] for line in self.lines()]
        self.assertLess(order.index("a"), min(order.index("b"), order.index("c")))
        self.assertLess(max(order.index("b"), order.index("c")), order.index("d"))
        self.assertNotIn("after", order)
        self.assertEqual({line[1] for line in self.lines() if len(line) > 1} - {"0", "1"}, set())
        self.assertEqual([line for line in self.lines() if line[0] == "cpu"], [["cpu"]])   # no GPU
        self.assertTrue((self.out/"done/d.json").exists() and not (self.out/"done/broken.json").exists())
        self.assertEqual(settings.read_json(self.out/"status.json")["failed"].keys(), {"broken"})
        timing = settings.read_json(self.out/"timing.json")
        self.assertEqual(set(timing["completed GPU job seconds"]), {"a", "b", "c", "d"})
        self.assertGreater(timing["last invocation wall seconds"], 0)
        jobs[4] = self.job("broken", ["b"])   # fixed, and everything finished before stays finished
        for p in self.record.iterdir():
            p.unlink()
        self.assertTrue(run.Scheduler(self.cfg, jobs, ["0"]).run())
        self.assertEqual([line[0] for line in self.lines()], ["broken", "after"])
        timing = settings.read_json(self.out/"timing.json")
        self.assertEqual(len(timing["completed GPU job seconds"]), 6)
        self.assertAlmostEqual(timing["completed GPU job hours including resumed jobs"],
                               sum(timing["completed GPU job seconds"].values())/3600)

    def test_gpu_jobs_wait_for_a_free_gpu(self):
        jobs = [self.job(f"g{k}", seconds=.6) for k in range(4)]
        begin = time.time()
        self.assertTrue(run.Scheduler(self.cfg, jobs, ["0", "1"]).run())
        self.assertGreater(time.time()-begin, 1.1)   # four jobs of 0.6 s on two GPUs

    def test_only_refuses_unfinished_needs(self):
        jobs = [self.job("a"), self.job("b", ["a"])]
        self.assertFalse(run.Scheduler(self.cfg, jobs, ["0"], {"b"}).run())
        self.assertFalse(self.record.exists())


@unittest.skipUnless(os.name == "posix", "needs POSIX signals and process groups")
class StopTest(unittest.TestCase):
    """Jobs run in sessions of their own, so nothing but the coordinator can take them along when it ends."""

    def started(self, **options):
        """A coordinator with one sleeping job. Returns the coordinator and the process ID of the job."""
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        pid = Path(root)/"pid"
        job = f"import os, pathlib, time; pathlib.Path({str(pid)!r}).write_text(str(os.getpid())); time.sleep(300)"
        script = ("import pathlib, sys; import run; from twinpath import config as settings; "
                  "cfg = settings.namespace({'pair': 'tiny'}); "
                  f"cfg.out = pathlib.Path({root!r})/'tiny'; "
                  f"jobs = [run.Job('sleep', [sys.executable, '-c', {job!r}], [], False)]; "
                  "run.attended(run.Scheduler(cfg, jobs, []))")
        coordinator = subprocess.Popen([sys.executable, "-c", script], cwd=settings.ROOT,
                                       **({"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL} | options))
        self.addCleanup(coordinator.kill)
        for _ in range(300):
            if pid.exists() and pid.read_text():
                break
            time.sleep(.1)
        job_pid = int(pid.read_text())
        self.addCleanup(lambda: os.kill(job_pid, signal.SIGKILL) if alive(job_pid) else None)
        return coordinator, job_pid

    def stopped_by(self, *numbers, **options):
        coordinator, job_pid = self.started(**options)
        for number in numbers:
            coordinator.send_signal(number)
        return coordinator.wait(timeout=90), alive(job_pid)

    def test_ctrl_c_stops_the_running_jobs(self):
        self.assertEqual(self.stopped_by(signal.SIGINT), (130, False))

    def test_kill_stops_the_running_jobs(self):
        self.assertEqual(self.stopped_by(signal.SIGTERM), (130, False))

    def test_a_closed_terminal_stops_the_running_jobs(self):
        self.assertEqual(self.stopped_by(signal.SIGHUP), (130, False))

    def test_signals_that_arrive_together_stop_the_running_jobs(self):
        # A session that ends sends more than one.
        self.assertEqual(self.stopped_by(signal.SIGHUP, signal.SIGTERM), (130, False))
        self.assertEqual(self.stopped_by(signal.SIGINT, signal.SIGHUP), (130, False))

    def test_the_jobs_stop_when_nothing_can_be_printed_any_more(self):
        coordinator, job_pid = self.started(stdout=subprocess.PIPE)
        coordinator.stdout.close()   # as when the terminal is gone, or the tee behind a pipe
        coordinator.send_signal(signal.SIGTERM)
        self.assertEqual((coordinator.wait(timeout=90), alive(job_pid)), (130, False))

    def test_a_terminal_that_is_gone_stops_the_running_jobs(self):
        import fcntl, pty, termios
        master, slave = pty.openpty()
        coordinator, job_pid = self.started(stdin=slave, stdout=slave, start_new_session=True,
                                            preexec_fn=lambda: fcntl.ioctl(slave, termios.TIOCSCTTY, 0))
        os.close(slave)
        os.close(master)   # the kernel sends SIGHUP to the process that owns the terminal
        self.assertEqual((coordinator.wait(timeout=90), alive(job_pid)), (130, False))

    def test_nohup_keeps_the_run_when_the_terminal_closes(self):
        # nohup starts a command with SIGHUP ignored, and the command must leave it so.
        coordinator, job_pid = self.started(preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN))
        coordinator.send_signal(signal.SIGHUP)
        time.sleep(2)
        self.assertEqual((coordinator.poll(), alive(job_pid)), (None, True))
        coordinator.send_signal(signal.SIGTERM)   # kill still stops it
        self.assertEqual((coordinator.wait(timeout=90), alive(job_pid)), (130, False))


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def judged(n, reward, length, ended=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return [{"reward": float(reward+rng.normal()), "tokens": int(length*rng.uniform(.5, 1.5)), "chars": int(4*length*rng.uniform(.5, 1.5)),
             "ended": bool(rng.random() < ended)} for _ in range(n)]


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.rule = settings.namespace({"min_length_ratio": .5, "max_length_ratio": 2.0, "max_completion_drop": .05})
        self.reference = judged(400, 0.0, 100)

    def test_collapsed_and_rambling_models_are_rejected(self):
        rows_ = {"short": judged(400, 3.0, 5, seed=1), "long": judged(400, 3.0, 400, seed=2),
                 "unfinished": judged(400, 3.0, 100, .5, seed=3), "good": judged(400, .5, 90, seed=4)}
        best, passed, table = choose(list(rows_), rows_, self.reference, self.rule)
        self.assertEqual((best, passed), ("good", True))
        self.assertEqual([table[n]["passes"] for n in ("short", "long", "unfinished", "good")], [False, False, False, True])
        self.assertGreater(table["good"]["win at equal length"], .55)

    def test_without_a_passing_candidate_the_best_win_rate_is_kept_and_flagged(self):
        rows_ = {"short": judged(400, 3.0, 5, seed=1), "shorter": judged(400, 1.0, 5, seed=2)}
        best, passed, _ = choose(list(rows_), rows_, self.reference, self.rule)
        self.assertEqual((best, passed), ("short", False))

    def test_final_selection_uses_matched_controls_and_can_abstain(self):
        dev = {key: judged(400, 0., 100, seed=s) for s, key in enumerate(
            ("sft", "dpo_nll", "ctpd_origin", "ctpd_nll"))}
        dev["tp_span"] = judged(400, .5, 100, seed=9)
        dev["tp_main"] = judged(400, 2., 500, seed=10)
        result = choose_final(dev, self.rule)
        self.assertEqual(result["chosen"], "tp_span")
        self.assertIn("ctpd_nll", result["table"]["tp_span"]["vs"])
        dev["tp_span"] = judged(400, 1., 3, seed=11)
        self.assertIsNone(choose_final(dev, self.rule)["chosen"])
        with self.assertRaises(ValueError):
            compare([{"id": "a"}], [{"id": "b"}])

    def test_completion_first_and_few_token_guard(self):
        short = judged(400, 3., 100, seed=3)
        for x in short[:40]:
            x["tokens"] = 3
        rule = settings.load("light").selection
        _, ok, table = choose(["short"], {"short": short}, self.reference, rule)
        self.assertFalse(ok)
        self.assertAlmostEqual(table["short"]["short increase"], .1)
        unfinished = [r | {"reward": 10., "ended": False} for r in self.reference]
        self.assertEqual(compare(unfinished, self.reference)["win completion first"], 0.)

    def test_dev_tunes_each_control_and_test_resolves_the_winner(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = settings.load("light")
            cfg.out = Path(root)
            trials = {n: settings.control_trials(cfg, n) for n in settings.CONTROLS}
            scores = {"sft": self.reference, "tp_main": judged(400, 1., 100, seed=7)}
            for name in trials:
                scores[name] = judged(400, -.5, 100, seed=2)
                scores[name+"_lr2"] = judged(400, .6, 100, seed=3)
            result = choose_final(scores, cfg.selection, trials)
            settings.write_json(cfg.out/"select_final.json", result)
            for name in trials:
                self.assertEqual(settings.selected_model(cfg, name), name+"_lr2")
                self.assertEqual(result["controls"][name]["lr"], 5e-6)
                self.assertEqual(result["table"]["tp_main"]["vs"][name], compare(scores["tp_main"], scores[name+"_lr2"]))
            self.assertEqual(settings.selected_model(cfg, "tp_main"), "tp_main")

    def test_equal_length_win_removes_the_effect_of_length(self):
        rng = np.random.default_rng(5)
        a, b = [], []
        for _ in range(4000):
            x, y = int(rng.integers(50, 150)), int(rng.integers(50, 150))
            # Only length decides the reward, and the first model writes 20 characters more.
            a.append({"reward": x+20+5*rng.normal(), "chars": x+20, "tokens": x, "ended": True})
            b.append({"reward": y+5*rng.normal(), "chars": y, "tokens": y, "ended": True})
        result = compare(a, b)
        self.assertGreater(result["win"], .55)
        self.assertLess(abs(result["win at equal length"]-.5), .05)


class ReportTest(unittest.TestCase):
    def test_label_agreement_pairs_by_id_and_counts_ties_as_half(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = settings.load("7b1b")
            cfg.out = Path(root)
            folder = cfg.out/"judge/labels"
            settings.write_json(folder/"sft.json", {"a": 2., "b": -3.})
            settings.write_json(folder/"ctpd_origin.json", {"a": 1., "b": -2.})
            settings.write_json(folder/"tp_span.json", {"b": -3., "a": 3.})
            result = analysis.label_agreement(cfg)
            self.assertEqual(result[1][1:4], [2, "75.00", "+25.00"])
            settings.write_json(folder/"tp_span.json", {"a": 3., "c": 1.})
            with self.assertRaises(ValueError):
                analysis.label_agreement(cfg)

    def test_report_from_partial_results(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            cfg = settings.load("14b8b")
            cfg.out = root/"runs"
            original = analysis.load, analysis.ROOT
            analysis.load, analysis.ROOT = lambda pair: cfg, root
            try:
                rng = np.random.default_rng(0)
                values = {"sft": .5, "ctpd_origin": .53, "tp_main": .56, "ctpd_random": .4}
                for name, level in values.items():
                    for task in [*TASKS, "ifeval"]:
                        docs = {f"t/{i}": float(rng.random() < level) for i in range(300)}
                        (cfg.out/"eval"/name).mkdir(parents=True, exist_ok=True)
                        (cfg.out/"eval"/name/f"{task}.docs.json").write_text(json.dumps(docs))
                        value = np.mean(list(docs.values()))
                        (cfg.out/"eval"/name/f"{task}.json").write_text(json.dumps({"value": value, "stderr": .03}))
                for name in ("sft", "tp_main", "ctpd_origin"):
                    settings.write_json(cfg.out/"judge"/f"test.{name}.json", judged(50, values[name], 80, seed=len(name)))
                analysis.main(["--pair", "14b8b"])
            finally:
                analysis.load, analysis.ROOT = original
            folder = root/"results/14b8b"
            report = (folder/"report.md").read_text(encoding="utf-8")
            paper = row(TABLE2["Random"])["average"]
            self.assertIn(f"{paper:.2f}", report)
            self.assertIn("TwinPath − SFT", report)
            self.assertIn("Direct preference comparisons", report)
            self.assertTrue((folder/"head_to_head.csv").exists())
            self.assertIn("| DPO | – |", report)   # a model without results
            for name in ("table1", "table2", "table3", "twinpath", "differences", "preference"):
                self.assertTrue((folder/f"{name}.csv").exists(), name)
            for name in ("table2", "gains", "lengths"):
                self.assertTrue((folder/f"{name}.png").exists(), name)
            # The paired interval of one task equals the direct calculation.
            found = analysis.difference(cfg, "tp_main", "sft")["gsm8k"]
            a, b = (np.array(list(json.loads((cfg.out/"eval"/n/"gsm8k.docs.json").read_text()).values())) for n in ("tp_main", "sft"))
            d = 100*(a-b)
            self.assertAlmostEqual(found[0], d.mean())
            self.assertAlmostEqual(found[2]-found[1], 2*1.96*d.std(ddof=1)/math.sqrt(300))


if __name__ == "__main__":
    unittest.main()

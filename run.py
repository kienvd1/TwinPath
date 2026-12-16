"""Run the whole study of one teacher-student pair on the GPUs of this server, and of other servers if given.

  python run.py --pair 7b1b              Qwen2.5-7B  -> Llama-3.2-1B, quality profile, seed 0
  python run.py --pair 14b8b             Qwen2.5-14B -> Llama-3.1-8B
  python run.py --pair all               both, one after the other
  python run.py --pair smoke             every stage on a few rows, to check the installation
  python run.py --pair light             two rounds and two benchmarks on 8,000 raw rows
  python run.py --pair 7b1b --dry-run    print the job graph without running it
  python run.py --pair 7b1b --dev-only   train and select without running benchmarks or judging the test set
  python run.py --pair 7b1b --profile study   every table, ablation and diagnostic of the full study
  python run.py --pair 7b1b --worker gpu-b   also run jobs on the GPU of the server gpu-b, reached by ssh
  python run.py --pair 7b1b --hub NAME   also upload checkpoints and results to the Hugging Face account NAME

Every job uses one GPU, and jobs run side by side as far as their dependencies allow. A finished job leaves a
marker in runs/<pair>/done, so running the same command again continues where the last run stopped. Logs are in
runs/<pair>/logs. A failed job stops only the jobs that need it.

With --worker, this server coordinates: it holds the job graph, the logs, the markers and every result, and runs the
CPU jobs. A worker runs GPU jobs over ssh, in the same run folder on shared storage or in its own copy, which rsync
fills before each of its jobs and empties of new results after it.
"""
import argparse
import contextlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from twinpath import hub, remote
from twinpath.config import (CONTROLS, CTPD_VARIANTS, PROFILES, TWINPATH_ABLATIONS, TWINPATH_CANDIDATES,
                             control_trials, dense_candidates, focused, load, pairs, quality, read_json, reuse_pilot,
                             runs_root, write_json)

SHARDS = 2   # scoring and teacher reading split into this many jobs, independent of the number of GPUs
ROOT = Path(__file__).resolve().parent
ROUND = re.compile(r"(tp_main|tp_kd)_r\d+")   # checkpoints between rounds, removed by the cleanup job
UPLOADS = ("twinpath", "final", "all")


@dataclass
class Job:
    name: str
    command: list
    needs: list = field(default_factory=list)
    gpu: bool = True
    clears: list = field(default_factory=list)   # outputs that --redo removes
    everywhere: bool = False   # repeated on workers that keep their own copy of the run folder
    upload: bool = False   # runs on this server, one upload at a time, beside the CPU jobs


def graph(cfg, skip_check=False, dev_only=False, dense_only=False, namespace=None, upload="final", public=False):
    """All jobs of one pair in order of priority: the longest chain of dependent jobs first, evaluations last.
    With a Hugging Face namespace, upload jobs follow the checkpoints and the results."""
    jobs = study(cfg, skip_check, dev_only, dense_only)
    return jobs+uploads(cfg, jobs, namespace, upload, public) if namespace else jobs


def uploads(cfg, jobs, namespace, which="final", public=False):
    """Upload jobs for the checkpoints in the graph, each as soon as its checkpoint exists, then the results.

    twinpath  the TwinPath candidates, the matched KD control and the teacher after DPO
    final     those, and every model of the final comparison, controls at the learning rate chosen on dev
    all       every trained checkpoint, except the ones between rounds
    """
    if which not in UPLOADS:
        raise ValueError(f"Upload {which!r} is not one of {', '.join(UPLOADS)}")
    names = {j.name for j in jobs}
    base = [sys.executable, "-m", "twinpath.hub", "--pair", cfg.pair, "--namespace", namespace,
            *(["--public"] if public else [])]
    out = []

    def add(name, args, needs, checkpoints):
        for checkpoint in checkpoints:   # a name too long for the Hub fails here, before the run
            hub.repo_id(cfg, namespace, checkpoint)
        out.append(Job(f"hub_{name}", base+args, list(needs), gpu=False, upload=True))

    if which == "all":
        for j in jobs:
            if j.command[2] in ("twinpath.dense", "twinpath.prefs") and not ROUND.fullmatch(j.name):
                add(j.name, ["--model", j.name], [j.name], [j.name])
    else:
        wanted = ["teacher_pos", *TWINPATH_CANDIDATES, "tp_kd"]
        if which == "final":
            wanted += [*CONTROLS, "tisdpo"]
        for name in wanted:
            trials = list(control_trials(cfg, name)) if name in CONTROLS else [name]
            if name in CONTROLS and "select_final" in names and set(trials) <= names:
                add(name, ["--model", name, "--chosen"], ["select_final", *trials], trials)
            elif name not in CONTROLS and name in names:
                add(name, ["--model", name], [name], [name])
    # After a --dev-only run, the full run uploads the results again under another job name.
    report = next((n for n in ("analysis", "select_final") if n in names), None)
    if report:
        hub.results_id(cfg, namespace)
        out.append(Job("hub_results" if report == "analysis" else "hub_results_dev", base+["--results"], [report],
                       gpu=False, upload=True))
    return out


def study(cfg, skip_check=False, dev_only=False, dense_only=False):
    """The jobs of the study itself, for the profile in cfg."""
    pair, grid, rounds = cfg.pair, list(vars(cfg.twinpath.grid)), cfg.twinpath.rounds
    fast = focused(cfg)
    origin_only = fast or pair == "light"
    out = []

    def job(name, module, *args, needs=(), gpu=True, clears=(), everywhere=False):
        out.append(Job(name, [sys.executable, "-m", f"twinpath.{module}", "--pair", pair, *args], list(needs), gpu,
                       list(clears), everywhere))
        return name

    def sharded(name, module, *args, needs=(), clears=()):
        return [job(f"{name}.{k}", module, *args, "--shard", f"{k}/{SHARDS}", needs=needs, clears=clears)
                for k in range(SHARDS)]

    job("data", "data", gpu=False)
    start = [job(f"eval_{m}", "evaluate", "--model", m, clears=[f"eval/{m}"]) for m in ("teacher", "base", "sft")]
    gate = [] if skip_check or dev_only or dense_only else [job("check", "check", needs=start, gpu=False)]
    ready = ["data", *gate]

    def judge(name, split, models, needs, fresh):
        # Generate independent models concurrently. Keep the original model order and reward batches.
        files = [f"judge/{split}.{m}.json" for m in fresh]
        if fast:
            answer_jobs = []
            for index in range(SHARDS):
                group = fresh[index::SHARDS]
                if not group:
                    continue
                pending = needs if split == "test" else list(dict.fromkeys(
                    dep for m in group for dep in (ready if m == "sft" or m == "teacher"
                                                 else ["teacher_pos" if m == "teacher_dpo" else m])))
                stage = job(f"{name}_answers.{index}", "judge", "--split", split, "--answers-only",
                            "--models", ",".join(group), needs=list(pending),
                            clears=[f"judge/{split}.{m}.answers.json" for m in group])
                answer_jobs.append(stage)
            needs = [*needs, *answer_jobs]
        else:
            files += [f"judge/{split}.{m}.answers.json" for m in fresh]
        if split == "test" and not fast:
            files.append("judge/labels")
        flags = ["--rewards-only"] if fast and split == "test" else []
        return job(name, "judge", "--split", split, *flags, "--models", ",".join(models), needs=needs, clears=files)

    teacher_sft = sharded("score_teacher_sft", "score", "--side", "teacher", "--role", "sft", needs=ready)
    for role in ("pos", "neg"):
        job(f"teacher_{role}", "prefs", "--job", f"teacher_{role}", needs=teacher_sft)
    if quality(cfg):
        positive = sharded("score_teacher_pos", "score", "--side", "teacher", "--role", "pos", needs=["teacher_pos"])
        job("calibrate", "calibrate", needs=teacher_sft+positive, gpu=False, clears=["calibration.json"])
    read = {}

    def reading(name, needs=ready):
        """Jobs that read one set of paths, after a job that writes them."""
        if fast and name == "k1":
            return reading("r1")
        if name not in read:
            if name == "k1":
                sampled = "sample_r1"
            else:
                sampled = job(f"sample_{name}", "sample", "--set", name,
                              needs=["teacher_pos"] if name.startswith("t") else needs, gpu=name != "chosen")
            prereqs = [sampled] if name.startswith(("k", "b")) else [sampled, "teacher_pos"]
            flags = ["--also-k1"] if fast and name == "r1" else []
            read[name] = sharded(f"read_{name}", "read", "--set", name, *flags, needs=prereqs)
        return read[name]

    def paths(styles, k, needs=ready):
        """Readings of round k for runs on the student's path, the teacher's path or both."""
        return [*(reading(f"r{k}", needs) if styles != {"teacher"} else []),
                *(reading(f"t{k}") if styles != {"student"} else [])]

    style = {g: getattr(o, "paths", "student") for g, o in vars(cfg.twinpath.grid).items()}
    cal = [] if fast else reading("cal")
    candidates = dense_candidates(cfg)
    for g in (candidates if fast else grid):
        dependencies = paths({style[g]}, 1)+cal
        if g == "tp_calibrated":
            dependencies.append("calibrate")
        if reuse_pilot(cfg) and g in candidates:
            control_read = reading("b1")
            dependencies.append("sample_b1")
            if quality(cfg):
                dependencies.extend(control_read)
        job(g, "dense", "--job", g, needs=dependencies, clears=[f"models/{g}"])
    judged = ["sft", *candidates]
    judge("judge_dev", "dev", judged, candidates, judged)
    job("select", "choose", needs=["judge_dev"], gpu=False)

    previous = {}
    for k in range(1, rounds+1):
        main = paths({"twin"}, k, ready if k == 1 else [previous["tp_main"]])
        kd = reading(f"k{k}", ready if k == 1 else [previous["tp_kd"]])+reading(f"b{k}")
        # Each branch also needs the other branch's path IDs for the common prompt cohort.
        for branch, own, other in (("tp_main", main, [f"sample_b{k}", f"sample_k{k}" if k > 1 else "sample_r1"]),
                                   ("tp_kd", kd, [f"sample_t{k}", f"sample_r{k}"])):
            if k == 1 and branch == "tp_main" and reuse_pilot(cfg):
                previous[branch] = "select"
                continue
            name = branch if k == rounds else f"{branch}_r{k}"
            if quality(cfg):
                other = kd if branch == "tp_main" else main
            previous[branch] = job(name, "dense", "--job", name, needs=list(dict.fromkeys(["select", *own, *other, *cal])),
                                   clears=[f"models/{name}"])
    job("cleanup", "cleanup", needs=["tp_main", "tp_kd"], gpu=False, everywhere=True)

    both = paths(set(style.values()), 1)
    sets = {"tp_nll": reading("t1"), "tp_joint": both, "tp_pair": reading("pair"), "tp_offpolicy": reading("chosen")}
    for ablation in TWINPATH_ABLATIONS:
        job(ablation, "dense", "--job", ablation, needs=["select", *sets[ablation], *cal], clears=[f"models/{ablation}"])

    student_sft = sharded("score_student_sft", "score", "--side", "student", "--role", "sft", needs=ready)

    def preference_jobs(name, needs):
        trials = list(control_trials(cfg, name)) if name in CONTROLS else [name]
        for trial in trials:
            job(trial, "prefs", "--job", trial, needs=needs, clears=[f"models/{trial}"])

    for name in ("dpo", "dpo_neg", "dpo_nll"):
        preference_jobs(name, student_sft)
    scores = list(teacher_sft) if origin_only else teacher_sft+student_sft
    for side, role, model in (("teacher", "pos", "teacher_pos"), ("teacher", "neg", "teacher_neg"),
                              ("student", "pos", "dpo"), ("student", "neg", "dpo_neg")):
        jobs = (positive if quality(cfg) and model == "teacher_pos" else
                sharded(f"score_{side}_{role}", "score", "--side", side, "--role", role, needs=[model]))
        if not origin_only or side == "teacher":
            scores += jobs
        if model == "teacher_pos":
            job("tp_span", "prefs", "--job", "tp_span", needs=teacher_sft+student_sft+jobs,
                clears=["models/tp_span"])
            student_main = sharded("score_student_main", "score", "--side", "student", "--role", "main", needs=["tp_main"])
            job("tp_full", "prefs", "--job", "tp_full", needs=teacher_sft+student_main+jobs, clears=["models/tp_full"])
    flags = ["--origin-only"] if origin_only else []
    job("weights", "weights", *flags, needs=scores, gpu=False)
    preference = ["tisdpo", *(f"ctpd_{v}" for v in CTPD_VARIANTS), "ctpd_nll"]
    for name in preference:
        preference_jobs(name, ["weights"])

    trials = [trial for base in CONTROLS for trial in control_trials(cfg, base)]
    finalists = [*trials, *TWINPATH_CANDIDATES, "tp_kd"]
    comparisons = [*finalists, "teacher", "teacher_dpo"]
    judge("judge_finalists", "dev", ["sft", *comparisons], ["judge_dev", "teacher_pos", *finalists], comparisons)
    final_needs = ["judge_finalists"]
    if quality(cfg):
        for i in range(SHARDS):
            group = ["sft", *finalists][i::SHARDS]
            final_needs.append(job(f"dev_labels.{i}", "judge", "--split", "dev", "--labels-only",
                                   "--models", ",".join(group), needs=["data", *(m for m in group if m != "sft")],
                                   clears=[f"judge/dev_labels/{m}.json" for m in group]))
    job("select_final", "choose", "--final", needs=final_needs, gpu=False)
    models = ["dpo", "dpo_nll", *preference, *grid, *TWINPATH_ABLATIONS, *TWINPATH_CANDIDATES, "tp_kd"]
    if fast:
        models = [*CONTROLS, *TWINPATH_CANDIDATES, "tp_kd"]
    if cfg.eval.models:   # the smoke test scores only a few models
        models = [m for m in models if m in cfg.eval.models]
    # A resumed --dev-only run already has select_final. Require this invocation's gate directly.
    approved = ["select_final", *gate]
    evaluations = [job("eval_teacher_dpo", "evaluate", "--model", "teacher_dpo", needs=["teacher_pos", *approved],
                       clears=["eval/teacher_dpo"])]
    evaluations += [job(f"eval_{m}", "evaluate", "--model", m, needs=[m, *approved],
                        clears=[f"eval/{m}"]) for m in models]
    final = ["sft", *CONTROLS, *TWINPATH_CANDIDATES, "tp_kd", "teacher", "teacher_dpo"]
    if not origin_only:
        final.append("tisdpo")
    judge("judge_test", "test", final, [*approved, *(["tisdpo"] if "tisdpo" in final else [])], final)
    labels = []
    if fast:
        labels = [job("test_labels", "judge", "--split", "test", "--labels-only", "--models", ",".join(final),
                      needs=approved, clears=["judge/labels"])]
    job("analysis", "analysis", needs=[*start, *gate, *evaluations, "judge_test", *labels, "select", "weights"], gpu=False)
    names = [j.name for j in out]
    missing = {n for j in out for n in j.needs} - set(names)
    if missing or len(set(names)) != len(names):
        raise ValueError(f"Broken job graph: unknown {missing} or repeated names")
    if dense_only or dev_only or origin_only:
        # Keep the ancestors of the requested outputs, so all shorter runs can resume.
        by_name = {j.name: j for j in out}
        needed, todo = set(), ["cleanup"]
        if not dense_only:
            todo.append("select_final" if dev_only else "analysis")
        while todo:
            name = todo.pop()
            if name not in needed:
                needed.add(name)
                todo.extend(by_name[name].needs)
        out = [j for j in out if j.name in needed]
        if fast:
            # Overlap judging with the long benchmark queue on the other GPU.
            out.sort(key=lambda j: 2 if j.name == "analysis" else int(j.name.startswith("eval_") and j.name not in start))
    return out


def find_gpus(given):
    if given:
        return [] if given == "none" else given.split(",")
    try:
        listed = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True)
        found = [x.strip() for x in listed.stdout.splitlines() if x.strip()]
    except FileNotFoundError:   # a coordinator without a GPU
        found = []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return visible.split(",") if visible else found


@dataclass(frozen=True)
class Slot:
    """One GPU of this server (host None) or of a worker."""
    gpu: str
    host: str = None

    def __str__(self):
        return f"{self.host}:{self.gpu}" if self.host else self.gpu


@dataclass
class Worker:
    host: str
    gpus: list            # None: all GPUs that nvidia-smi lists there
    root: str             # this repository on the worker
    runs: str             # TWINPATH_RUNS on the worker
    python: str
    setup: str = ""       # shell commands before each command, such as activating an environment
    shared: bool = None   # whether it sees the run folders of this server, found by a probe


def worker_spec(text):
    """'gpu-b' or 'me@gpu-b:0,1' as the host and its GPUs."""
    host, _, gpus = text.rpartition(":")
    if host and re.fullmatch(r"\d+(,\d+)*", gpus):
        return host, gpus.split(",")
    return text, None


class Cluster:
    """Other servers that run GPU jobs, reached by ssh with a key and no password prompt.

    A worker either sees the run folder of this server (shared storage, such as NFS) or keeps its own copy. rsync sends
    the run folder to a copy before each job there and brings back the files that the job created or changed, so this
    server always holds every result. A copy supports one GPU per worker, which keeps that list of files exact."""
    OPTIONS = ("-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6")
    PRIVATE = ("--exclude=/done/", "--exclude=/logs/*.log", "--exclude=/status.json", "--exclude=/.cluster/",
               "--exclude=*.tmp")
    NOT_CODE = ("--exclude=/runs/", "--exclude=/results/", "--exclude=/.git/", "--exclude=/.venv/",
                "--exclude=__pycache__/", "--exclude=*.pyc", "--exclude=*.tmp")

    def __init__(self, workers, ssh=("ssh",), storage="auto", settle=90, sync_code=True):
        self.workers = {w.host: w for w in workers}
        self.ssh = [*ssh, *self.OPTIONS]
        self.storage, self.settle, self.sync_code = storage, settle, sync_code

    def slots(self):
        return [Slot(gpu, w.host) for w in self.workers.values() for gpu in w.gpus]

    @staticmethod
    def folder(worker, cfg):
        return f"{worker.runs.rstrip('/')}/{cfg.run_name}"

    @staticmethod
    def line(worker, argv, env=None):
        """A shell command that runs Python with these arguments in the repository on the worker."""
        values = {"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "TWINPATH_RUNS": worker.runs}
        for key in ("TWINPATH_TRAIN_SEED", "TWINPATH_PROFILE"):
            if key in os.environ:
                values[key] = os.environ[key]
        values |= env or {}
        run = " ".join(["exec env", *(f"{k}={shlex.quote(v)}" for k, v in values.items()),
                        *map(shlex.quote, [worker.python, *argv])])
        return " && ".join([f"cd {shlex.quote(worker.root)}", *([worker.setup] if worker.setup else []), run])

    def remote(self, worker, line):
        return [*self.ssh, worker.host, line]

    def call(self, worker, line, **options):
        """Run a shell command on the worker and wait for it."""
        return subprocess.run(self.remote(worker, line), stdin=subprocess.DEVNULL, **options)

    def rsync(self, *args):
        return ["rsync", "-a", "-e", " ".join(map(shlex.quote, self.ssh)), *args]

    def push(self, worker, cfg):
        return self.rsync(*self.PRIVATE, f"{cfg.out}/", f"{worker.host}:{self.folder(worker, cfg)}/")

    def pull(self, worker, cfg, name):
        folder = self.folder(worker, cfg)
        return self.rsync(f"--files-from=:{folder}/.cluster/{name}.files", f"{worker.host}:{folder}/", f"{cfg.out}/")

    def prepare(self):
        """Check that each worker answers, has GPUs, and runs the same code with the same packages."""
        own, strict = remote.describe(ROOT), remote.pinned(ROOT)
        for w in self.workers.values():
            if w.gpus is None:
                found = self.call(w, "nvidia-smi --query-gpu=index --format=csv,noheader", capture_output=True, text=True)
                w.gpus = [x.strip() for x in found.stdout.splitlines() if x.strip()] if found.returncode == 0 else []
                if not w.gpus:
                    raise SystemExit(f"Cannot list the GPUs of {w.host}: {found.stderr.strip() or 'none found'}")
            if self.sync_code:
                skip = list(self.NOT_CODE)
                with contextlib.suppress(ValueError):   # a run folder kept inside the repository
                    skip.append(f"--exclude=/{runs_root().absolute().relative_to(ROOT).as_posix()}/")
                if self.call(w, f"mkdir -p {shlex.quote(w.root)}").returncode or subprocess.run(
                        self.rsync(*skip, f"{ROOT}/", f"{w.host}:{w.root}/"), stdin=subprocess.DEVNULL).returncode:
                    raise SystemExit(f"Cannot copy this repository to {w.host}:{w.root}")
            answer = self.call(w, self.line(w, ["-m", "twinpath.remote", "describe"]), capture_output=True, text=True)
            found = [x for x in answer.stdout.splitlines() if x.startswith(remote.DESCRIPTION)]
            if answer.returncode or not found:
                raise SystemExit(f"Cannot run {w.python} in {w.root} on {w.host}: {answer.stderr.strip()}")
            fatal, minor = remote.differences(own, json.loads(found[-1].removeprefix(remote.DESCRIPTION)), strict)
            for text in minor:
                print(f"note: {w.host}: {text}", flush=True)
            if fatal:
                raise SystemExit(f"{w.host} differs from this server: {'; '.join(fatal)}")
            print(f"{w.host}: GPUs {','.join(w.gpus)}, same code and packages as this server", flush=True)

    def prepare_run(self, cfg):
        """Find whether each worker sees this run folder, and bind its own copy to this run when it does not."""
        cfg.out.mkdir(parents=True, exist_ok=True)
        identity = cfg.out/"run.json"
        if not identity.exists():
            write_json(identity, {"id": uuid.uuid4().hex})
        run_id = read_json(identity)["id"]
        for w in self.workers.values():
            folder = self.folder(w, cfg)
            if w.shared is None:
                w.shared = self.sees(w, cfg)
                if self.storage == "shared" and not w.shared:
                    raise SystemExit(f"{w.host} does not see {cfg.out} at {folder}. Set --worker-runs or --storage copy.")
                if self.storage == "copy" and w.shared:
                    raise SystemExit(f"{w.host} sees the run folder of this server at {folder}. Use --storage shared.")
                if not w.shared and len(w.gpus) != 1:
                    raise SystemExit(f"{w.host} keeps its own copy of the run folder, which works with one GPU. "
                                     f"Name one, such as --worker {w.host}:0, or share the run folder.")
                print(f"{w.host}: {'shares the run folder' if w.shared else 'keeps a copy of the run folder at '+folder}",
                      flush=True)
            if not w.shared:
                answer = self.call(w, self.line(w, ["-m", "twinpath.remote", "claim", "--run-dir", folder, "--id", run_id]),
                                   capture_output=True, text=True)
                if answer.returncode:
                    raise SystemExit((answer.stderr or answer.stdout).strip() or f"Cannot use {folder} on {w.host}")

    def sees(self, worker, cfg):
        """Whether a file written here shows on the worker at the same place in its run folder."""
        token = uuid.uuid4().hex
        probe = cfg.out/".cluster"/f"probe-{token}"
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text(token, encoding="utf-8")
        try:
            answer = self.call(worker, f"cat {shlex.quote(self.folder(worker, cfg))}/.cluster/probe-{token}",
                               capture_output=True, text=True)
        finally:
            probe.unlink(missing_ok=True)
        return answer.returncode == 0 and answer.stdout.strip() == token

    def remove(self, cfg, paths):
        """Remove outputs of --redo jobs from the copies of the workers too."""
        for w in self.workers.values():
            if paths and not w.shared:
                answer = self.call(w, self.line(w, ["-m", "twinpath.remote", "remove", "--run-dir", self.folder(w, cfg),
                                                    *paths]), capture_output=True, text=True)
                if answer.returncode:
                    raise SystemExit(f"Cannot remove {', '.join(paths)} on {w.host}: {answer.stderr.strip()}")

    def mirror(self, cfg, job, log):
        """Repeat a CPU job, such as removing checkpoints, on the workers with a copy. Returns where it failed."""
        failed = []
        for w in self.workers.values():
            if not w.shared:
                log.write(f"\n# {job.name} on {w.host}\n")
                log.flush()
                if self.call(w, self.line(w, job.command[1:]), stdout=log, stderr=subprocess.STDOUT).returncode:
                    failed.append(w.host)
        return failed


class RemoteRun:
    """A job on a worker that the scheduler polls like a process. It copies the run folder there unless the folder is
    shared, runs the job over ssh, and copies back the files that the job created or changed."""

    def __init__(self, cluster, worker, slot, job, cfg, log):
        self.returncode, self._process, self._stopped = None, None, False
        self._thread = threading.Thread(target=self._run, args=(cluster, worker, slot, job, cfg, log), daemon=True)
        self._thread.start()

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self._thread.join(timeout)
        return self.returncode

    def terminate(self):
        """Stop ssh. The job on the worker sees its input end and stops as well."""
        self._stopped = True
        process = self._process
        if process is not None and process.poll() is None:
            if process.stdin:
                with contextlib.suppress(OSError):
                    process.stdin.close()
            process.terminate()

    def _call(self, command, log, attempts=1, keep_open=False):
        code = -signal.SIGTERM
        for attempt in range(attempts):
            if attempt:   # rsync over a network that failed for a moment
                log.write(f"# exit code {code}, trying again in {30*attempt} s\n")
                log.flush()
                begin = time.time()
                while time.time()-begin < 30*attempt and not self._stopped:
                    time.sleep(1)
            if self._stopped:
                return -signal.SIGTERM
            log.flush()
            self._process = subprocess.Popen(command, stdin=subprocess.PIPE if keep_open else subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name == "posix")
            code = self._process.wait()
            if self._process.stdin:
                with contextlib.suppress(OSError):
                    self._process.stdin.close()
            if code == 0 or self._stopped:
                break
        return code

    def _run(self, cluster, worker, slot, job, cfg, log):
        code = 1
        try:
            if not worker.shared:
                log.write(f"# copying the run folder to {worker.host}\n")
                code = self._call(cluster.push(worker, cfg), log, attempts=3)
                if code:
                    return
            env = {"CUDA_VISIBLE_DEVICES": slot.gpu, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
            manifest = [] if worker.shared else ["--manifest", job.name]
            argv = ["-m", "twinpath.remote", "run", "--run-dir", cluster.folder(worker, cfg), *manifest, "--",
                    *job.command[1:]]
            log.write(f"# running on GPU {slot}\n")
            code = self._call(cluster.remote(worker, cluster.line(worker, argv, env)), log, keep_open=True)
            if code == 0 and not worker.shared:
                log.write(f"# copying the results back from {worker.host}\n")
                code = self._call(cluster.pull(worker, cfg, job.name), log, attempts=3)
        except Exception as error:   # reported like the crash of a local job
            log.write(f"{type(error).__name__}: {error}\n")
            code = 1
        finally:
            log.flush()
            self.returncode = code


class Scheduler:
    def __init__(self, cfg, jobs, gpus, only=None, cluster=None):
        self.cfg, self.jobs, self.only, self.cluster = cfg, {j.name: j for j in jobs}, only, cluster
        self.gpus = [g if isinstance(g, Slot) else Slot(str(g)) for g in gpus]
        shared = cluster is not None and any(w.shared for w in cluster.workers.values())
        self.settle = cluster.settle if shared else 0
        self.done_folder, self.log_folder = cfg.out/"done", cfg.out/"logs"
        self.log_folder.mkdir(parents=True, exist_ok=True)
        self.running, self.failed = {}, {}
        self.ended, self.hosts = {}, {}   # server and time of jobs finished in this run, and the server of any job

    def marker(self, name):
        return self.done_folder/f"{name}.json"

    def is_done(self, name):
        if name == "data" and not all((self.cfg.out/"data"/f"{s}.jsonl").is_file()
                                      for s in ("train", "cal", "dev", "test")):
            return False
        return self.marker(name).exists()

    def blocked(self, job):
        """Needs that failed, or that --only leaves out without being finished."""
        return [n for n in job.needs if n in self.failed or (self.only and n not in self.only and not self.is_done(n))]

    def waiting(self):
        return [j for n, j in self.jobs.items() if not self.is_done(n) and n not in self.running and n not in self.failed
                and (not self.only or n in self.only)]

    def host_of(self, name):
        """The worker that ran a finished job, or None for this server."""
        if name not in self.hosts:
            try:
                self.hosts[name] = read_json(self.marker(name)).get("host")
            except (OSError, ValueError):
                self.hosts[name] = None
        return self.hosts[name]

    def ready_on(self, job, host):
        """On shared storage, files written by one server can take a while to show on another."""
        now = time.time()
        return all(self.ended.get(n, (host, 0))[0] == host or now-self.ended[n][1] >= self.settle for n in job.needs)

    def choose(self, job, free):
        """A free GPU for the job: on the server that ran most of its inputs, then on this one."""
        votes = Counter(self.host_of(n) for n in job.needs)
        usable = [s for s in free if self.ready_on(job, s.host)]
        return max(usable, key=lambda s: (votes[s.host], s.host is None), default=None)

    def start(self, job, slot):
        log = open(self.log_folder/f"{job.name}.log", "w", encoding="utf-8")
        if slot is not None and slot.host:
            process = RemoteRun(self.cluster, self.cluster.workers[slot.host], slot, job, self.cfg, log)
        else:
            # PCI order makes CUDA number the GPUs like nvidia-smi does.
            env = os.environ | {"CUDA_VISIBLE_DEVICES": slot.gpu if slot else "", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                                "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
            process = subprocess.Popen(job.command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=os.name == "posix")
        self.running[job.name] = (process, slot, time.time(), log)
        self.say(f"start  {job.name}" + (f" on GPU {slot}" if slot else " to the Hugging Face Hub" if job.upload
                                         else " on the CPU"))

    def finish(self, name):
        process, slot, begin, log = self.running.pop(name)
        job, host = self.jobs[name], slot.host if slot else None
        if process.returncode == 0 and job.everywhere and self.cluster:
            for where in self.cluster.mirror(self.cfg, job, log):
                self.say(f"note: {name} failed on {where}, whose copy keeps those files")
        log.close()
        elapsed = time.time()-begin
        seconds = round(elapsed)
        if process.returncode == 0:
            self.ended[name], self.hosts[name] = (host, time.time()), host
            write_json(self.marker(name), {"seconds": round(elapsed, 3), "gpu": slot.gpu if slot else None, "host": host,
                                           "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
            self.say(f"done   {name} after {seconds//60} min {seconds%60} s")
        else:
            self.failed[name] = f"exit code {process.returncode}, see {self.log_folder/name}.log"
            self.say(f"FAILED {name} after {seconds//60} min: {self.failed[name]}")

    def say(self, text):
        print(f"[{time.strftime('%H:%M:%S')}] {self.cfg.pair} {text}", flush=True)
        write_json(self.cfg.out/"status.json", {"running": {n: {"gpu": str(s) if s else None,
                                                                 "minutes": round((time.time()-b)/60)}
                                                             for n, (_, s, b, _) in self.running.items()},
                                                "done": sorted(p.stem for p in self.done_folder.glob("*.json")),
                                                "failed": self.failed})

    def stop(self):
        for process, *_ in self.running.values():
            if isinstance(process, RemoteRun) or os.name != "posix":
                process.terminate()
            else:
                os.killpg(process.pid, signal.SIGTERM)
        for process, _, _, log in self.running.values():
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=60)
            log.close()

    def run(self):
        self.done_folder.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        free, cpus = list(self.gpus), 2   # at most two CPU jobs at once
        self.say(f"{len(self.jobs)} jobs, {sum(self.is_done(n) for n in self.jobs)} already done, "
                 f"GPUs {', '.join(map(str, self.gpus))}")
        while True:
            settling = False   # a job waits for files from another server to show
            for job in self.waiting():
                if not all(self.is_done(n) for n in job.needs):
                    continue
                if job.gpu:
                    slot = self.choose(job, free)
                    if slot is not None:
                        free.remove(slot)
                        self.start(job, slot)
                    elif free:
                        settling = True
                elif job.upload:   # one upload at a time, so it never holds back the CPU jobs of the study
                    if any(self.jobs[n].upload for n in self.running):
                        continue
                    if self.ready_on(job, None):
                        self.start(job, None)
                    else:
                        settling = True
                elif sum(s is None and not self.jobs[n].upload for n, (_, s, _, _) in self.running.items()) < cpus:
                    if self.ready_on(job, None):
                        self.start(job, None)
                    else:
                        settling = True
            if not self.running and not settling:
                break
            time.sleep(2 if self.cluster else .5)
            for name in [n for n, (p, *_) in self.running.items() if p.poll() is not None]:
                slot = self.running[name][1]
                self.finish(name)
                if slot is not None:
                    free.append(slot)
        left = [j.name for j in self.waiting()]
        for name in left:
            self.say(f"skipped {name}: needs {', '.join(self.blocked(self.jobs[name])) or 'jobs that did not run'}")
        self.say(f"finished: {sum(self.is_done(n) for n in self.jobs)}/{len(self.jobs)} jobs done, "
                 f"{len(self.failed)} failed, {len(left)} skipped")
        durations = {}
        for name in self.jobs:
            if self.is_done(name):
                marker = read_json(self.marker(name))
                if marker.get("gpu") is not None:
                    durations[name] = marker["seconds"]
        write_json(self.cfg.out/"timing.json", {
            "profile": getattr(self.cfg, "profile", "study"),
            "last invocation wall seconds": round(time.monotonic()-started, 3),
            "completed GPU job hours including resumed jobs": sum(durations.values())/3600,
            "completed GPU job seconds": dict(sorted(durations.items(), key=lambda x: -x[1])),
        })
        return not self.failed and not left


def attended(scheduler):
    """Run the jobs, and stop the running ones before this process ends early.

    The jobs are in sessions of their own. Without the handlers below, kill and a closed terminal would end this
    process alone, and its jobs would keep their GPUs while the next run starts the same jobs again.
    """
    stopping = []

    def interrupt(*_):
        # Once: a session that ends sends more than one signal, and the second must not interrupt the stop.
        if not stopping:
            stopping.append(True)
            raise KeyboardInterrupt

    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        # nohup starts a command with SIGHUP ignored, so that it outlives its terminal. Leave that as it is.
        if number is not None and signal.getsignal(number) is not signal.SIG_IGN:
            signal.signal(number, interrupt)
    try:
        return scheduler.run()
    except KeyboardInterrupt:
        stopping.append(True)
        scheduler.stop()
        try:
            print("stopping the running jobs", flush=True)
        except OSError:
            # The terminal is gone. What is left to print goes nowhere, so that the exit code stays 130.
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        raise SystemExit(130)


def workers_from(args):
    """The --worker servers, with the same repository, run folder and Python paths unless given."""
    root = args.worker_dir or ROOT.as_posix()
    runs = args.worker_runs or (runs_root().absolute().as_posix() if os.environ.get("TWINPATH_RUNS")
                                else f"{root.rstrip('/')}/runs")
    python = args.worker_python
    if not python:
        here = Path(sys.executable)
        try:   # such as <repository>/.venv/bin/python
            python = f"{root.rstrip('/')}/{here.relative_to(ROOT).as_posix()}"
        except ValueError:
            python = here.as_posix()
    for option, value in (("--worker-dir", root), ("--worker-runs", runs), ("--worker-python", python)):
        if not PurePosixPath(value).is_absolute() or re.search(r"\s", value):
            raise SystemExit(f"{option} must be an absolute path without spaces, not {value!r}")
    workers = [Worker(*worker_spec(spec), root, runs, python, args.worker_setup) for spec in args.worker]
    if len({w.host for w in workers}) != len(workers):
        raise SystemExit("Name each worker once")
    return workers


def download(names, dev_only, cluster):
    """Fill the Hugging Face cache of this server and of each worker, all at the same time."""
    argv = ["-m", "twinpath.download", "--pairs", ",".join(names), *(["--dev-only"] if dev_only else [])]
    started = [("this server", subprocess.Popen([sys.executable, *argv], cwd=ROOT))]
    for w in cluster.workers.values() if cluster else []:
        started.append((w.host, subprocess.Popen(cluster.remote(w, cluster.line(w, argv)), stdin=subprocess.DEVNULL)))
    failed = [where for where, process in started if process.wait()]
    if failed:
        raise SystemExit(f"Downloading failed on {', '.join(failed)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pair", required=True, help="7b1b, 14b8b, light, smoke, or all")
    parser.add_argument("--profile", choices=PROFILES, default=os.environ.get("TWINPATH_PROFILE", "quality"),
                        help="quality (default) keeps the main comparison and adds teacher calibration, fixed-stop "
                             "pilots and development preference checks; balanced adds equal-answer weighting to fast; "
                             "fast keeps the main comparison only; study runs every table, ablation and diagnostic")
    parser.add_argument("--gpus", help="comma-separated GPU indices of this server, by default all, or none")
    parser.add_argument("--train-seed", type=int, help="change training randomness while keeping evaluation fixed")
    parser.add_argument("--only", help="comma-separated job names; their needs must already be done")
    parser.add_argument("--redo", help="comma-separated job names to run again, with their old outputs removed")
    parser.add_argument("--skip-check", action="store_true", help="do not compare the chosen models with the paper first")
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--dev-only", action="store_true",
                      help="stop at development selection and skip all benchmarks, the paper check and test judgments")
    stop.add_argument("--dense-only", action="store_true",
                      help="stop after dense TwinPath and its matched KD control, before labeled student training")
    parser.add_argument("--dry-run", action="store_true")
    other = parser.add_argument_group("other servers", "GPU jobs also run on these servers. This server keeps every "
                                                       "result and must stay on until the run ends.")
    other.add_argument("--worker", action="append", default=[], metavar="HOST[:GPUS]",
                       help="a server reached by ssh, such as gpu-b or me@10.0.0.2:0; by default with all its GPUs")
    other.add_argument("--worker-dir", metavar="PATH", help="this repository on the workers, by default the same path")
    other.add_argument("--worker-runs", metavar="PATH",
                       help="TWINPATH_RUNS on the workers, by default the same as here, or runs/ in --worker-dir")
    other.add_argument("--worker-python", metavar="PATH", help="Python on the workers, by default at the same place")
    other.add_argument("--worker-setup", default="", metavar="SHELL",
                       help="shell commands before each command on a worker, such as 'export HF_HOME=/data/hf'")
    other.add_argument("--ssh", default="ssh", help="the ssh command, such as 'ssh -p 2222 -i ~/.ssh/twinpath'")
    other.add_argument("--storage", choices=("auto", "shared", "copy"), default="auto",
                       help="whether the workers see the run folder of this server or keep a copy; auto tests it")
    other.add_argument("--settle", type=float, default=90, metavar="SECONDS",
                       help="on shared storage, how long a job waits before reading files written on another server")
    other.add_argument("--no-code-sync", action="store_true",
                       help="do not copy this repository to the workers, whose copy must then be identical")
    hf = parser.add_argument_group("Hugging Face Hub", "Uploads run on this server while the study goes on, and need "
                                                       "huggingface-cli login with a write token here only.")
    hf.add_argument("--hub", metavar="NAMESPACE", help="upload checkpoints and results to this user or organization")
    hf.add_argument("--hub-models", choices=UPLOADS, default="final",
                    help="twinpath: the TwinPath candidates, the KD control and the teacher after DPO; final (default): "
                         "also every model of the final comparison; all: every trained checkpoint")
    hf.add_argument("--hub-public", action="store_true", help="create the repositories as public, not private")
    args = parser.parse_args()
    os.environ["TWINPATH_PROFILE"] = args.profile
    if args.train_seed is not None:
        if not 0 <= args.train_seed < 2**31:
            parser.error("--train-seed must be between 0 and 2147483647")
        os.environ["TWINPATH_TRAIN_SEED"] = str(args.train_seed)
    if args.settle < 0:
        parser.error("--settle must not be negative")
    if args.hub is not None and not hub.valid(args.hub):
        parser.error(f"--hub {args.hub!r} is not a valid Hugging Face user or organization name")
    names = pairs() if args.pair == "all" else [args.pair]
    if args.hub and not args.dry_run:
        print(f"uploading to the Hugging Face Hub as {hub.check(args.hub)}, into {args.hub}", flush=True)
    cluster = None
    if args.worker and not args.dry_run:
        cluster = Cluster(workers_from(args), shlex.split(args.ssh), args.storage, args.settle, not args.no_code_sync)
        cluster.prepare()
    gpus = [] if args.dry_run else [Slot(g) for g in find_gpus(args.gpus)]+(cluster.slots() if cluster else [])
    if not gpus and not args.dry_run:
        raise SystemExit("No GPU found. Pass --gpus or --worker, or run with --dry-run to see the plan.")
    ok = True
    if not args.dry_run and not args.only:
        download(names, args.dev_only or args.dense_only, cluster)
    for pair in names:
        cfg = load(pair)
        jobs = graph(cfg, args.skip_check, args.dev_only, args.dense_only, args.hub, args.hub_models, args.hub_public)
        known = {j.name: j for j in jobs}
        if cluster:
            cluster.prepare_run(cfg)
        for name in args.redo.split(",") if args.redo and not args.dry_run else []:
            if name not in known:
                raise SystemExit(f"Unknown job {name}. --dry-run lists them.")
            for path in [cfg.out/"done"/f"{name}.json", *(cfg.out/c for c in known[name].clears)]:
                shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
            if cluster:
                cluster.remove(cfg, known[name].clears)
        if args.dry_run:
            for j in jobs:
                state = "done" if (cfg.out/"done"/f"{j.name}.json").exists() else ("GPU" if j.gpu else "CPU")
                print(f"{state:4}  {j.name:24} needs {', '.join(j.needs) or '-'}")
            print(f"{len(jobs)} jobs, {sum(j.gpu for j in jobs)} on a GPU")
            continue
        only = set(args.only.split(",")) if args.only else None
        if only and only-set(known):
            raise SystemExit(f"Unknown jobs {only-set(known)}")
        ok &= attended(Scheduler(cfg, jobs, gpus, only, cluster))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

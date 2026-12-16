"""Helpers for a run that also uses the GPUs of other servers. Standard library only.

run.py imports these functions and starts this module on a worker over ssh:

  python -m twinpath.remote describe                       code fingerprint and package versions
  python -m twinpath.remote claim --run-dir D --id ID      bind the worker's copy of a run folder to one run
  python -m twinpath.remote remove --run-dir D PATH...     delete outputs that --redo removes
  python -m twinpath.remote run --run-dir D [--manifest NAME] -- -m twinpath.<stage> ...

`run` starts the job in a process group of its own and passes its output on. The coordinator keeps the input of this
command open. When that input ends, because the coordinator stopped or the connection broke, the job is stopped too.
With --manifest, a successful job lists the files it created or changed in D in D/.cluster/NAME.files, for the
coordinator to copy back.
"""
import argparse
import contextlib
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ("run.py", "requirements.txt", "twinpath/*.py", "configs/*.json", "assets/*")
PACKAGES = ("torch", "vllm", "transformers", "peft", "bitsandbytes", "lm-eval", "datasets", "accelerate", "numpy",
            "scipy", "huggingface-hub", "tokenizers", "safetensors")
PRIVATE = (".cluster", "done")   # folders of the coordinator, never copied between servers
DESCRIPTION = "TWINPATH-DESCRIPTION "


def fingerprint(root=ROOT):
    """Hash of the code and settings. Line endings do not count."""
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted({p for pattern in CODE for p in root.glob(pattern) if p.is_file()}):
        digest.update(path.relative_to(root).as_posix().encode()+b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return digest.hexdigest()


def pinned(root=ROOT):
    """Packages with an exact version in requirements.txt."""
    path = Path(root)/"requirements.txt"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    found = (re.match(r"\s*([A-Za-z0-9_.-]+)(\[[^\]]*\])?\s*==", line) for line in lines)
    return {normal(m.group(1)) for m in found if m}


def normal(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def describe(root=ROOT):
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"code": fingerprint(root), "python": platform.python_version(), "packages": versions,
            "host": platform.node()}


def differences(own, other, strict):
    """Differences between two servers, split into those that change results and the others."""
    fatal, minor = [], []
    if own["code"] != other["code"]:
        fatal.append("the code or settings differ")
    if own["python"].split(".")[:2] != other["python"].split(".")[:2]:
        fatal.append(f"Python {own['python']} here, {other['python']} there")
    for name in sorted(set(own["packages"]) | set(other["packages"])):
        a, b = own["packages"].get(name), other["packages"].get(name)
        if a != b:
            (fatal if normal(name) in strict else minor).append(f"{name} {a or 'missing'} here, {b or 'missing'} there")
    return fatal, minor


def snapshot(folder):
    """Size and modification time of each file in a run folder, without the coordinator's own and unfinished ones."""
    folder, out = Path(folder), {}
    for top, dirs, files in os.walk(folder):
        here = Path(top)
        dirs[:] = [d for d in dirs if not d.endswith(".tmp") and not (here == folder and d in PRIVATE)]
        for name in files:
            if name.endswith(".tmp"):
                continue
            path = here/name
            try:
                info = path.stat()
            except FileNotFoundError:   # removed while listing
                continue
            out[path.relative_to(folder).as_posix()] = (info.st_size, info.st_mtime_ns)
    return out


def changes(before, after):
    return sorted(path for path, state in after.items() if before.get(path) != state)


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def claim(folder, run_id):
    """Bind a worker's run folder to one run, so that files of another run never mix in."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder/"run.json"
    if marker.exists():
        found = json.loads(marker.read_text(encoding="utf-8")).get("id")
        if found != run_id:
            raise SystemExit(f"{folder} on {platform.node()} belongs to another run. Remove it, or set --worker-runs.")
        return
    if any(folder.iterdir()):
        raise SystemExit(f"{folder} on {platform.node()} holds files of an unknown run. Remove it, or set --worker-runs.")
    write_text(marker, json.dumps({"id": run_id}))


def remove(folder, paths):
    folder = Path(folder).resolve()
    for name in paths:
        path = (folder/name).resolve()
        if folder not in path.parents:
            raise SystemExit(f"Refusing to remove {name}, which is outside {folder}")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def run(folder, manifest, command):
    """Run one job and stop it when the coordinator goes. Returns its exit code."""
    folder = Path(folder)
    target = folder/".cluster"/f"{manifest}.files" if manifest else None
    if target:
        target.unlink(missing_ok=True)
    before = snapshot(folder) if target else None
    child = subprocess.Popen([sys.executable, *command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, start_new_session=True)
    stopping = threading.Event()

    def stop(*_):
        if not stopping.is_set():
            stopping.set()
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)

    def end_of_input():
        # Read the descriptor itself. A thread that waits inside sys.stdin.buffer holds that object's lock, and
        # Python then aborts at exit ("could not acquire lock for <stdin>"), which turns a finished job into a failed one.
        with contextlib.suppress(OSError, ValueError):
            descriptor = sys.stdin.fileno()
            while os.read(descriptor, 65536):
                pass
        stop()

    for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(number, stop)
    threading.Thread(target=end_of_input, daemon=True).start()
    try:
        for line in child.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
    except OSError:   # nobody reads the output any more
        stop()
    code, deadline = None, None
    while code is None:
        try:
            code = child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if stopping.is_set():   # a job that ignores the request to stop is killed after a minute
                deadline = deadline or time.monotonic()+60
                if time.monotonic() > deadline:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):   # vLLM workers and other leftovers of the job
        os.killpg(child.pid, signal.SIGKILL)
    if stopping.is_set():
        return code or 143
    if code == 0 and target:
        changed = changes(before, snapshot(folder))
        write_text(target, "".join(f"{path}\n" for path in changed))
        size = sum((folder/path).stat().st_size for path in changed)
        print(f"{len(changed)} new or changed files, {size/1e9:.2f} GB, to copy back", flush=True)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("describe")
    one = actions.add_parser("claim")
    one.add_argument("--run-dir", required=True)
    one.add_argument("--id", required=True)
    two = actions.add_parser("remove")
    two.add_argument("--run-dir", required=True)
    two.add_argument("paths", nargs="+")
    three = actions.add_parser("run")
    three.add_argument("--run-dir", required=True)
    three.add_argument("--manifest")
    three.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.action == "describe":
        print(DESCRIPTION+json.dumps(describe() | {"pinned": sorted(pinned())}), flush=True)
    elif args.action == "claim":
        claim(args.run_dir, args.id)
    elif args.action == "remove":
        remove(args.run_dir, args.paths)
    else:
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not command:
            parser.error("run needs a command after --")
        raise SystemExit(run(args.run_dir, args.manifest, command))


if __name__ == "__main__":
    main()

"""Tests written from the incidents that shaped the tool.

Each of these failed in live use before it was fixed: the reconcile race
crashed three of eight concurrent readers, the classifier blocked a grep for
mentioning CUDA, and the cores command accepted the word banana. The suite
keeps them fixed.

No GPU is assumed: on a box without nvidia-smi the card reads as absent and
everything else stands.
"""

import datetime
import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROTAS = os.path.join(ROOT, "rotas")


def load(name, path):
    loader = importlib.machinery.SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


guard = load("rotasguard", os.path.join(ROOT, "rotas-guard"))


def run(state, *args, cwd = None):
    env = dict(os.environ, ROTAS_STATE=str(state))
    return subprocess.run([sys.executable, ROTAS, *args], env=env,
                          capture_output=True, text=True, cwd=cwd)


def seed(state, slug, claim = None, request = None, pid = 999999, start = 1):
    """A party record, optionally with a claim or a pending request.

    pid 999999 with start 1 is dead by construction; pass a live pid and its
    real start time to fake a living party.
    """
    n = datetime.datetime.now().replace(microsecond=0)
    rec = {"party": slug, "slug": slug, "pane": None, "project": "/tmp",
           "session_pid": pid, "session_start": start, "cores": "0-1",
           "gpu_capable": True, "signed_in": n.isoformat(sep=" ")}
    os.makedirs(f"{state}/parties", exist_ok=True)
    json.dump(rec, open(f"{state}/parties/{slug}.json", "w"))
    if claim:
        os.makedirs(f"{state}/gpu", exist_ok=True)
        json.dump({**rec, **claim}, open(f"{state}/gpu/{slug}.json", "w"))
    if request:
        os.makedirs(f"{state}/requests", exist_ok=True)
        json.dump({**rec, **request}, open(f"{state}/requests/{slug}.json", "w"))
    return rec


def live_identity():
    """This test process's own session anchor, alive by construction."""
    rotas = load("rotaslib", ROTAS)
    pid, start, _, _ = rotas.session_of(os.getpid())
    return pid, start


def stamp(minutes_from_now):
    n = datetime.datetime.now().replace(microsecond=0)
    return (n + datetime.timedelta(minutes=minutes_from_now)).isoformat(sep=" ")


# ---------------------------------------------------------------- CLASSIFY --
TABLE = [
    # talking about the card is not touching it
    ("grep -rn 'torch.cuda' src/", False),
    ("git commit -m 'fix the CUDA_VISIBLE_DEVICES path'", False),
    ("rg XLA_PYTHON_CLIENT_MEM_FRACTION .", False),
    ("echo 'remember to run pytest later'", False),
    ("sed -i 's/pytest/nox/' README.md", False),
    ("cat notes.md | grep pytest", False),
    # explicit opt-outs mean what they say
    ("JAX_PLATFORMS=cpu pytest -q tests/", False),
    ("CUDA_VISIBLE_DEVICES= python train.py", False),
    # the real thing
    ("CUDA_VISIBLE_DEVICES=0 python train.py", True),
    ("XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 python train.py", True),
    ("uv run train.py --device gpu", True),
    # wrappers do not hide the program
    ("timeout 900 .venv/bin/python -m pytest -q tests/", False),
    ("taskset -c 0-3 env CUDA_VISIBLE_DEVICES=1 python x.py", True),
]


@pytest.mark.parametrize("command,want_gpu", TABLE)
def test_classify(command, want_gpu):
    gpu, _, _ = guard.classify(command)
    assert gpu == want_gpu, command


def test_classify_python_flag():
    _, python, _ = guard.classify("python3 -m pytest -q tests/")
    assert python
    _, python, _ = guard.classify("ls -la")
    assert not python


# --------------------------------------------------------------- RECONCILE --
def test_expired_claim_is_retired(tmp_path):
    seed(tmp_path, "ghost", claim={"mem": 0.3, "minutes": 5,
                                   "granted": stamp(-30), "expires": stamp(-25)})
    out = run(tmp_path, "status")
    assert out.returncode == 0
    assert "ghost" not in open_claims(tmp_path)


def test_dead_session_is_retired(tmp_path):
    seed(tmp_path, "ghost")            # pid 999999: dead by construction
    run(tmp_path, "status")
    assert not os.path.exists(f"{tmp_path}/parties/ghost.json")


def test_history_written_exactly_once(tmp_path):
    seed(tmp_path, "ghost", claim={"mem": 0.3, "minutes": 5,
                                   "granted": stamp(-30), "expires": stamp(-25)})
    for _ in range(3):
        run(tmp_path, "status")
    rows = open(f"{tmp_path}/history/ghost.jsonl").read().strip().splitlines()
    assert len(rows) == 1


def test_concurrent_reconcile_does_not_crash(tmp_path):
    # the incident: 8 parallel readers over dead records, 3 crashed on the
    # exists-then-remove window
    for i in range(6):
        seed(tmp_path, f"ghost{i}",
             claim={"mem": 0.3, "minutes": 5,
                    "granted": stamp(-30), "expires": stamp(-25)},
             request={"mem": 0.3, "minutes": 5, "asked": stamp(-30)})
    env = dict(os.environ, ROTAS_STATE=str(tmp_path))
    procs = [subprocess.Popen([sys.executable, ROTAS, "status"], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
             for _ in range(8)]
    errs = [p.communicate()[1].decode() for p in procs]
    assert all(p.returncode == 0 for p in procs), errs
    assert not any("Traceback" in e for e in errs), errs


# --------------------------------------------------------------- ADMISSION --
def open_claims(state):
    d = f"{state}/gpu"
    return os.listdir(d) if os.path.isdir(d) else []


def test_sustained_claim_blocks_acquire(tmp_path):
    pid, start = live_identity()
    seed(tmp_path, "holder", pid=pid, start=start,
         claim={"mem": 0.5, "minutes": 90,
                "granted": stamp(0), "expires": stamp(90)})
    out = run(tmp_path, "acquire", "gpu", "--mem", "0.4", "--minutes", "60",
              "--why", "test", cwd=str(tmp_path))
    assert out.returncode == 3
    assert "DENIED" in out.stdout


def test_caps_must_sum_under_ceiling(tmp_path):
    pid, start = live_identity()
    seed(tmp_path, "holder", pid=pid, start=start,
         claim={"mem": 0.25, "minutes": 3,
                "granted": stamp(0), "expires": stamp(3)})
    out = run(tmp_path, "acquire", "gpu", "--mem", "0.9", "--minutes", "2",
              "--why", "test", cwd=str(tmp_path))
    assert out.returncode == 3


def test_acquire_grants_on_a_quiet_box(tmp_path):
    out = run(tmp_path, "acquire", "gpu", "--mem", "0.5", "--minutes", "30",
              "--why", "test", cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr
    assert "GRANTED" in out.stdout
    assert len(open_claims(tmp_path)) == 1


def test_manual_mode_queues_instead_of_granting(tmp_path):
    run(tmp_path, "mode", "manual")
    out = run(tmp_path, "acquire", "gpu", "--mem", "0.5", "--minutes", "30",
              "--why", "test", cwd=str(tmp_path))
    assert out.returncode == 4
    assert "PENDING" in out.stdout
    assert not open_claims(tmp_path)
    slug = os.listdir(f"{tmp_path}/requests")[0][:-5]
    out = run(tmp_path, "grant", slug)
    assert out.returncode == 0, out.stderr
    assert len(open_claims(tmp_path)) == 1
    assert not os.listdir(f"{tmp_path}/requests")


# ------------------------------------------------------------------- CORES --
def test_cores_rejects_garbage(tmp_path):
    pid, start = live_identity()
    seed(tmp_path, "someone", pid=pid, start=start)
    for bad in ("banana", "5-2", "0-99999"):
        out = run(tmp_path, "cores", "someone", bad)
        assert out.returncode == 1, bad
    out = run(tmp_path, "cores", "someone", "0-1")
    assert out.returncode == 0


# ------------------------------------------------------------------ RENDER --
def test_render_rewrites_only_the_marked_block(tmp_path):
    note = tmp_path / "note.md"
    note.write_text("# plan\n\nkeep this\n\n<!-- rotas:begin -->\nOLDBLOCK\n"
                    "<!-- rotas:end -->\n\nand this\n")
    out = run(tmp_path, "render", str(note))
    assert out.returncode == 0, out.stderr
    text = note.read_text()
    assert "keep this" in text and "and this" in text
    assert "OLDBLOCK" not in text
    assert "Generated by `rotas render`" in text

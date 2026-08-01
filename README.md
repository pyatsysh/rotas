# rotas: resource leases for coding agents sharing one workstation

[![CI](https://github.com/pyatsysh/rotas/actions/workflows/ci.yml/badge.svg)](https://github.com/pyatsysh/rotas/actions/workflows/ci.yml)

Several coding agents on one machine cannot see each other's work. rotas is
the ledger they share: advisory leases on the GPU and per-session core
ranges, with a hook that stops an agent starting GPU work it never declared.
It needs no daemon and nothing beyond the Python standard library; state is a
directory of JSON files that every command reconciles against the process
table before believing.

```sh
rotas hello                      # sign in; you are handed a core range
rotas status                     # the box, reconciled against /proc and the card
rotas acquire gpu --mem 0.5 --minutes 90 --why "retrain the ablation arms"
rotas renew --minutes 60         # if you overrun your own estimate
rotas release                    # when you finish early
rotas who                        # name the session behind each GPU pid
```

## Motivation

Six agent sessions were working on one WSL2 workstation. Four of them wrote
careful declarations of what they needed into a shared note; the fifth, the
one actually holding 5 GiB of the card, had never been told the note existed.
Nothing on the box could name it: under WSL2 `nvidia-smi` reports a compute
pid with `[N/A]` for its memory, and a Windows-side process does not appear at
all. An undeclared GPU job there is invisible, and the first anyone learns of
it is an out-of-memory kill, or a test that flakes under contention and
cannot be trusted in either direction.

The written ledger failed for a structural reason. A declaration of intent
does not rot, but a claim ("I am on the card until 06:21") is worthless the
moment the session holding it dies, and agent sessions die constantly, from
context exhaustion or simply a closed pane. The next session reads the stale
claim and waits for a job that ended hours ago, or concludes the card is
taken and reroutes to CPU for nothing.

So rotas separates the two. Intent stays in the note, wherever you keep it.
Live state is machine-kept, and four properties make it trustworthy:

1. **Nobody releases a lease by remembering to.** Every claim carries an
   expiry and the pid and start time of the session that made it, and is
   retired the moment it expires or that session dies; a claim naming a
   specific job goes when the job exits. There is no heartbeat to forget and
   no daemon to wedge: liveness is derived from `/proc` on every read.
2. **Attribution is exact.** `rotas who` walks `/proc` from a compute pid up
   to its agent ancestor and reads the terminal pane id out of that
   process's environment, so an undeclared job is named to the pane of the
   session that started it.
3. **Admission control encodes what the hardware can actually do.** Consumer
   cards have no MIG and WSL2 has no MPS, so concurrent kernels time-slice
   and every party slows down. The card is therefore shared by windows of
   time: one sustained job holds it alone, and only short small jobs may
   overlap it.
4. **Memory is the one enforceable fraction.** "Half the compute" cannot be
   promised on this hardware, but memory caps can, so admission adds up the
   declared caps and keeps their sum under a ceiling that leaves the desktop
   compositor alive.

## The guard

`rotas-guard` is a [Claude Code](https://code.claude.com) PreToolUse hook. It
refuses a GPU-shaped Bash command from a session that holds no lease, which
turns the protocol from advice into a property of the box:

```json
"hooks": {
  "PreToolUse": [{"matcher": "Bash", "hooks": [
    {"type": "command", "command": "/path/to/rotas-guard", "timeout": 10}
  ]}],
  "SessionStart": [{"matcher": "*", "hooks": [
    {"type": "command", "command": "rotas hello 2>/dev/null || true", "timeout": 15}
  ]}]
}
```

One way to spot a GPU command is to scan its text for GPU markers, and an
earlier version did exactly that. It blocked `grep -rn torch.cuda src/` and a
commit message that mentioned a CUDA path: a guard that fires on talking
about a thing rather than doing it teaches everyone to route around it. The
classifier therefore looks only at the program in command position, peeling
environment assignments and wrappers (`timeout`, `taskset`, `nice`, `env`)
until the real program surfaces, and it reads explicit opt-outs
(`JAX_PLATFORMS=cpu`, `CUDA_VISIBLE_DEVICES=`) as the opt-outs they are.

It still guesses, so `ROTAS_SKIP=1` at the front of any command runs it
regardless, and every decision is logged so a complaint can be checked against
evidence. When you are the only session on the box, or when the project's
Python stack is CPU-only (checked at sign-in against its venvs), the guard
stays silent. It fails open on every error path: a broken guard must not stop
the work.

## Manual mode

`rotas mode manual` takes the policy out of the loop without losing the
visibility. Nothing is blocked and nothing is auto-granted; an agent's
`acquire` becomes a pending request, and the operator answers it:

```sh
rotas requests                   # what is being asked for
rotas grant retrain --minutes 240
rotas refuse scratch --note "overnight run has the card"
rotas revoke retrain             # take the card back
rotas cores retrain 0-3          # assign core ranges by hand
```

`rotas mode auto` hands allocation back to the policy: cores assigned at
sign-in and admission decided by the rules above, with the guard enforcing.

## Smaller conveniences

- Core ranges adapt to the head count: five parties on twenty cores get four
  each, seven get two, and sharing is named out loud rather than discovered.
- `release` records declared against actual minutes. A party whose recent
  runs overran 1.5x what it declared is told so at its next `acquire`. The
  lease still expires on the declared figure: an estimate nobody is held to
  is not an estimate.
- `rotas render notes.md` rewrites the block between `<!-- rotas:begin -->`
  and `<!-- rotas:end -->` in a coordination note, so a hand-written document
  can carry live tables that cannot go stale.
- `rotas status --json` is the whole state in one call, reconciled, for
  dashboards to sit on.

## What rotas is not

It is cooperative. There is no cgroup on a GPU: a process that ignores the
ledger takes the card anyway, and rotas's job is to make that visible and
attributable. Real isolation would need kernel help that a consumer card does
not offer, and for a fleet of your own agent sessions, visible is enough.
Host-side GPU use (a Windows process, when rotas runs inside WSL2) stays
invisible to the kernel and is reported as exactly that. And it is one box. A
cluster with a scheduler and a queue wants SLURM, and tools like genv already
manage GPU allocation between human users on shared servers; rotas exists for
the machine where the tenants are agent sessions that come and go faster than
any of that machinery can track.

## Install

```sh
git clone https://github.com/pyatsysh/rotas
ln -s "$PWD/rotas/rotas" ~/.local/bin/rotas
ln -s "$PWD/rotas/rotas-guard" ~/.local/bin/rotas-guard
```

Linux, including WSL2. Python 3.9 or later, standard library only.
`nvidia-smi` is used when present; without it the card reads as absent and
the core and RAM machinery stands on its own. Policy constants (caps, floors,
the sustained-job threshold, recognised agent binaries) sit in one block at
the top of `rotas`, and editing them there is the configuration mechanism.

## Tests

```sh
pytest tests/
```

The suite is written from the incidents that shaped the tool: the reconcile
race that crashed three of eight concurrent readers, the classifier that
blocked a grep for mentioning CUDA, the wrapper chain that smuggled a CUDA
assignment past an earlier classifier, the cores command that accepted the
word banana. Each stays fixed.

## Licence

MIT.

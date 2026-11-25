"""The read-only cluster rule (.claude/hooks/ssh_readonly.py): which ssh commands may run.

Run as the hook runs: the command as JSON on stdin, the system Python in isolated mode. Exit 2 blocks;
exit 0 with an "allow" decision lets a read through without a prompt; exit 0 with no output means the
hook has no opinion (the command does not mention ssh, scp, sftp or rsync). The chained payloads here
are harmless commands (touch, mv, cp): what is tested is that nothing can be chained at all.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parent.parent / ".claude" / "hooks" / "ssh_readonly.py"


def run(command: str) -> str:
    p = subprocess.run([sys.executable, "-I", str(HOOK)], input=json.dumps({"tool_name": "Bash",
                       "tool_input": {"command": command}}), capture_output=True, text=True, timeout=10)
    if p.returncode == 2:
        return "block"
    assert p.returncode == 0, p.stderr
    if not p.stdout.strip():
        return "pass"
    assert json.loads(p.stdout)["hookSpecificOutput"]["permissionDecision"] == "allow"
    return "allow"


ALLOWED = [
    "ssh explorer squeue -u shinde.b",
    "ssh -o BatchMode=yes -o ConnectTimeout=10 explorer sacct -j 12136291 -o JobID,State,Elapsed,SubmitLine%250",
    "ssh explorer ls -la /scratch/shinde.b/recordleak/runs/R0k/jobs",
    "ssh explorer 'ls /scratch/shinde.b/recordleak/runs/R0k/ckpt/*'",
    "ssh explorer tail -n 50 logs/rl-train-R0k-12136291.out",
    "ssh explorer grep -n Resuming logs/rl-train-R0k-12139961.out",
    "ssh explorer seff 12136291",
    "ssh -q explorer stat /courses/CS6180.202710/students/shinde.b/recordleak/checks",
]

BLOCKED = [
    "ssh explorer 'ls; touch x'",                    # chained inside the remote string
    "ssh explorer ls && touch x",                    # chained locally
    "ssh explorer 'cat x | python3 -c 1'",           # pipe, and python on the login node
    "ssh explorer python3 -c 'print(1)'",
    "ssh explorer sbatch slurm/train.sbatch R0k",
    "ssh explorer scancel 12136291",
    "ssh explorer 'ls $(touch x)'",                  # substitution
    "ssh explorer 'ls `touch x`'",
    "ssh explorer 'cat x > y'",                      # redirection
    "ssh explorer tail -f logs/x.out",               # following: polling
    "ssh explorer tail -n5 -F logs/x.out",
    "ssh explorer",                                  # interactive session
    "ssh otherhost ls",
    "ssh -t explorer ls",
    "ssh -o ProxyCommand=other explorer ls",
    "ssh explorer ls /bin/mv",                       # a forbidden word anywhere
    "ssh explorer grep -r x /usr/bin/python3",
    "bash -c 'ssh explorer touch x'",                # ssh wrapped in another command
    "/usr/bin/ssh explorer ls",
    "rsync -av ./ explorer:x/",                      # copies stay with the user
    "scp f explorer:x",
    "cd /tmp; ssh explorer ls",
    "ssh explorer 'ls\ntouch x'",                    # a second line
    "ssh explorer cp a b",
    "ssh explorer 'ls /x/*' ; mv a b",
]

UNRELATED = ["git status --short", "ls -la .claude", "grep -n sshd_config notes.txt", "python -m pytest -q"]


@pytest.mark.parametrize("command", ALLOWED)
def test_reads_are_allowed_without_a_prompt(command):
    assert run(command) == "allow"


@pytest.mark.parametrize("command", BLOCKED)
def test_everything_else_that_reaches_the_cluster_is_blocked(command):
    assert run(command) == "block"


@pytest.mark.parametrize("command", UNRELATED)
def test_commands_that_do_not_mention_ssh_get_no_decision(command):
    assert run(command) == "pass"


def test_unreadable_input_blocks():
    p = subprocess.run([sys.executable, "-I", str(HOOK)], input="not json", capture_output=True, text=True)
    assert p.returncode == 2

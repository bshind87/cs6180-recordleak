"""PreToolUse hook on Bash: read-only SSH to the cluster, enforced rather than agreed (2026-11-25).

A Bash command that mentions ssh, scp, sftp or rsync is allowed only if it is exactly one
`ssh [-o BatchMode=yes] [-o ConnectTimeout=N] [-q] [-T] explorer <remote command>`, where the remote
command
  * starts with one of READ_COMMANDS,
  * uses only characters in SAFE (no ; & | ` $ ( ) < > newline \\ ! # [ ] { }), so the remote shell
    cannot chain, substitute, redirect or expand anything: a prefix rule would let `ls; rm x` through,
  * contains no word from FORBIDDEN anywhere (python on the login node, submissions, writes),
  * does not follow a file (`tail -f`): one read, then exit; no polling.
Anything else is blocked with exit code 2 and the reason on stderr. A command that passes is allowed
without a prompt. scp, sftp and rsync are always blocked: copies stay with the user.

Commands that do not mention those tools get no decision from this hook (exit 0, no output).
"""

from __future__ import annotations

import json
import re
import shlex
import sys

HOST = "explorer"
READ_COMMANDS = {"squeue", "sacct", "seff", "ls", "stat", "cat", "head", "tail", "grep"}
FORBIDDEN = {"python", "python3", "sbatch", "scancel", "srun", "salloc", "scontrol", "rm", "mv", "cp",
             "rsync", "scp", "chmod", "chown", "mkdir", "touch", "tee", "dd", "ln", "kill", "pkill",
             "bash", "sh", "zsh", "env", "xargs", "nohup", "watch", "sed", "awk", "perl", "vim", "nano"}
SAFE = re.compile(r"^[A-Za-z0-9 _./*?=,:%+@~'\"-]+$")
MENTIONS = re.compile(r"(?<![A-Za-z0-9_-])(ssh|scp|sftp|rsync)(?![A-Za-z0-9_-])")
LOCAL_OPTIONS = {("-o", re.compile(r"^BatchMode=yes$")), ("-o", re.compile(r"^ConnectTimeout=\d{1,3}$"))}
LOCAL_FLAGS = {"-q", "-T"}


def check(command: str) -> str | None:
    """None if the command may run; otherwise why not."""
    if not MENTIONS.search(command):
        return None
    if "\n" in command or "\r" in command:
        return "multi-line commands that mention ssh are not allowed"
    try:
        tokens = shlex.split(command)
    except ValueError as e:
        return f"cannot parse the command ({e})"
    if not tokens or tokens[0] != "ssh":
        return "only a plain `ssh explorer <read command>` may mention ssh, scp, sftp or rsync"
    i = 1
    while i < len(tokens) and tokens[i].startswith("-"):
        if tokens[i] in LOCAL_FLAGS:
            i += 1
            continue
        if i + 1 < len(tokens) and any(tokens[i] == flag and pat.match(tokens[i + 1]) for flag, pat in LOCAL_OPTIONS):
            i += 2
            continue
        return f"ssh option {tokens[i]!r} is not allowed (only -o BatchMode=yes, -o ConnectTimeout=N, -q, -T)"
    if i >= len(tokens) or tokens[i] != HOST:
        return f"ssh is allowed only to {HOST!r}"
    remote = " ".join(tokens[i + 1:])
    if not remote.strip():
        return "an interactive ssh session is not allowed; give one read command"
    if not SAFE.match(remote):
        bad = sorted({c for c in remote if not SAFE.match(c)})
        return f"the remote command contains characters that are not allowed: {''.join(bad)!r}"
    try:
        words = shlex.split(remote)
    except ValueError as e:
        return f"cannot parse the remote command ({e})"
    if not words or words[0] not in READ_COMMANDS:
        return f"remote command {words[0] if words else ''!r} is not one of {sorted(READ_COMMANDS)}"
    hit = sorted({w.rsplit("/", 1)[-1] for w in words} & FORBIDDEN)
    if hit:
        return f"the remote command contains {hit}"
    if words[0] == "tail" and any(w in ("-f", "-F", "--follow") or (w.startswith("-") and not w.startswith("--")
                                                                    and ("f" in w or "F" in w)) for w in words[1:]):
        return "tail -f follows a file: one read only, no polling"
    return None


def main() -> None:
    try:
        payload = json.load(sys.stdin)
        command = payload.get("tool_input", {}).get("command", "")
    except Exception as e:  # a hook that cannot read its input must not let a command through
        print(f"ssh_readonly hook: cannot read the tool input ({e})", file=sys.stderr)
        sys.exit(2)
    if not MENTIONS.search(command):
        sys.exit(0)
    reason = check(command)
    if reason:
        print(f"Blocked by the read-only cluster rule: {reason}.", file=sys.stderr)
        sys.exit(2)
    json.dump({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow",
                                      "permissionDecisionReason": "read-only ssh to explorer"}}, sys.stdout)
    sys.exit(0)


if __name__ == "__main__":
    main()

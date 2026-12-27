"""Check Git identities, tracked text and notebook outputs without printing matches."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MASKED = re.compile(r"(?:[\w.+-]+@users\.noreply\.github\.com|noreply@github\.com)", re.I)
EMAIL = re.compile(r"[\w.+%-]{1,64}@[\w.-]+\.[a-z]{2,}\b", re.I)
PRIVATE_PATH = re.compile(
    r"(?<![\w./])(?:/(?:Users|home)/[\w.-]+(?:/|\b)|/private/var/(?:folders)/|[A-Z]:[\\/]+Users[\\/]+)",
    re.I,
)
SECRET = re.compile(
    r"-----BEGIN (?:[\w ]+ )?PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|hf_|sk-)[\w-]{20,}"
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}\b|https?://[^/\s:@]+:[^/\s@]+@"
    r"""|(?i:\b(?:api[_-]?key|password|access[_-]?token|client[_-]?secret)["']?\s*[:=]\s*["'][^'"\s]{8,}["'])"""
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL)


def text_issues(text):
    if any(not MASKED.fullmatch(m[0]) for m in EMAIL.finditer(text)):
        yield "unmasked email"
    if PRIVATE_PATH.search(text):
        yield "local path"
    if SECRET.search(text):
        yield "possible secret"


def file_issues(name, raw, current):
    if current and Path(name).name.lower() in {
        ".env",
        "kaggle.json",
        "credentials.json",
        "id_rsa",
        "id_ed25519",
    }:
        yield "local credentials file"
    if b"\0" in raw and not name.endswith(".ipynb"):
        return  # Binary files are outside this text check.
    text = raw.decode("utf-8", errors="replace")
    yield from text_issues(text)
    if current and name.endswith(".ipynb"):
        try:
            notebook = json.loads(text)
            if notebook.get("metadata", {}).get("widgets") or any(
                cell.get("outputs") or cell.get("execution_count") is not None
                for cell in notebook["cells"]
            ):
                yield "clear notebook outputs and execution counts"
        except (ValueError, KeyError, TypeError, AttributeError):
            yield "invalid notebook"


def files(revision=None, staged=False, seen=None, current=True):
    entries = git("ls-tree", "-rz", revision) if revision else git("ls-files", "-sz")
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        meta, name = entry.decode("utf-8", errors="replace").split("\t", 1)
        mode, middle, last = meta.split()
        oid = last if revision else middle
        if any(text_issues(name)) or not name.isprintable():
            yield "sensitive or invalid file name"
            continue
        if mode == "160000":
            continue  # Submodules have independent histories.
        if seen is not None:
            if oid in seen:
                continue
            seen.add(oid)
        if revision or staged:
            data = git("cat-file", "blob", oid)
        else:
            path = ROOT / name
            if not path.exists():
                continue
            if path.is_symlink() or ROOT not in path.resolve().parents:
                yield f"{name}: check symbolic link before publication"
                continue
            data = path.read_bytes()
        for issue in file_issues(name, data, current):
            yield f"{name}: {issue}"


def checks(staged=False, all_history=False):
    if staged:
        # git var includes per-command config and GIT_AUTHOR/COMMITTER_EMAIL overrides.
        for role in ("AUTHOR", "COMMITTER"):
            identity = git("var", f"GIT_{role}_IDENT").decode()
            email = re.search(r"<([^<>]+)> \d+ [+-]\d{4}", identity)
            if not email or not MASKED.fullmatch(email[1]):
                yield f"{role.lower()}: configure your GitHub noreply address"
            else:
                yield from (f"{role.lower()}: {issue}" for issue in text_issues(identity))
        yield from files(staged=True)
        return
    if all_history and git("rev-parse", "--is-shallow-repository").strip() == b"true":
        yield "full history requires a complete clone"
    log = git(
        "log",
        "-z",
        "--format=%H%x00%ae%x00%ce%x00%an%n%cn%n%B",
        *(["HEAD"] if all_history else ["-1", "HEAD"]),
    )
    fields = iter(log.decode("utf-8", errors="replace").split("\0"))
    seen = set()
    for i, (rev, author, committer, message) in enumerate(zip(fields, fields, fields, fields)):
        for role, value in (("author", author), ("committer", committer)):
            if not MASKED.fullmatch(value):
                yield f"{rev[:10]}: unmasked {role} address"
        for issue in text_issues(message):
            yield f"{rev[:10]}: commit metadata: {issue}"
        for issue in files(rev, seen=seen, current=i == 0):
            yield f"{rev[:10]}: {issue}"
    yield from files()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all-history", action="store_true", help="Include all ancestors of HEAD")
    mode.add_argument(
        "--staged", action="store_true", help="Check the index and effective Git identities"
    )
    args = parser.parse_args()
    try:
        problems = sorted(set(checks(**vars(args))))
    except (OSError, UnicodeError, subprocess.CalledProcessError, ValueError):
        print(
            "Publication check incomplete. Check Git identity, repository and file access.",
            file=sys.stderr,
        )
        return 2
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print("Publication checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

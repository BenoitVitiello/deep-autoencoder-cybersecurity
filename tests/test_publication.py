"""Integration tests in an isolated, disposable Git repository."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

CHECK = Path(__file__).resolve().parents[1] / "scripts" / "check_publication.py"
MASKED = "demo" + "@users.noreply.github.com"
PRIVATE = "sample" + "@example.invalid"


class PublicationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.script = self.root / "scripts" / CHECK.name
        self.script.parent.mkdir()
        shutil.copyfile(CHECK, self.script)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        self.git("init", "-q")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", MASKED)
        self.file = self.root / "example.txt"
        self.file.write_text("public\n")
        self.git("add", ".")

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, env=self.env, check=True, capture_output=True)

    def check(self, *args, expected=0, **overrides):
        result = subprocess.run(
            [sys.executable, str(self.script), *args],
            cwd=self.root,
            env={**self.env, **overrides},
            capture_output=True,
            text=True,
        )
        output = result.stdout + result.stderr
        self.assertNotIn(PRIVATE, output)
        self.assertEqual(result.returncode, expected, output)
        return output

    def test_index_and_identity_overrides(self):
        self.file.write_text(PRIVATE)
        self.check("--staged")  # The private change is unstaged.
        for role in ("AUTHOR", "COMMITTER"):
            output = self.check("--staged", expected=1, **{f"GIT_{role}_EMAIL": PRIVATE})
            self.assertIn(role.lower(), output)
        self.git("add", ".")
        self.file.write_text("public")
        self.assertIn("example.txt", self.check("--staged", expected=1))

    def test_old_metadata_text_and_notebook_policy(self):
        nb = self.root / "analysis.ipynb"
        nb.write_text(json.dumps({"cells": [{"outputs": [{"text": "old"}]}]}))
        self.file.write_text(PRIVATE)
        self.git("add", ".")
        self.git("-c", "user.email=" + PRIVATE, "commit", "-qm", PRIVATE)
        nb.write_text(json.dumps({"cells": [{"execution_count": None, "outputs": []}]}))
        self.file.write_text("public")
        self.git("commit", "-qam", "Clean version")
        self.check()
        report = self.check("--all-history", expected=1)
        for item in ("author", "committer", "commit metadata", "example.txt"):
            self.assertIn(item, report)
        self.assertNotIn("analysis.ipynb", report)

    def test_current_notebook_paths_and_secrets(self):
        self.git("commit", "-qm", "Initial")
        nb = self.root / "analysis.ipynb"
        nb.write_text(json.dumps({"cells": [{"execution_count": 1, "outputs": []}]}))
        self.git("add", ".")
        self.assertIn("notebook outputs", self.check("--staged", expected=1))
        nb.write_text('{"cells": []}')
        secret = "ghp_" + "x" * 36
        path = "/" + "Users" + "/example/project/"
        self.file.write_text(secret + "\n" + path)
        report = self.check(expected=1)
        self.assertIn("possible secret", report)
        self.assertIn("local path", report)
        self.assertNotIn(secret, report)
        self.assertNotIn(path, report)


if __name__ == "__main__":
    unittest.main()

"""Synthetic Python sources exercise the documentation guard; no research data are used."""
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from .doccheck import executable_tree, main


class DocumentationCheck(unittest.TestCase):
    def test_nested_docstrings_and_comments(self):
        source = b'class C:\n    async def f(self):\n        return 3\n'
        documented = b'"module"\nclass C:\n    "class"\n    # reason\n    async def f(self):\n        "method"\n        return 3\n'
        self.assertEqual(executable_tree(source, "a"), executable_tree(documented, "b"))

    def test_string_data_and_non_docstring_statements_are_preserved(self):
        for before, after in [('return "m"', 'return "cm"'), ('if True:\n        "a"', 'if True:\n        "b"')]:
            self.assertNotEqual(executable_tree('def f():\n    ' + before, "a"),
                                executable_tree('def f():\n    ' + after, "b"))

    def test_cli_against_git(self):
        with TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            # An isolated synthetic repo keeps machine-specific identity out of the fixture.
            subprocess.run(["git", "init", "-q"], check=True)
            path = Path("module.py")
            path.write_text("x = 1\n")
            subprocess.run(["git", "add", "--", str(path)], check=True)
            subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                            "-c", "commit.gpgsign=false", "commit", "-qm", "fixture"], check=True)
            args = ["--base", "HEAD", str(path)]
            path.write_text('"documentation"\nx = 1\n')
            self.assertEqual(main(args), 0)
            path.write_text("x = 2\n")
            self.assertEqual(main(args), 1)
            path.write_text("x = \n")
            self.assertEqual(main(args), 2)
            path.unlink()
            self.assertEqual(main(args), 2)

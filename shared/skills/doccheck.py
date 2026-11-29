"""Compare working Python sources with a Git commit, ignoring comments and docstrings."""
import argparse
import ast
from pathlib import Path
import subprocess
import sys


def executable_tree(source, filename):
    """Preserve string expressions except actual module, class and function docstrings."""
    tree = ast.parse(source, filename=filename, type_comments=True)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                del node.body[0]
    return ast.dump(tree, include_attributes=False)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Git revision before documentation edits")
    parser.add_argument("files", nargs="+", type=Path, help="Working-tree Python paths")
    args = parser.parse_args(argv)
    try:
        root = Path(git("rev-parse", "--show-toplevel").decode().strip())
        revision = git("rev-parse", "--verify", "--end-of-options", args.base + "^{commit}").decode().strip()
        changed = False
        for path in args.files:
            name = path.resolve().relative_to(root).as_posix()
            previous = git("-C", str(root), "show", f"{revision}:{name}")
            equal = executable_tree(previous, name) == executable_tree(path.read_bytes(), name)
            print(f"{'ok' if equal else 'changed'}  {name}")
            changed |= not equal
        return int(changed)
    except subprocess.CalledProcessError as error:
        print(error.stderr.decode(errors="replace").strip(), file=sys.stderr)
    except (OSError, ValueError, SyntaxError) as error:
        print(error, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())

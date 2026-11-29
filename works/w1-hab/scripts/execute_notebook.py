"""Execute the hand-in notebook on a fresh kernel using this Python environment."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, NamedTemporaryFile

import nbformat
from nbclient import NotebookClient

WORK = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK/"notebook.ipynb")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.offline:
        os.environ["HAB_OFFLINE"] = "1"
    book = nbformat.read(WORK/"notebook.ipynb", as_version=4)
    for cell in book.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("execution", None)
    with TemporaryDirectory() as tmp:
        kernel = Path(tmp)/"kernels"/"hab-repro"
        kernel.mkdir(parents=True)
        (kernel/"kernel.json").write_text(json.dumps({"argv": [sys.executable,"-m","ipykernel_launcher","-f",
                                                             "{connection_file}"],
                                                    "display_name": "HAB-01", "language": "python"}))
        os.environ["JUPYTER_PATH"] = os.pathsep.join(filter(None, [tmp, os.environ.get("JUPYTER_PATH")]))
        client = NotebookClient(book, kernel_name="hab-repro", timeout=900, record_timing=False)
        client.execute(cwd=str(WORK))
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False, suffix=".ipynb") as stream:
        temp = Path(stream.name)
    try:
        nbformat.write(book, temp)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Исполнено {sum(c.cell_type=='code' for c in book.cells)} ячеек: {output}")


if __name__ == "__main__":
    main()

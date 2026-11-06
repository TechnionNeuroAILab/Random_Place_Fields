"""Execute notebooks in place with the current Python interpreter.

Useful when `jupyter nbconvert` belongs to another environment.

    python3 run_notebook.py fig4_mean_field_theory.ipynb [more.ipynb ...]
"""
import os
import sys
import time

import nbformat
from nbclient import NotebookClient


def run(path: str, timeout: int = 7200) -> None:
    path = os.path.abspath(path)
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": os.path.dirname(path)}},
    )
    t0 = time.time()
    try:
        client.execute()
    finally:
        nbformat.write(nb, path)        # also keeps the traceback if a cell fails
    print(f"executed {os.path.basename(path)} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(p)

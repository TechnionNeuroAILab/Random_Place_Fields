import os, sys, nbformat
here = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1]
names = sorted(f for f in os.listdir(here) if f[0] == "c" and f[1:3].isdigit())
old = nbformat.read(out, 4)
nb = nbformat.v4.new_notebook(metadata=old.metadata)
for f in names:
    src = open(os.path.join(here, f)).read().rstrip("\n")
    nb.cells.append(nbformat.v4.new_code_cell(src) if f.endswith(".py") else nbformat.v4.new_markdown_cell(src))
nbformat.validate(nb)
nbformat.write(nb, out)
print(len(nb.cells), "cells")

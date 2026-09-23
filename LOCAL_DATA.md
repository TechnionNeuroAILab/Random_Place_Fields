# Local folders not in git

These directories are required for a full paper build but are **not** pushed to GitHub:

| Path | Contents |
|---|---|
| `data/` | Raw datasets (`data_science/`, `data_nature/`). Only `data/.gitkeep` is tracked. |
| `paper_overleaf_repo/` | Canonical Overleaf manuscript + figures (has its own git history). Entire tree is gitignored. |

Place them next to `code/` on your machine. The one-command build is:

```bash
python code/build_paper.py
```

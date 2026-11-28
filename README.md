# Navier-Stokes, one term at a time

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/professor314/navier-stokes-notebook/HEAD?labpath=navier_stokes.ipynb)

Open it on Binder to read it with all the results already rendered, or run the cells yourself.

A Jupyter notebook that builds the Navier-Stokes equations up from their pieces in plain NumPy,
then puts them together into a small 2D fluid solver, and ends with what "blow-up" means and the
2026 AI-assisted proof claims.

- `navier_stokes.ipynb`: the notebook (saved with outputs, about 15 MB because of the GIFs)
- `build_notebook.py`: generates the notebook from plain Python strings. Edit this, rerun it, then
  re-execute the notebook
- `requirements.txt`, `runtime.txt`: for Binder (Taichi needs Python 3.9 to 3.13)

## Run locally

```powershell
C:\Users\profe\.venvs\navier-stokes\Scripts\jupyter-lab.exe
```

To rebuild and re-execute from the command line:

```powershell
$py = "C:\Users\profe\.venvs\navier-stokes\Scripts\python.exe"
& $py build_notebook.py
& "C:\Users\profe\.venvs\navier-stokes\Scripts\jupyter-nbconvert.exe" --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ns --ExecutePreprocessor.timeout=900 navier_stokes.ipynb
```

Note: on this machine `python -m ...` fails in that venv (uv's Python install has a stale stdlib
link), so use the `.exe` entry points above. The `ns` kernel is set up to avoid `-m`.

Full run takes about 3 minutes on a laptop.

## Status

Draft. Check the section 9 facts again before publishing; the 2026 results were still under review.

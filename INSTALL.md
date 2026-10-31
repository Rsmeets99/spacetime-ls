# Installation

Use 64-bit Python 3.12. Run these commands from the repository root.

Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e .
python -m spacetime_ls.check_installation
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -c constraints.txt -e .
.venv\Scripts\python.exe -m spacetime_ls.check_installation
```

On Windows, use `.venv\Scripts\python.exe` in place of `python` in the run
commands. Activation is optional; no PowerShell execution-policy change is needed.

The check imports NGSolve, NumPy, SciPy and Matplotlib, solves and refines a small
finite-element system, and verifies PDF output in a temporary directory. It should
finish with `Installation check passed.`

See the [NGSolve installation guide](https://ngsolve.org/installation.html) for
platform-specific native-library setup. Continue with the [run instructions](README.md).

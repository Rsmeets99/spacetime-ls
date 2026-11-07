# Installation

Use 64-bit Python 3.12. Run these commands from the repository root. The commands
install the versions pinned in `constraints.txt`; the current paper results record
CPython 3.12.3 and NGSolve/Netgen 6.2.2608 on Linux/WSL2.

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
For commands that change directory, first save its absolute path with
`$Python = (Resolve-Path .venv\Scripts\python.exe).Path` and invoke `& $Python`.

The check imports NGSolve, NumPy, SciPy and Matplotlib, solves and refines a small
finite-element system, and verifies PDF output in a temporary directory. It should
finish with `Installation check passed.`

See the [NGSolve installation guide](https://ngsolve.org/installation.html) for
platform-specific native-library setup. Continue with the [run instructions](README.md).

For CSV-only reproduction, a separate environment needs only NumPy and Matplotlib:

```sh
python -m pip install -c constraints.txt numpy matplotlib
```

Do not install this project's full package for that workflow; its dependencies
include NGSolve. Run `python src/spacetime_ls/postprocess.py` from the checkout root.
The sensitivity audit needs the full installation above and saved checkpoints
from both studies (`--checkpoints`); it needs no additional packages.
See [workflow requirements](src/spacetime_ls/README.md#reproduction-and-sensitivity-audit).

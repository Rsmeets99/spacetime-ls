"""Sequential studies, completed-level resume, and table-driven figure export."""

import argparse
import gc
import hashlib
import json
import os
import shutil
from contextlib import chdir
from pathlib import Path

# Apply the same defaults to the console script and python -m entry point.
# NGSolve and error-integration threads are controlled by the run configuration.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import ngsolve as ng
import numpy as np

from .adaptivity import residuals, mark
from .errors import ErrorDiagnostics
from .io import (Progress, computer_specs, metadata, now, read_config, records,
                 validate_output, write_json, write_table, load_solution)
from .mesh import absorbing_face_indices, audit, fingerprint, grid_shape, make_mesh, refine
from .problem import load_problem
from .solver import System


def run(config, mode, output, resume=False, overwrite=False):
    if resume and overwrite:
        raise ValueError("Use either --resume or --overwrite, not both")
    validate_output(output, mode=mode, problem=config.problem)
    ng.SetNumThreads(config.threads)
    with ng.TaskManager():
        _study(config, mode, output, resume, overwrite)


def _study(config, mode, output, resume, overwrite):
    output = Path(output)
    progress = Progress(config, mode)
    current = metadata(config, mode)
    problem = load_problem(config.problem, config.alpha, config.reference)
    if resume:
        if not all((output / name).is_file() for name in ("metadata.json", "base.vol")):
            raise ValueError(
                f"Cannot resume '{output}': missing metadata.json or base.vol. "
                "Use a new output directory without --resume, or use --overwrite "
                "to restart an existing study."
            )
        saved = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError(f"Invalid study metadata in '{output}/metadata.json'")
        for key, label in (
            ("config", "configuration"),
            ("mode", "refinement mode"),
            ("physical", "physical parameters"),
            ("versions", "dependency versions"),
            ("source_sha256", "source code"),
        ):
            actual, requested = saved.get(key), current[key]
            if key == "config" and isinstance(actual, dict):
                controls = {"target_dofs", "max_dofs", "max_levels", "threads", "checkpoints"}
                actual = {k: v for k, v in actual.items() if k not in controls}
                requested = {k: v for k, v in requested.items() if k not in controls}
            if actual != requested:
                detail = ""
                if key == "config" and isinstance(saved.get(key), dict):
                    detail = "; " + ", ".join(
                        f"{name}: saved={saved[key].get(name)!r}, "
                        f"requested={current[key].get(name)!r}"
                        for name in sorted(saved[key].keys() | current[key].keys())
                        if saved[key].get(name) != current[key].get(name)
                    )
                raise ValueError(
                    f"Cannot resume '{output}': {label} mismatch{detail}. "
                    "Resume requires the original configuration, mode, code and "
                    "dependencies. Use --overwrite to discard this run and start "
                    "fresh, or choose another --output directory."
                )
        completed = records(output)
        if [r["level"] for r in completed] != list(range(len(completed))):
            raise ValueError("Cannot resume nonconsecutive completed levels")
        if completed and completed[-1]["N_total"] > config.max_dofs:
            raise ValueError("The requested DOF ceiling is below an already completed level")
        actual = hashlib.sha256((output / "base.vol").read_bytes()).hexdigest()
        if actual != saved.get("initial_mesh_sha256"):
            raise ValueError(
                f"Cannot resume '{output}': initial mesh checksum mismatch. "
                "Restore the original base.vol, or use --overwrite to start fresh."
            )
        requested_config = current["config"]
        current = saved
        current["config"] = requested_config
        progress.previous_elapsed = current["runtime"]["total_elapsed_seconds"]
        if current["runtime"]["sessions"][-1]["status"] == "running":
            current["runtime"]["sessions"][-1]["status"] = "unfinalized"
    else:
        if output.exists() or output.is_symlink():
            if not overwrite:
                raise FileExistsError(
                    f"Output '{output}' already exists. Use --resume to continue a "
                    "matching saved run, --overwrite to discard this run and start "
                    "fresh, or choose another --output directory."
                )
            # Only replace a study directory (or an empty directory), never its parent.
            cwd = Path.cwd()
            if (
                output.is_symlink()
                or output.resolve() in (cwd, *cwd.parents)
                or not output.is_dir()
                or (any(output.iterdir()) and not (output / "metadata.json").is_file())
            ):
                raise ValueError(
                    f"Refusing to overwrite '{output}': choose an existing study "
                    "directory or an empty directory, not a parent, file or symlink."
                )
            if any(output.iterdir()):
                saved = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
                if (
                    not isinstance(saved, dict)
                    or not isinstance(saved.get("config"), dict)
                    or saved.get("mode") not in ("uniform", "adaptive")
                ):
                    raise ValueError(f"Refusing to overwrite '{output}': not a study directory")
            shutil.rmtree(output)
        output.mkdir(parents=True, exist_ok=False)
        current["runtime"] = dict(total_elapsed_seconds=0.0, sessions=[])
        completed = []

    session = dict(elapsed_seconds=0.0, status="running", computer=computer_specs(config.threads))
    current["runtime"]["sessions"].append(session)

    def save_metadata(status="running"):
        # Checkpoint the active session; resume adds time without counting downtime twice.
        elapsed = progress.elapsed_seconds
        session.update(elapsed_seconds=elapsed, status=status)
        current["runtime"]["total_elapsed_seconds"] = progress.previous_elapsed + elapsed
        write_json(output / "metadata.json", current)

    save_metadata()
    write_table(output / "history.csv", completed)
    state = dict(status="running", started=now(), completed_levels=len(completed))
    if completed:
        progress.level = completed[-1]["level"]
        progress.total, progress.free = completed[-1]["N_total"], completed[-1]["N_free"]
        state["last_total_dofs"] = progress.total
    write_json(output / "status.json", state)
    reason = "level_limit"
    growth = dict.fromkeys(("refined_parent_elements", "closure_refined_elements", "added_total_dofs",
                           "added_tetrahedra", "added_absorbing_faces", "subdivided_absorbing_faces"), 0)
    try:
        if completed and completed[-1]["N_total"] >= config.target_dofs:
            reason = "target_reached"
            return
        with progress.doing("reference preparation"):
            errors = ErrorDiagnostics(problem, config.error_order, config.threads)
            current['errors'] = errors.metadata
            save_metadata()
        with progress.doing("meshing"):
            if not resume:
                base_count = 3 * int(np.prod(np.array(grid_shape(problem, config.maxh)) + 1))
                if base_count > config.max_dofs:
                    reason = "dof_limit"
                    state["attempted_total_dofs"] = base_count
                    return
                mesh = make_mesh(problem, config.maxh)
                mesh.ngmesh.Save(str(output / "base.vol"))
                del mesh
                current["initial_mesh_sha256"] = hashlib.sha256(
                    (output / "base.vol").read_bytes()
                ).hexdigest()
                save_metadata()
            # All runs start from this identical serialized base, including resume.
            # Netgen's Windows loader mishandles Unicode paths; use the basename.
            with chdir(output):
                mesh = ng.Mesh("base.vol")
            progress.total = 3 * mesh.nv
            if progress.total > config.max_dofs:
                reason = "dof_limit"
                state["attempted_total_dofs"] = 3 * mesh.nv
                return
            owners = audit(mesh, problem)
            system = System(mesh, problem, config.quadrature, uniform=mode == "uniform")
            progress.total, progress.free = system.fes.ndof, system.fes.FreeDofs().NumSet()
        # Rebuild coarse operators; recover only the last solution for the warm start.
        for rec in completed:
            progress.start_level(rec["level"])
            progress.total, progress.free = system.fes.ndof, system.fes.FreeDofs().NumSet()
            owners = audit(mesh, problem)
            if progress.total > config.max_dofs:
                raise ValueError("Replay exceeds configured DOF ceiling")
            if (progress.total, progress.free, mesh.ne, fingerprint(mesh)) != (
                    rec["N_total"], rec["N_free"], rec["tetrahedra"], rec["mesh_sha256"]):
                raise ValueError("Replay mesh differs from the saved refinement sequence")
            if progress.total >= config.target_dofs:
                reason = "target_reached"
                return
            if rec["marked"] == 0:
                reason = "zero_estimator"
                return
            if rec["level"] + 1 == config.max_levels:
                return
            with progress.doing("assembly (resume hierarchy)"):
                system.assemble(rhs=False)
            with progress.doing("preconditioner setup (resume hierarchy)"):
                system.setup()
            if rec is completed[-1]:
                checkpoint = output / f"level_{rec['level']:03d}" / "solution.npy"
                if checkpoint.is_file():
                    with progress.doing("loading solution"):
                        system.solution.vec.FV().NumPy()[:] = load_solution(checkpoint, rec)
                else:
                    # Recompute only the last completed field to recover the warm start.
                    with progress.doing("resume warm start"):
                        system.f.Assemble()
                        system.solve(config.tolerance, config.maxiter, progress)
            progress.start_level(rec["level"] + 1)
            with progress.doing("meshing"):
                marked = np.load(output / f"level_{rec['level']:03d}" / "marked.npy")
                growth = refine(mesh, marked, uniform=mode == "uniform", report=True)
                system.fes.Update()
                progress.total, progress.free = system.fes.ndof, system.fes.FreeDofs().NumSet()
        for level in range(len(completed), config.max_levels):
            if progress.level != level:
                progress.start_level(level)
            progress.total, progress.free = system.fes.ndof, system.fes.FreeDofs().NumSet()
            if progress.total != 3 * mesh.nv:
                raise ValueError("Expected three scalar vertex P1 spaces")
            if progress.total > config.max_dofs:
                reason = "dof_limit"
                state["attempted_total_dofs"] = progress.total
                state["attempted_refinement"] = growth
                break
            with progress.doing("mesh audit"):
                owners = audit(mesh, problem)
            for stage, action in (
                ("assembly", system.assemble),
                ("preconditioner setup", system.setup),
            ):
                with progress.doing(stage):
                    action()
            with progress.doing("solve"):
                solution, solve_info = system.solve(config.tolerance, config.maxiter, progress)
            with progress.doing("estimator"):
                indicators, norms = residuals(mesh, solution, problem, config.quadrature, owners,
                                              volume_residual=system.volume_residual())
            with progress.doing("errors"):
                norms.update(errors.evaluate(mesh, solution, norms, progress))
            progress.message(f"eta={norms['eta']:.6g} e_X={norms['e_X']:.6g} "
                             f"e_X_G={norms['e_X_G']:.6g} eta/e_X={norms['eta_over_e_X']}")
            with progress.doing("marking"):
                marked = np.arange(mesh.ne) if mode == "uniform" else mark(indicators, config.theta)
            boundary_faces = absorbing_face_indices(mesh)
            touching = np.zeros(mesh.ne, dtype=bool)
            touching[owners[boundary_faces]] = True
            record = dict(
                level=level,
                N_total=progress.total,
                N_free=progress.free,
                tetrahedra=mesh.ne,
                absorbing_faces=len(boundary_faces),
                mesh_sha256=fingerprint(mesh),
                marked=len(marked),
                **norms,
                **solve_info,
                **growth,
                marked_total_fraction=float(indicators[marked].sum()/indicators.sum()) if indicators.sum() else 0.,
                marked_touching_absorbing=int(touching[marked].sum()),
                added_free_dofs=progress.free-completed[-1]["N_free"] if completed else 0,
                completed=now(),
            )
            with progress.doing("saving"):
                temporary = output / f".level_{level:03d}.tmp"
                if temporary.exists():
                    shutil.rmtree(temporary)
                temporary.mkdir()
                np.save(temporary / "marked.npy", marked)
                if config.checkpoints:
                    np.save(temporary / "solution.npy", solution.vec.FV().NumPy())
                    record["solution_sha256"] = hashlib.sha256((temporary / "solution.npy").read_bytes()).hexdigest()
                record.update(level_seconds=progress.level_seconds,
                              **{f"{key}_seconds": progress.timings.get(key, 0.0)
                                 for key in ("assembly", "solve", "estimator", "errors")},
                              timings_seconds=dict(progress.timings))
                write_json(temporary / "record.json", record)
                temporary.rename(output / f"level_{level:03d}")
                completed.append(record)
                write_table(output / "history.csv", completed)
                state["completed_levels"] = level + 1
                state["last_total_dofs"] = progress.total
                write_json(output / "status.json", state)
                save_metadata()
            del solution, indicators
            gc.collect()
            if progress.total >= config.target_dofs:
                reason = "target_reached"
                break
            if len(marked) == 0:
                reason = "zero_estimator"
                break
            if level + 1 < config.max_levels:
                # Netgen retains historical edges: nedge cannot predict new vertices.
                # Refine first, then check the actual count before assembly or solve.
                progress.start_level(level + 1)
                with progress.doing("meshing"):
                    growth = refine(mesh, marked, uniform=mode == "uniform", report=True)
                    system.fes.Update()
                    progress.total, progress.free = system.fes.ndof, system.fes.FreeDofs().NumSet()
    except KeyboardInterrupt:
        reason = "interrupted"
        raise
    except Exception as error:
        # Record failure without concealing it; the last committed level survives.
        reason = "solver_failure" if progress.stage == "solve" else "failed"
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        state.update(status=reason, finished=now())
        write_json(output / "status.json", state)
        save_metadata(reason)
        progress.message(f"stop={reason} output={output}")


def parser():
    p=argparse.ArgumentParser(prog="spacetime-ls",description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    r=sub.add_parser("run",help="Run a uniform or adaptive study")
    r.add_argument("--config",type=Path,required=True)
    r.add_argument("--mode",choices=("uniform","adaptive"),default="uniform")
    r.add_argument("--output",type=Path)
    existing=r.add_mutually_exclusive_group()
    existing.add_argument("--resume",action="store_true",help="Continue saved levels with matching settings and code")
    existing.add_argument("--overwrite",action="store_true",help="Replace the selected study")
    r.add_argument("--target-dofs",type=int)
    r.add_argument("--max-dofs",type=int)
    r.add_argument("--threads",type=int)
    r.add_argument("--checkpoints",action=argparse.BooleanOptionalAction,default=None,
                   help="Save solutions for optional GIFs; the resume journal is always saved")
    e=sub.add_parser("export",help="Plot recorded convergence; optionally include a comparison GIF")
    e.add_argument("--uniform",type=Path,help="Uniform study (default: OUTPUT/uniform if present)")
    e.add_argument("--adaptive",type=Path,help="Adaptive study (default: OUTPUT/adaptive if present)")
    e.add_argument("--output",type=Path,default=Path("results"))
    e.add_argument("--gif",action="store_true",help="Add final adaptive temperature and reference difference; use uniform if adaptive is absent")
    return p


def main(argv=None):
    p=parser();args=p.parse_args(argv)
    try:
        if args.command=="run":
            config=read_config(args.config,mode=args.mode,target_dofs=args.target_dofs,max_dofs=args.max_dofs,
                               threads=args.threads,checkpoints=args.checkpoints)
            output=args.output or ((Path('results') if config.problem=='heated_channel'
                                   else Path('local_dev')/config.problem)/args.mode)
            run(config,args.mode,output,args.resume,args.overwrite)
        else:
            from .figures import export
            export(args.uniform,args.adaptive,args.output,gif=args.gif)
    except (OSError,ValueError,RuntimeError) as error:
        p.exit(2,f"{p.prog}: error: {error}\n")
    except KeyboardInterrupt:
        retry="use --resume to continue saved levels" if args.command=="run" else "rerun the command"
        p.exit(130,f"{p.prog}: interrupted; {retry}.\n")

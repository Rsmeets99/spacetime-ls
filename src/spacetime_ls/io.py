"""Small configuration, atomic records, provenance and terminal progress."""

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import tomllib
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from .problem import NAMES, load_problem
from .solver import Quadrature
from .errors import ERROR_COLUMNS

THREAD_ENVIRONMENT = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
COMPUTER_FIELDS = (
    "operating_system", "os_release", "windows_build", "linux_distribution",
    "architecture", "cpu_model", "logical_cpu_count", "cpu_affinity_count",
    "ram_bytes", "python_implementation", "python_version", "ngsolve_threads",
)


def computer_specs(threads):
    """Relevant specs using the standard library; never collect hostnames or paths."""
    system = platform.system()
    model = platform.processor() or None
    distribution = None
    if system == "Linux":
        try:
            entries = (line.partition(":") for line in Path("/proc/cpuinfo").read_text().splitlines())
            model = next((value.strip() for key, _, value in entries
                          if key.strip() == "model name"), model)
        except OSError:
            pass
        try:
            info = platform.freedesktop_os_release()
            distribution = " ".join(info[key] for key in ("NAME", "VERSION_ID") if key in info)
        except OSError:
            pass
    elif system == "Windows":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                model = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    # Keep only numeric thread settings, not arbitrary environment values.
    thread_limits = {}
    for name in THREAD_ENVIRONMENT:
        value = os.environ.get(name, "")
        counts = value.split(",")
        thread_limits[name] = (
            ",".join(str(int(n)) for n in counts)
            if all(n.strip().isdecimal() and int(n) > 0 for n in counts) else None
        )
    return dict(
        operating_system=system, os_release=platform.release(),
        windows_build=platform.version() if system == "Windows" else None,
        linux_distribution=distribution, architecture=platform.machine(),
        cpu_model=model, logical_cpu_count=os.cpu_count(), cpu_affinity_count=affinity,
        ram_bytes=physical_memory_bytes(), python_implementation=platform.python_implementation(),
        python_version=platform.python_version(), ngsolve_threads=threads,
        thread_environment=thread_limits,
    )


def physical_memory_bytes():
    """OS-visible total physical RAM, not process memory usage or a peak measurement."""
    try:
        if platform.system() == "Windows":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                    (name, ctypes.c_uint64) for name in
                    ("total_phys", "avail_phys", "total_page", "avail_page",
                     "total_virtual", "avail_virtual", "avail_extended")
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            query = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
            query.argtypes = [ctypes.POINTER(MemoryStatus)]
            query.restype = ctypes.c_int
            return int(status.total_phys) if query(ctypes.byref(status)) else None
        pages, page_size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size) if pages > 0 and page_size > 0 else None
    except (AttributeError, OSError, ValueError):
        return None


def public_runtime(runtime):
    """Export durations and selected specs from the actual runs, not the export host."""
    return dict(
        total_elapsed_seconds=runtime["total_elapsed_seconds"],
        sessions=[dict(
            elapsed_seconds=session["elapsed_seconds"], status=session["status"],
            computer={**{key: session["computer"][key] for key in COMPUTER_FIELDS},
                      "thread_environment": {
                          key: session["computer"]["thread_environment"][key]
                          for key in THREAD_ENVIRONMENT}},
        ) for session in runtime["sessions"]],
    )


@dataclass(frozen=True)
class Config:
    problem: str = "heated_channel"
    maxh: float = .23
    alpha: float | None = None
    theta: float = .25
    target_dofs: int = 1500000
    max_dofs: int = 5000000
    max_levels: int = 100
    threads: int = 8
    tolerance: float = 1e-10
    maxiter: int = 12000
    volume_order: int | None = None
    initial_order: int | None = None
    absorbing_order: int | None = None
    error_order: int = 8
    checkpoints: bool = True
    reference: dict | None = None

    def __post_init__(self):
        if self.problem not in NAMES:
            raise ValueError(f"Unknown problem; choose from {NAMES}")
        if self.reference is not None and not isinstance(self.reference,dict):
            raise ValueError("reference must be a table")
        if self.problem=="heated_channel":
            from .problems.heated_channel import HeatedSettings
            defaults=asdict(HeatedSettings())
            for name,value in (self.reference or {}).items():
                if name not in defaults:
                    raise ValueError(f"Unknown reference parameter {name}")
                default=defaults[name]
                entries=value if isinstance(default,tuple) else (value,)
                if isinstance(default,tuple) and (not isinstance(value,(tuple,list)) or len(value)!=len(default)):
                    raise ValueError(f"Invalid reference parameter {name}")
                if not all(type(v) in (int,float) and np.isfinite(v) for v in entries):
                    raise ValueError(f"Reference parameter {name} must be finite and numeric")
                if type(default) is int and type(value) is not int:
                    raise ValueError(f"Reference parameter {name} must be an integer")
        problem=load_problem(self.problem,self.alpha,self.reference)
        object.__setattr__(self,'alpha',problem.alpha)
        defaults={"heated_channel":(12,4,16),"smooth":(16,4,12),"polynomial":(10,4,12)}[self.problem]
        for name,value in zip(('volume_order','initial_order','absorbing_order'),defaults):
            if getattr(self,name) is None:object.__setattr__(self,name,value)
            if type(getattr(self,name)) is not int or getattr(self,name)<value:
                raise ValueError(f"{name} must be an integer >= {value}")
        for name in ('target_dofs','max_dofs','max_levels','threads','maxiter'):
            if type(getattr(self,name)) is not int or getattr(self,name)<=0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.error_order) is not int or self.error_order < 4:
            raise ValueError('error_order must be an integer >= 4')
        if self.max_dofs<self.target_dofs or not 0<self.maxh<=1 or not 0<self.theta<=1:
            raise ValueError("Invalid mesh size, marking fraction or DoF limits")
        if not np.isfinite(self.alpha) or self.alpha<=0 or not 0<self.tolerance<1:
            raise ValueError("Invalid alpha or tolerance")
        if type(self.checkpoints) is not bool:raise ValueError("checkpoints must be boolean")

    @property
    def quadrature(self):
        return Quadrature(self.volume_order,self.initial_order,self.absorbing_order)


def read_config(path,*,mode="uniform",**overrides):
    data=tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if mode not in ("uniform","adaptive"):
        raise ValueError("Mode must be uniform or adaptive")
    for name in ('target_dofs','max_dofs'):
        limits=data.get(name)
        if isinstance(limits,dict):
            if (set(limits)!={'uniform','adaptive'} or
                    any(type(value) is not int or value<=0 for value in limits.values())):
                raise ValueError(f"{name} must specify positive integers for uniform and adaptive")
            # Store selected scalar limits in study metadata; CLI overrides apply last.
            data[name]=limits[mode]
    data.update({k:v for k,v in overrides.items() if v is not None})
    try:return Config(**data)
    except TypeError as error:raise ValueError(f"Invalid configuration: {error}") from error


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    replace_file(temporary, path)


def replace_file(temporary, path):
    # Windows file watchers can briefly lock the destination; keep replacement atomic.
    for attempt in range(5):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            sleep(0.05 * (attempt + 1))


def metadata(config, mode):
    source = Path(__file__).parent
    versions = {
        k: importlib.metadata.version(k)
        for k in ("ngsolve", "netgen-mesher", "numpy", "matplotlib", "scipy")
    }
    result = dict(
        solver=("PCG / symmetric geometric multigrid V-cycle / vertex-block Gauss-Seidel / "
                f"{2 if mode == 'uniform' else 1} pre/post smoothing sweeps / nested warm start"),
        quadrature=asdict(config.quadrature),
        config=asdict(config),
        mode=mode,
        physical=physical_metadata(config),
        versions=versions,
        source_sha256={
            p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source.rglob("*")) if p.is_file() and p.suffix == ".py"
        },
    )
    # Compare resume provenance in the same representation as the saved JSON.
    return json.loads(json.dumps(result))


def physical_metadata(config):
    problem=load_problem(config.problem,config.alpha,config.reference)
    data=dict(problem=problem.name,final_time=problem.final_time,alpha=problem.alpha,
              x_interfaces=problem.x_interfaces,y_interfaces=problem.y_interfaces)
    if problem.reference_settings is not None:
        data.update(parameters=asdict(problem.reference_settings),
                    state=['temperature','negative physical x heat flux','negative physical y heat flux'],
                    conductivity='a(t)*diag(k_x(t,x),k_y(y))',
                    boundary='sigma_x + alpha*v = alpha*R(t)*B(y)',
                    reference='Independent conforming numerical temperature and flux reference')
    else:
        data.update(M='identity',N='zero',state=['v','sigma_x','sigma_y'])
    return data


def validate_output(output,*,mode=None,problem):
    """Keep paper artifacts in results/ and verification runs in local_dev/."""
    output=Path(output)
    if problem=='heated_channel':
        intended=Path('results')/mode if mode else Path('results')
        if output.resolve()!=intended.resolve():raise ValueError(f"Paper output must be {intended}")
    elif Path('local_dev').resolve() not in output.resolve().parents:
        raise ValueError("Verification output must be a subdirectory of local_dev/")
    if output.is_symlink():raise ValueError("Output must not be a symbolic link")
    return output


def records(directory):
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(Path(directory).glob("level_*/record.json"))
    ]


COLUMNS = ("level", "N_total", "N_free", "eta", "eta_volume", "eta_initial", "eta_absorbing", *ERROR_COLUMNS,
           "iterations", "level_seconds", "assembly_seconds", "solve_seconds", "estimator_seconds",
           "errors_seconds",
           "tetrahedra", "absorbing_faces", "marked", "marked_touching_absorbing", "marked_total_fraction",
           "refined_parent_elements", "closure_refined_elements", "added_total_dofs", "added_free_dofs",
           "added_tetrahedra", "added_absorbing_faces", "subdivided_absorbing_faces", "algebraic_relative_residual")


def write_table(path, rows):
    """Publish completed diagnostics atomically, without recomputing numerical quantities."""
    path = Path(path)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow("nan" if row.get(key) is None else format(row[key], ".17g")
                            for key in COLUMNS)
    replace_file(temporary, path)


def load_solution(path, record):
    if not path.is_file():
        raise ValueError(f"No saved solution at level {record['level']}; enable --checkpoints when running")
    if hashlib.sha256(path.read_bytes()).hexdigest() != record.get("solution_sha256"):
        raise ValueError("Solution checkpoint checksum mismatch")
    values = np.load(path, allow_pickle=False)
    if values.dtype != np.float64 or values.shape != (record["N_total"],) or not np.all(np.isfinite(values)):
        raise ValueError("Invalid solution checkpoint values")
    return values

class Progress:
    def __init__(self, config, mode):
        self.label = f"{config.problem}/{mode}"
        self.level, self.total, self.free = 0, "?", "?"
        self.stage = "meshing"
        self.started = self.level_started = perf_counter()
        self.previous_elapsed = 0.0
        self.timings = {}

    def start_level(self, level):
        self.level = level
        self.level_started = perf_counter()
        self.timings = {}

    @property
    def level_seconds(self):
        return perf_counter() - self.level_started

    @property
    def elapsed_seconds(self):
        return perf_counter() - self.started

    def message(self, text):
        clock = perf_counter()
        print(
            f"{self.label} level={self.level} N_total={self.total} N_free={self.free} "
            f"{self.stage} total_elapsed={self.previous_elapsed + clock-self.started:.1f}s "
            f"stage_elapsed={clock-self.level_started:.1f}s {text}",
            flush=True,
        )

    @contextmanager
    def doing(self, stage):
        self.stage = stage
        started = perf_counter()
        self.message("start")
        try:
            yield
        finally:
            self.timings[stage] = self.timings.get(stage, 0.0) + perf_counter() - started
        self.message("done")

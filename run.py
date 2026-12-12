"""Stdlib-only environment bootstrapper and program runner for Drone Analyst.

Checks whether required libraries for a profile ('pipeline' or 'app') are already
available in the active Python or local `.venv`. If anything is missing, creates
`.venv`, installs the matching requirements file (CPU-only for pipeline), and
executes the requested command inside `.venv`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
VENV_DIR = ROOT_DIR / ".venv"

PROFILE_MODULES: dict[str, tuple[str, ...]] = {
    "pipeline": (
        "torch",
        "torchvision",
        "ultralytics",
        "cv2",
        "pydantic",
        "yaml",
        "PIL",
        "numpy",
        "pytest",
    ),
    "app": (
        "streamlit",
        "pydantic",
        "yaml",
        "pandas",
        "PIL",
    ),
}

PROFILE_REQUIREMENTS: dict[str, Path] = {
    "pipeline": ROOT_DIR / "requirements-pipeline.txt",
    "app": ROOT_DIR / "requirements-app.txt",
}


def venv_python(venv_dir: Path = VENV_DIR) -> Path:
    """Return the path to the Python executable inside the virtual environment."""
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def has_required_modules(python_exe: Path, modules: tuple[str, ...]) -> bool:
    """Return True if every required module can be imported by `python_exe`."""
    check_code = (
        "import importlib.util, sys; "
        f"mods = {list(modules)!r}; "
        "missing = [m for m in mods if importlib.util.find_spec(m) is None]; "
        "sys.exit(0 if not missing else 1)"
    )
    res = subprocess.run(
        [str(python_exe), "-c", check_code],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return res.returncode == 0


def ensure_venv_and_install(profile: str) -> Path:
    """Ensure an environment with all `profile` dependencies exists and return its Python."""
    if profile not in PROFILE_MODULES:
        raise ValueError(f"Unknown profile: {profile}")

    modules = PROFILE_MODULES[profile]
    req_file = PROFILE_REQUIREMENTS[profile]

    # 1. Check current interpreter first (if already inside a prepared env).
    current_py = Path(sys.executable)
    if has_required_modules(current_py, modules):
        return current_py

    # 2. Check existing .venv next.
    target_py = venv_python(VENV_DIR)
    if target_py.exists() and has_required_modules(target_py, modules):
        return target_py

    # 3. Create .venv if missing and install requirements.
    if not target_py.exists():
        print(f"[bootstrap] Creating virtual environment at {VENV_DIR} ...")
        venv.create(VENV_DIR, with_pip=True)

    print(f"[bootstrap] Installing dependencies from {req_file.name} ...")
    subprocess.run(
        [str(target_py), "-m", "pip", "install", "--upgrade", "pip"],
        check=True,
    )
    subprocess.run(
        [str(target_py), "-m", "pip", "install", "-r", str(req_file)],
        check=True,
    )
    subprocess.run(
        [str(target_py), "-m", "pip", "install", "--no-deps", "-e", str(ROOT_DIR)],
        check=True,
    )

    if not has_required_modules(target_py, modules):
        raise RuntimeError(f"Dependencies still missing after installing {req_file.name}")

    return target_py


def _build_env(python_exe: Path) -> dict[str, str]:
    env = os.environ.copy()
    src_path = str(ROOT_DIR / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
    env["CUDA_VISIBLE_DEVICES"] = ""
    cache_dir = ROOT_DIR / ".cache" / "ultralytics"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env.setdefault("YOLO_CONFIG_DIR", str(cache_dir))
    venv_bin = str(python_exe.parent)
    env["PATH"] = f"{venv_bin}{os.pathsep}{env.get('PATH', '')}"
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check/install dependencies in .venv and run a Drone Analyst command."
    )
    parser.add_argument(
        "command",
        choices=["check", "test", "text", "dump", "build", "app", "exec"],
        help="Target task to run after environment verification.",
    )
    parser.add_argument(
        "--profile",
        choices=["pipeline", "app"],
        default=None,
        help="Override dependency profile (defaults based on command).",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Extra arguments forwarded to the target command.",
    )
    parsed = parser.parse_args(argv)

    profile = parsed.profile or ("app" if parsed.command == "app" else "pipeline")
    python_exe = ensure_venv_and_install(profile)
    env = _build_env(python_exe)
    extra = [a for a in parsed.args if a != "--"]

    if parsed.command == "check":
        print(f"[bootstrap] Profile '{profile}' is ready using {python_exe}")
        return 0
    if parsed.command == "test":
        cmd = [str(python_exe), "-m", "pytest", *extra]
    elif parsed.command == "text":
        target = extra or ["data/scenarios/repeat_truck.json"]
        cmd = [str(python_exe), "-m", "analyst.adapters.text_adapter", *target]
    elif parsed.command == "dump":
        cmd = [str(python_exe), "scripts/dump_video.py", *extra]
    elif parsed.command == "build":
        cmd = [str(python_exe), "scripts/build_index.py", *extra]
    elif parsed.command == "app":
        cmd = [str(python_exe), "-m", "streamlit", "run", "app/streamlit_app.py", *extra]
    else:
        if not extra:
            parser.error("'exec' requires python arguments, e.g.: python run.py exec -m pytest -q")
        cmd = [str(python_exe), *extra]

    return subprocess.run(cmd, cwd=str(ROOT_DIR), env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

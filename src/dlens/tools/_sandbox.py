# tools/_sandbox.py
"""Sandbox execution backends for the V2 simulation code-generation agent.

Agreed 2026-07-11: generated lenstronomy code runs in a self-hosted Docker image
(lenstronomy pre-installed) — Pydantic's Monty / code mode can't import native libs.

Convention: the generated script writes its final image as a numpy ``.npy`` file to
the path in the ``DLENS_OUTPUT`` environment variable; the sandbox reads it back into
memory for validation and deletes the job dir, so runs leave nothing on disk.

Two backends:
* ``DockerSandbox`` — the real, isolated backend (see ../../sandbox/Dockerfile).
* ``LocalSandbox`` — runs the script in a subprocess on the host. **Insecure — for
  OFFLINE TESTS with trusted code only**, never for untrusted LLM output.
"""

from __future__ import annotations

import json
import math
import os
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

_OUTPUT_NAME = "output.npy"
# Upper bound on sandbox output bytes read back onto the host. Legitimate
# outputs are 2-D lensing images: the param validator allows numPix up to
# 1024 (a 1024x1024 float64 array is 8 MiB), and the pinned eval grids top
# out at 200x200. 64 MiB sits well above both while bounding host memory
# for untrusted generated code.
_MAX_OUTPUT_BYTES = 64 * 1024 * 1024
# GNU `timeout` (without `-k`) returns 124 on timeout; 137 means SIGKILL (e.g. OOM).
_TIMEOUT_RETURN_CODES = (124,)


def _docker_job_root() -> str:
    """Parent dir for DockerSandbox job dirs. Override with DLENS_SANDBOX_DIR.

    The job dir is bind-mounted into the container, so the Docker daemon must be
    able to see it. On macOS, ``tempfile`` puts it under /var/folders, which Colima
    does not share with its VM: the container then sees an empty /work and every
    run fails with "can't open file '/work/prog.py'". $HOME is shared by default
    by both Colima and Docker Desktop.
    """
    root = os.getenv("DLENS_SANDBOX_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "dlens", "sandbox"
    )
    os.makedirs(root, exist_ok=True)
    return root


def _job_dir(prefix: str, root: Optional[str] = None) -> tempfile.TemporaryDirectory:
    """A per-run dir, deleted on exit. Cleanup errors are ignored so that a file the
    script left behind (e.g. one owned by the container's user) never fails a run."""
    return tempfile.TemporaryDirectory(prefix=prefix, dir=root, ignore_cleanup_errors=True)


def _read_output(path: str) -> Optional[bytes]:
    """Read regular output bytes without following symlinks or reading special files."""
    try:
        lstat_info = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(lstat_info.st_mode):
        return None

    # Combine O_NOFOLLOW (prevent symlink race after lstat) and O_NONBLOCK (never hang on a FIFO).
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError:
        return None

    try:
        fstat_info = os.fstat(fd)
        if not stat.S_ISREG(fstat_info.st_mode):
            return None
        if fstat_info.st_size > _MAX_OUTPUT_BYTES:
            return None
        fh = os.fdopen(fd, "rb")
        fd = -1
    except OSError:
        return None
    finally:
        if fd != -1:
            os.close(fd)

    with fh:
        # Bounded read as well as the size pre-check: a file that grows after
        # the fstat check still loads at most cap+1 bytes into host memory.
        data = fh.read(_MAX_OUTPUT_BYTES + 1)
        return data if len(data) <= _MAX_OUTPUT_BYTES else None


def _output_over_limit(path: str) -> bool:
    """True when a regular output file exceeds the cap (for the error message)."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size > _MAX_OUTPUT_BYTES


@dataclass
class SandboxProvenance:
    """Identity and build metadata for the Docker image used by a run."""

    image_id: str
    lenstronomy_version: Optional[str] = None
    numpy_version: Optional[str] = None
    scipy_version: Optional[str] = None
    astropy_version: Optional[str] = None
    pyhalo_commit: Optional[str] = None
    deeplensesim_commit: Optional[str] = None
    colossus_version: Optional[str] = None


@dataclass
class ExecResult:
    """Result of running a generated script in a sandbox."""

    ok: bool
    # -1 = sentinel: no process return code exists (docker missing, timeout, never ran)
    returncode: int = -1
    stdout: str = ""
    stderr: str = ""
    output: Optional[bytes] = None  # the produced .npy file's bytes, if any
    error: Optional[str] = None
    provenance: Optional[SandboxProvenance] = None


@runtime_checkable
class Sandbox(Protocol):
    name: str

    def run(self, code: str, *, timeout: float = 120.0) -> ExecResult:
        ...


class LocalSandbox:
    """Run code in a host subprocess. INSECURE — offline tests / trusted code only."""

    name = "local"

    def run(self, code: str, *, timeout: float = 120.0) -> ExecResult:
        with _job_dir("dlens_local_sandbox_") as workdir:
            prog = os.path.join(workdir, "prog.py")
            out = os.path.join(workdir, _OUTPUT_NAME)
            # UTF-8, not the locale default: Python reads source files as UTF-8
            # (PEP 3120), and the locale default on Windows is a code page such as
            # cp1252, which can't encode e.g. "θ" and mis-encodes e.g. "—".
            with open(prog, "w", encoding="utf-8") as fh:
                fh.write(code)
            # Pass only the environment variables needed to launch Python
            # and preserve basic platform functionality. Never expose host
            # credentials or unrelated environment variables to generated code.
            allowed_env = (
                "PATH",
                "HOME",
                "USERPROFILE",
                "TMPDIR",
                "TEMP",
                "TMP",
                "LANG",
                "LC_ALL",
                "SYSTEMROOT",
            )
            env = {key: os.environ[key] for key in allowed_env if key in os.environ}
            env["DLENS_OUTPUT"] = out
            try:
                proc = subprocess.run(
                    [sys.executable, prog],
                    capture_output=True, encoding="utf-8", errors="replace", timeout=timeout, env=env, cwd=workdir,
                )
            except subprocess.TimeoutExpired:
                return ExecResult(ok=False, error=f"timed out after {timeout}s")
            output = _read_output(out)
            over_limit = _output_over_limit(out)
        # `ok` means the process exited successfully; whether it produced output is
        # reported separately via `output` (validation checks both).
        ok = proc.returncode == 0
        if ok and output is None and over_limit:
            error = f"sandbox output exceeds {_MAX_OUTPUT_BYTES}-byte limit"
        elif ok:
            error = None
        else:
            error = f"process exited with code {proc.returncode}"
        return ExecResult(
            ok=ok, returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr,
            output=output,
            error=error,
        )


class DockerSandbox:
    """Run code in an isolated lenstronomy container (see sandbox/Dockerfile)."""

    name = "docker"

    def __init__(
        self,
        image: Optional[str] = None,
        *,
        memory: Optional[str] = None,
        cpus: Optional[float] = None,
        pids_limit: Optional[int] = None,
    ) -> None:
        """Configure the container, preferring explicit values over environment variables."""
        self.image = (
            image if image is not None else os.getenv("DLENS_SANDBOX_IMAGE") or "dlens-lenstronomy:latest"
        )
        self.memory = memory if memory is not None else os.getenv("DLENS_SANDBOX_MEMORY") or "2g"
        cpu_value = cpus if cpus is not None else os.getenv("DLENS_SANDBOX_CPUS", "1")
        self.cpus = float(cpu_value)
        pid_value = pids_limit if pids_limit is not None else os.getenv("DLENS_SANDBOX_PIDS_LIMIT", "256")
        self.pids_limit = int(pid_value)
        if not math.isfinite(self.cpus) or self.cpus <= 0:
            raise ValueError("cpus must be greater than zero")
        if self.pids_limit <= 0:
            raise ValueError("pids_limit must be greater than zero")
        if not self.image.strip():
            raise ValueError("image must not be empty")
        if not self.memory.strip():
            raise ValueError("memory must not be empty")

    def _inspect_image(self) -> tuple[Optional[SandboxProvenance], Optional[str]]:
        """Resolve the requested tag once and run by immutable image ID."""
        try:
            proc = subprocess.run(
                ["docker", "image", "inspect", self.image],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
        except FileNotFoundError:
            return None, "docker not found on PATH"
        except subprocess.TimeoutExpired:
            return None, "timed out inspecting Docker image"
        if proc.returncode:
            detail = proc.stderr.strip()
            # `docker run` pulls a missing remote image implicitly. Preserve that
            # behavior while resolving a stable ID for provenance and execution.
            if "No such image" in detail:
                try:
                    pull = subprocess.run(
                        ["docker", "pull", self.image],
                        capture_output=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=300,
                    )
                except FileNotFoundError:
                    return None, "docker not found on PATH"
                except subprocess.TimeoutExpired:
                    return None, "timed out pulling Docker image"
                if pull.returncode:
                    pull_detail = pull.stderr.strip()
                    return None, pull_detail or f"docker pull exited with code {pull.returncode}"
                return self._inspect_image()
            return None, detail or f"docker image inspect exited with code {proc.returncode}"
        try:
            image_info = json.loads(proc.stdout)[0]
            image_id = image_info["Id"]
            config = image_info.get("Config") or {}
            labels = config.get("Labels") or {}
        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None, "docker image inspect returned invalid metadata"
        return SandboxProvenance(
            image_id=image_id,
            lenstronomy_version=labels.get("org.dlens.lenstronomy.version"),
            numpy_version=labels.get("org.dlens.numpy.version"),
            scipy_version=labels.get("org.dlens.scipy.version"),
            astropy_version=labels.get("org.dlens.astropy.version"),
            pyhalo_commit=labels.get("org.dlens.pyhalo.commit"),
            deeplensesim_commit=labels.get("org.dlens.deeplensesim.commit"),
            colossus_version=labels.get("org.dlens.colossus.version"),
        ), None

    def run(self, code: str, *, timeout: float = 120.0) -> ExecResult:
        provenance, inspect_error = self._inspect_image()
        if provenance is None:
            return ExecResult(ok=False, error=inspect_error)
        container_timeout = max(1, math.ceil(timeout))
        with _job_dir("dlens_docker_sandbox_", _docker_job_root()) as workdir:
            # UTF-8 for the container's Python; see LocalSandbox.run.
            with open(os.path.join(workdir, "prog.py"), "w", encoding="utf-8") as fh:
                fh.write(code)
            host_out = os.path.join(workdir, _OUTPUT_NAME)
            cmd = [
                "docker", "run", "--rm",
                "--network=none", f"--memory={self.memory}", f"--cpus={self.cpus:g}",
                f"--pids-limit={self.pids_limit}",
                "-v", f"{workdir}:/work", "-w", "/work",
                "-e", "DLENS_OUTPUT=/work/" + _OUTPUT_NAME,
                provenance.image_id, "timeout", str(container_timeout), "python", "/work/prog.py",
            ]
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout + 30
                )
            except FileNotFoundError:
                return ExecResult(ok=False, error="docker not found on PATH", provenance=provenance)
            except subprocess.TimeoutExpired:
                return ExecResult(
                    ok=False, error=f"timed out after {timeout}s", provenance=provenance
                )
            output = _read_output(host_out)
            over_limit = _output_over_limit(host_out)
        # `ok` means the container process exited successfully; output existence is
        # reported separately via `output` (validation checks both).
        ok = proc.returncode == 0
        if ok and output is None and over_limit:
            error = f"sandbox output exceeds {_MAX_OUTPUT_BYTES}-byte limit"
        elif ok:
            error = None
        elif proc.returncode in _TIMEOUT_RETURN_CODES:
            error = f"timed out after {container_timeout}s"
        elif proc.returncode == 137:
            error = "killed (exit code 137, possibly out of memory; the container is limited to 2 GB)"
        else:
            error = f"docker run exited with code {proc.returncode}"
        return ExecResult(
            ok=ok, returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr,
            output=output,
            error=error,
            provenance=provenance,
        )


def get_sandbox(
    name: str = "docker",
    *,
    image: Optional[str] = None,
    memory: Optional[str] = None,
    cpus: Optional[float] = None,
    pids_limit: Optional[int] = None,
) -> Sandbox:
    """Return a sandbox backend. Default 'docker' (the real one); 'local' for tests."""
    name = (name or "docker").lower()
    if name == "local":
        return LocalSandbox()
    if name == "docker":
        return DockerSandbox(image=image, memory=memory, cpus=cpus, pids_limit=pids_limit)
    raise ValueError(f"Unknown sandbox: {name!r} (expected docker | local)")

"""Tests for the opt-in Docker sandbox hardening flags."""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

from dlens.tools import _sandbox
from dlens.tools._sandbox import DockerSandbox, get_sandbox

_GOOD = (
    "import os\nimport numpy as np\n"
    "np.save(os.environ['DLENS_OUTPUT'], np.arange(64 * 64).reshape(64, 64).astype(float))\n"
)
_INSPECT = '[{"Id":"sha256:test-image","Config":{"Labels":{}}}]'


def _install_fake(monkeypatch, tmp_path, seen):
    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))

    def run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=_INSPECT, stderr="")
        seen["cmd"] = cmd
        job_dir = cmd[cmd.index("-v") + 1].removesuffix(":/work")
        np.save(os.path.join(job_dir, "output.npy"), np.arange(64.0).reshape(8, 8))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(_sandbox.subprocess, "run", run)


def _assert_no_hardening_flags(cmd):
    for flag in ("--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--tmpfs"):
        assert flag not in cmd
    assert not any(flag.startswith("--memory-swap=") for flag in cmd)


def test_docker_sandbox_hardening_is_off_by_default(monkeypatch, tmp_path):
    seen = {}
    _install_fake(monkeypatch, tmp_path, seen)

    r = DockerSandbox().run(_GOOD)

    assert r.ok
    assert DockerSandbox().hardening is False
    _assert_no_hardening_flags(seen["cmd"])


@pytest.mark.parametrize(
    ("init_kwargs", "expected_memory"),
    [
        ({"hardening": True}, "2g"),
        ({"hardening": True, "memory": "8g"}, "8g"),
    ],
    ids=["default-memory", "custom-memory"],
)
def test_docker_sandbox_adds_opt_in_hardening_flags(
    monkeypatch, tmp_path, init_kwargs, expected_memory
):
    seen = {}
    _install_fake(monkeypatch, tmp_path, seen)

    r = DockerSandbox(**init_kwargs).run(_GOOD)

    assert r.ok
    cmd = seen["cmd"]
    for flag in (
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--memory={expected_memory}",
        f"--memory-swap={expected_memory}",
    ):
        assert flag in cmd
    tmpfs_values = [cmd[i + 1] for i, value in enumerate(cmd) if value == "--tmpfs"]
    assert tmpfs_values == [
        "/tmp:rw,nosuid,nodev,size=64m",
        "/home/sandbox:rw,nosuid,nodev,size=64m",
    ]
    assert cmd[cmd.index("-v") + 1].endswith(":/work")


def test_get_sandbox_forwards_hardening():
    configured = get_sandbox(
        "docker", image="custom:tag", memory="4g", cpus=2, pids_limit=64, hardening=True
    )

    assert isinstance(configured, DockerSandbox)
    assert (
        configured.image,
        configured.memory,
        configured.cpus,
        configured.pids_limit,
        configured.hardening,
    ) == ("custom:tag", "4g", 2, 64, True)

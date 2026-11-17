"""Docker 沙盒的确定性测试，不启动真实容器。"""

import pytest
import subprocess
from types import SimpleNamespace


from tool_result import ErrorCode
import tools
from tools import run_terminal_command


@pytest.fixture
def non_root_user(monkeypatch):
    monkeypatch.setattr(tools.os, "getuid", lambda: 501)
    monkeypatch.setattr(tools.os, "getgid", lambda: 20)


def invoke_terminal(project_dir, command="python -V"):
    return run_terminal_command.invoke(
        {"command": command, "project_dir": str(project_dir)}
    )


def test_docker_command_has_security_limits(tmp_path, monkeypatch, non_root_user):
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0, stderr="", stdout="Python 3.12")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    assert invoke_terminal(tmp_path)["success"] is True
    command, options = calls[0]

    assert command[:3] == ["docker", "run", "--rm"]
    assert "--pull=never" in command
    assert "--network=none" in command
    assert "--cap-drop=ALL" in command
    assert "--security-opt=no-new-privileges" in command
    assert "--read-only" in command
    assert "--memory=512m" in command
    assert "--memory-swap=512m" in command
    assert "--cpus=1.0" in command
    assert "--pids-limit=64" in command
    assert command[command.index("--user") + 1] == "501:20"
    assert f"{tmp_path.resolve()}:/workspace:rw" in command
    assert "/tmp:rw,nosuid,nodev,size=64m,mode=1777" in command
    assert command[-3:] == ["sh", "-c", "python -V"]
    assert options["timeout"] == 60


def test_rejects_root_user(tmp_path, monkeypatch):
    monkeypatch.setattr(tools.os, "getuid", lambda: 0)
    monkeypatch.setattr(tools.os, "getgid", lambda: 0)

    def should_not_run(*args, **kwargs):
        pytest.fail("root 用户不应触发 Docker")

    monkeypatch.setattr(tools.subprocess, "run", should_not_run)

    assert invoke_terminal(tmp_path)["success"] is False
    assert invoke_terminal(tmp_path)["error"]["code"] == ErrorCode.PERMISSION_DENIED


def test_invalid_project_dir_does_not_start_docker(
    tmp_path, monkeypatch, non_root_user
):
    monkeypatch.setattr(
        tools.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("非法项目目录不能执行 Docker"),
    )
    result = invoke_terminal(tmp_path / "missing")
    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.INVALID_ARGUMENT


def test_timeout_forces_container_cleanup(tmp_path, monkeypatch, non_root_user):
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if args[1] == "run":
            raise subprocess.TimeoutExpired(cmd=args, timeout=60)
        return SimpleNamespace(returncode=0, stderr="", stdout="removed")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    result = invoke_terminal(tmp_path, "sleep 100")
    container_name = calls[0][calls[0].index("--name") + 1]

    assert result["error"]["code"] == ErrorCode.TIMEOUT
    assert result["data"]["cleanup_confirmed"] is True
    assert calls[1] == ["docker", "rm", "-f", container_name]


def test_cleanup_failure_is_reported(tmp_path, monkeypatch, non_root_user):
    def fake_run(args, **kwargs):
        if args[1] == "run":
            raise subprocess.TimeoutExpired(cmd=args, timeout=60)
        return SimpleNamespace(returncode=1, stderr="permission denied", stdout="")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    result = invoke_terminal(tmp_path, "sleep 100")
    assert result["error"]["code"] == ErrorCode.TIMEOUT
    assert result["data"]["cleanup_confirmed"] is False


def test_nonzero_exit_is_reported(tmp_path, monkeypatch, non_root_user):
    monkeypatch.setattr(
        tools.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=2, stderr="command failed", stdout=""
        ),
    )

    result = invoke_terminal(tmp_path, "exit 2")

    assert result["error"]["code"] == ErrorCode.COMMAND_FAILED
    assert result["data"]["exit_code"] == 2
    assert result["data"]["stderr"] == "command failed"

"""工具层的回归测试：只验证工具契约，不依赖真实 LLM 或 Docker。"""

import re
import shutil
import pytest
import subprocess
from types import SimpleNamespace

from tool_result import ErrorCode
import tools
from tools import (
    edit_file,
    get_outline_with_treesitter,
    read_file,
    run_terminal_command,
    search_in_file_fuzzy,
    search_workspace,
    write_to_file,
)


def test_read_file_reads_inclusive_line_range(tmp_path):
    target = tmp_path / "sample.txt"
    target.write_text("first\nsecond\nthird\n", encoding="utf-8")

    result = read_file.invoke(
        {
            "file_path": str(target),
            "project_dir": str(tmp_path),
            "start_line": 2,
            "end_line": 2,
        }
    )

    assert result["success"] is True
    assert result["data"]["content"] == "second\n"
    assert result["data"]["total_lines"] == 3


def test_read_file_returns_error_for_missing_file(tmp_path):
    result = read_file.invoke(
        {"file_path": str(tmp_path / "missing.txt"), "project_dir": str(tmp_path)}
    )

    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.FILE_NOT_FOUND


def test_write_to_file_creates_file_and_converts_escaped_newlines(tmp_path):
    target = tmp_path / "created.txt"

    result = write_to_file.invoke(
        {
            "file_path": str(target),
            "content": "first\\nsecond",
            "project_dir": str(tmp_path),
        }
    )

    assert result["success"] is True
    assert target.read_text(encoding="utf-8") == "first\nsecond"


def test_edit_file_replaces_one_unique_block(tmp_path):
    target = tmp_path / "sample.py"
    target.write_text("value = 1\n", encoding="utf-8")

    result = edit_file.invoke(
        {
            "file_path": str(target),
            "seach_block": "value = 1",
            "replace_block": "value = 2",
            "project_dir": str(tmp_path),
        }
    )

    assert result["data"]["replace_count"] == 1
    assert target.read_text(encoding="utf-8") == "value = 2\n"


def test_edit_file_does_not_modify_file_when_block_is_missing(tmp_path):
    original = "value = 1\n"
    target = tmp_path / "sample.py"
    target.write_text(original, encoding="utf-8")

    result = edit_file.invoke(
        {
            "file_path": str(target),
            "seach_block": "value = 2",
            "replace_block": "value = 3",
            "project_dir": str(tmp_path),
        }
    )

    assert result["error"]["code"] == ErrorCode.TEXT_NOT_FOUND
    assert target.read_text(encoding="utf-8") == original


def test_edit_file_does_not_modify_ambiguous_block(tmp_path):
    original = "value = 1\nvalue = 1\n"
    target = tmp_path / "sample.py"
    target.write_text(original, encoding="utf-8")

    result = edit_file.invoke(
        {
            "file_path": str(target),
            "seach_block": "value = 1",
            "replace_block": "value = 2",
            "project_dir": str(tmp_path),
        }
    )

    assert result["error"]["code"] == ErrorCode.AMBIGUOUS_MATCH
    assert target.read_text(encoding="utf-8") == original


def test_search_in_file_fuzzy_matches_case_insensitively(tmp_path):
    target = tmp_path / "sample.txt"
    target.write_text("alpha\nNeedle appears here\nomega\n", encoding="utf-8")

    result = search_in_file_fuzzy.invoke(
        {"file_path": str(target), "keywords": ["needle"], "project_dir": str(tmp_path)}
    )

    assert "Needle appears here" in result["data"]["content"]


@pytest.mark.skipif(shutil.which("rg") is None, reason="该用例需要安装 ripgrep")
def test_search_workspace_finds_keyword_and_line_number(tmp_path):
    target = tmp_path / "sample.py"
    target.write_text("first = 1\nimportant_marker = 2\nlast = 3\n", encoding="utf-8")

    result = search_workspace.invoke(
        {
            "search_dir": str(tmp_path),
            "keyword": "important_marker",
            "project_dir": str(tmp_path),
        }
    )

    assert result["success"] is True
    assert ":2:" in result["data"]["content"]


def test_get_outline_with_treesitter_extracts_python_definitions(tmp_path):
    target = tmp_path / "sample.py"
    target.write_text(
        "class Sample:\n    pass\n\ndef calculate_total(value):\n    return value\n",
        encoding="utf-8",
    )

    result = get_outline_with_treesitter.invoke(
        {"file_path": str(target), "project_dir": str(tmp_path)}
    )

    assert "Sample" in result["data"]["content"]
    assert "calculate_total" in result["data"]["content"]


def test_run_terminal_command_builds_docker_command_without_running_docker(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tools.os, "getuid", lambda: 501)
    monkeypatch.setattr(tools.os, "getgid", lambda: 20)

    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    result = run_terminal_command.invoke(
        {"command": "python -V", "project_dir": str(tmp_path)},
    )

    assert result["success"] is True
    assert captured["command"][0:2] == ["docker", "run"]
    assert f"{tmp_path.resolve()}:/workspace:rw" in captured["command"]
    assert captured["command"][-1] == "python -V"
    assert captured["kwargs"]["timeout"] == 60


def test_run_terminal_command_reports_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(tools.os, "getuid", lambda: 501)
    monkeypatch.setattr(tools.os, "getgid", lambda: 20)

    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=60)

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    result = run_terminal_command.invoke(
        {"command": "sleep 100", "project_dir": str(tmp_path)},
    )

    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.TIMEOUT

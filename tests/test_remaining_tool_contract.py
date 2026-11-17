import pytest
import subprocess
from types import SimpleNamespace

import tools
from tool_result import ErrorCode
from tools import (
    edit_file,
    get_outline_with_treesitter,
    run_terminal_command,
    search_in_file_fuzzy,
    search_workspace,
    write_to_file,
)


def test_write_file_returns_structured_success(tmp_path):
    target = tmp_path / "demo.txt"

    result = write_to_file.invoke(
        {
            "file_path": str(target),
            "content": "hello",
            "project_dir": str(tmp_path),
        }
    )

    assert result["success"] is True
    assert result["data"]["characters_written"] == 5
    assert result["data"]["overwritten"] is False
    assert target.read_text() == "hello"


def test_write_file_reports_missing_parent(tmp_path):
    result = write_to_file.invoke(
        {
            "file_path": str(tmp_path / "missing" / "demo.txt"),
            "content": "hello",
            "project_dir": str(tmp_path),
        }
    )

    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.FILE_NOT_FOUND


def test_edit_file_returns_replacement_count(tmp_path):
    target = tmp_path / "demo.py"
    target.write_text("value = 1\n", encoding="utf-8")

    result = edit_file.invoke(
        {
            "file_path": str(target),
            "seach_block": "value = 1",
            "replace_block": "value = 2",
            "project_dir": str(tmp_path),
        }
    )

    assert result["success"] is True
    assert result["data"]["replace_count"] == 1
    assert target.read_text() == "value = 2\n"


def test_edit_file_reports_text_not_found(tmp_path):
    target = tmp_path / "demo.py"
    target.write_text("value = 1\n", encoding="utf-8")

    result = edit_file.invoke(
        {
            "file_path": str(target),
            "seach_block": "missing",
            "replace_block": "new",
            "project_dir": str(tmp_path),
        }
    )

    assert result["error"]["code"] == ErrorCode.TEXT_NOT_FOUND


def test_edit_file_reports_ambiguous_match(tmp_path):
    target = tmp_path / "demo.py"
    target.write_text("x = 1\nx = 1\n", encoding="utf-8")

    result = edit_file.invoke(
        {
            "file_path": str(target),
            "seach_block": "x = 1",
            "replace_block": "x = 2",
            "project_dir": str(tmp_path),
        }
    )

    assert result["error"]["code"] == ErrorCode.AMBIGUOUS_MATCH
    assert target.read_text() == "x = 1\nx = 1\n"


def test_fuzzy_search_no_match_is_success(tmp_path):
    target = tmp_path / "demo.txt"
    target.write_text("hello", encoding="utf-8")

    result = search_in_file_fuzzy.invoke(
        {
            "file_path": str(target),
            "keywords": ["not_found"],
            "project_dir": str(tmp_path),
        }
    )

    assert result["success"] is True
    assert result["data"]["match_count"] == 0
    assert result["data"]["content"] == ""


def test_fuzzy_search_returns_match_count(tmp_path):
    target = tmp_path / "demo.txt"
    target.write_text("hello\nneedle\nworld\n", encoding="utf-8")

    result = search_in_file_fuzzy.invoke(
        {
            "file_path": str(target),
            "keywords": ["needle"],
            "project_dir": str(tmp_path),
        }
    )

    assert result["success"] is True
    assert result["data"]["match_count"] == 1
    assert "needle" in result["data"]["content"]


@pytest.mark.parametrize(
    "returncode, expected_success",
    [(0, True), (1, True), (2, False)],
)
def test_workspace_search_exit_codes(
    tmp_path, monkeypatch, returncode, expected_success
):
    def fake_run(command, **kwargs):
        return SimpleNamespace(
            returncode=returncode,
            stdout="demo.py:2:needle\n" if returncode == 0 else "",
            stderr="search error" if returncode == 2 else "",
        )

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    result = search_workspace.invoke(
        {
            "search_dir": str(tmp_path),
            "keyword": "needle",
            "project_dir": str(tmp_path),
        }
    )

    assert result["success"] is expected_success

    if returncode == 1:
        assert result["data"]["match_found"] is False
    elif returncode == 2:
        assert result["error"]["code"] == ErrorCode.TOOL_EXECUTION_ERROR


def test_outline_returns_parser_information(tmp_path):
    target = tmp_path / "demo.unknown"
    target.write_text(
        "def hello():\n    pass\n",
        encoding="utf-8",
    )

    result = get_outline_with_treesitter.invoke(
        {
            "file_path": str(target),
            "project_dir": str(tmp_path),
        }
    )

    assert result["success"] is True
    assert result["data"]["parser"] == "regex"
    assert result["data"]["definition_count"] >= 1
    assert "hello" in result["data"]["content"]


@pytest.fixture
def sandbox_user(monkeypatch):
    monkeypatch.setattr(tools.os, "getuid", lambda: 501)
    monkeypatch.setattr(tools.os, "getgid", lambda: 20)


def test_terminal_success_preserves_stdout(tmp_path, monkeypatch, sandbox_user):
    monkeypatch.setattr(
        tools.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="hello\n",
            stderr="",
        ),
    )

    result = run_terminal_command.invoke(
        {
            "command": "echo hello",
            "project_dir": str(tmp_path),
        }
    )

    assert result["success"] is True
    assert result["data"]["exit_code"] == 0
    assert result["data"]["stdout"] == "hello\n"


def test_terminal_failure_preserves_diagnostics(tmp_path, monkeypatch, sandbox_user):
    monkeypatch.setattr(
        tools.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=2,
            stdout="partial output",
            stderr="command failed",
        ),
    )

    result = run_terminal_command.invoke(
        {
            "command": "exit 2",
            "project_dir": str(tmp_path),
        }
    )

    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.COMMAND_FAILED
    assert result["data"]["exit_code"] == 2
    assert result["data"]["stderr"] == "command failed"


def test_terminal_timeout_reports_cleanup(tmp_path, monkeypatch, sandbox_user):
    def fake_run(args, **kwargs):
        if args[1] == "run":
            raise subprocess.TimeoutExpired(args, 60)
        return SimpleNamespace(
            returncode=0,
            stdout="removed",
            stderr="",
        )

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    result = run_terminal_command.invoke(
        {
            "command": "sleep 100",
            "project_dir": str(tmp_path),
        }
    )

    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.TIMEOUT
    assert result["data"]["cleanup_confirmed"] is True

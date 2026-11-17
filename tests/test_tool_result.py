"""第三步 A：工具契约和 LangGraph ToolMessage 的回归测试。"""

import json
import pytest
from typing import Any
from pydantic import ValidationError
from langchain_core.messages import AIMessage

from agent import tool_node
from tool_result import ErrorCode, ToolResult
from tools import read_file


def run_one_tool(tmp_path, tool_name, args, tools_map):
    call = {"name": tool_name, "args": args, "id": "call-1"}
    state: Any = {"messages": [AIMessage(content="", tool_calls=[call])]}
    config: Any = {
        "configurable": {
            "project_dir": str(tmp_path),
            "tools_map": tools_map,
        }
    }
    return tool_node(state, config)["messages"][0]


def test_tool_result_success_contract():
    result = ToolResult.ok({"content": "hello"}).model_dump(mode="json")
    assert result["version"] == "v1"
    assert result["success"] is True
    assert result["error"] is None


def test_tool_result_rejects_inconsistent_failure():
    with pytest.raises(ValidationError):
        ToolResult(success=False, error=None)


def test_read_file_returns_file_not_found(tmp_path):
    result = read_file.invoke(
        {"file_path": str(tmp_path / "missing.py"), "project_dir": str(tmp_path)}
    )
    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.FILE_NOT_FOUND


def test_read_file_rejects_invalid_line_range(tmp_path):
    result = read_file.invoke(
        {
            "file_path": str(tmp_path / "demo.py"),
            "project_dir": str(tmp_path),
            "start_line": 5,
            "end_line": 1,
        }
    )
    assert result["error"]["code"] == ErrorCode.INVALID_ARGUMENT


def test_tool_node_marks_structured_success(tmp_path):
    target = tmp_path / "demo.py"
    target.write_text("hello\n", encoding="utf-8")
    message = run_one_tool(
        tmp_path, "read_file", {"file_path": str(target)}, {"read_file": read_file}
    )
    payload = json.loads(message.content)
    assert message.status == "success"
    assert message.tool_call_id == "call-1"
    assert payload["data"]["content"] == "hello\n"


def test_tool_node_marks_permission_error(tmp_path):
    outside = tmp_path.parent / "outside.py"
    message = run_one_tool(
        tmp_path, "read_file", {"file_path": str(outside)}, {"read_file": read_file}
    )
    payload = json.loads(message.content)
    assert message.status == "error"
    assert payload["error"]["code"] == ErrorCode.PERMISSION_DENIED


def test_tool_node_truncation_keeps_json_valid(tmp_path):
    target = tmp_path / "large.py"
    target.write_text("x" * 3000, encoding="utf-8")
    message = run_one_tool(
        tmp_path, "read_file", {"file_path": str(target)}, {"read_file": read_file}
    )
    payload = json.loads(message.content)
    assert payload["success"] is True
    assert payload["data"]["truncated"] is True
    assert payload["data"]["content"].startswith("x" * 1000)


def test_tool_node_reports_unknown_tool(tmp_path):
    message = run_one_tool(tmp_path, "unknown_tool", {}, {"read_file": read_file})
    payload = json.loads(message.content)
    assert message.status == "error"
    assert payload["error"]["code"] == ErrorCode.TOOL_NOT_FOUND


def test_tool_node_remains_compatible_with_legacy_string_tool(tmp_path):
    class LegacyTool:
        def invoke(self, args, config=None):
            return "旧版工具结果"

    message = run_one_tool(tmp_path, "legacy", {}, {"legacy": LegacyTool()})
    assert message.content == "旧版工具结果"
    assert message.additional_kwargs["tool_contract"] == "legacy"

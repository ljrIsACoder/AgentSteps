"""第三步 C：错误恢复建议与连续失败调用拦截测试。"""

import json

import pytest
from typing import Any
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import AgentState, compress_node, tool_node
from recovery_policy import RecoveryAction, get_recovery_advice
from tool_result import ErrorCode, ToolResult


class FakeTool:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def invoke(self, args, config=None):
        self.calls.append(args)
        index = min(len(self.calls) - 1, len(self.outputs) - 1)
        return self.outputs[index]


def run_one(tool, tmp_path, args, last_failed_call=None, call_id="call-1"):
    state: AgentState = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "demo_tool", "args": args, "id": call_id}],
            )
        ],
        "step_count": 0,
        "plan": "",
    }
    if last_failed_call is not None:
        state["last_failed_call"] = last_failed_call
    config: Any = {
        "configurable": {
            "project_dir": str(tmp_path),
            "tools_map": {"demo_tool": tool},
        }
    }
    return tool_node(state, config)


def failure(code=ErrorCode.FILE_NOT_FOUND):
    return ToolResult.fail(code, "模拟失败").model_dump(mode="json")


def success():
    return ToolResult.ok({"content": "OK"}).model_dump(mode="json")


def test_every_error_code_has_a_recovery_policy():
    for code in ErrorCode:
        advice = get_recovery_advice(code)
        assert advice["action"] in {item.value for item in RecoveryAction}
        assert advice["hint"]
        assert advice["auto_retry"] is False


@pytest.mark.parametrize(
    ("code", "expected_action"),
    [
        (ErrorCode.FILE_NOT_FOUND, RecoveryAction.REVISE_ARGUMENTS),
        (ErrorCode.COMMAND_FAILED, RecoveryAction.INVESTIGATE),
        (ErrorCode.TOOL_UNAVAILABLE, RecoveryAction.ALTERNATIVE),
        (ErrorCode.PERMISSION_DENIED, RecoveryAction.STOP),
    ],
)
def test_recovery_action_mapping(code, expected_action):
    assert get_recovery_advice(code)["action"] == expected_action.value


def test_failed_tool_message_contains_recovery_advice(tmp_path):
    tool = FakeTool([failure(ErrorCode.TEXT_NOT_FOUND)])
    result = run_one(tool, tmp_path, {"path": "a.py"})
    message = result["messages"][0]
    payload = json.loads(message.content)

    assert message.status == "error"
    assert payload["error"]["code"] == "TEXT_NOT_FOUND"
    assert payload["recovery"]["action"] == "revise_arguments"
    assert result["last_failed_call"] is not None


def test_identical_failed_call_does_not_reexecute_tool(tmp_path):
    tool = FakeTool([failure()])
    first = run_one(tool, tmp_path, {"path": "a.py"}, call_id="call-1")
    second = run_one(
        tool,
        tmp_path,
        {"path": "a.py"},
        last_failed_call=first["last_failed_call"],
        call_id="call-2",
    )
    message = second["messages"][0]
    payload = json.loads(message.content)

    assert len(tool.calls) == 1
    assert message.tool_call_id == "call-2"
    assert message.status == "error"
    assert payload["error"]["code"] == "REPEATED_FAILED_CALL"
    assert payload["recovery"]["action"] == "stop"


def test_changed_arguments_allow_a_new_attempt(tmp_path):
    tool = FakeTool([failure(), success()])
    first = run_one(tool, tmp_path, {"path": "missing.py"})
    second = run_one(tool, tmp_path, {"path": "found.py"}, first["last_failed_call"])

    assert len(tool.calls) == 2
    assert second["messages"][0].status == "success"
    assert second["last_failed_call"] is None


def test_successful_calls_are_not_blocked(tmp_path):
    tool = FakeTool([success(), success()])
    first = run_one(tool, tmp_path, {"path": "a.py"})
    second = run_one(tool, tmp_path, {"path": "a.py"}, first["last_failed_call"])

    assert len(tool.calls) == 2
    assert second["last_failed_call"] is None
    assert "recovery" not in json.loads(second["messages"][0].content)


def test_unknown_tool_returns_alternative_advice(tmp_path):
    state: AgentState = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "unknown", "args": {}, "id": "call-x"}],
            )
        ],
        "step_count": 0,
        "plan": "",
    }
    config: Any = {
        "configurable": {
            "project_dir": str(tmp_path),
            "tools_map": {"demo_tool": FakeTool([success()])},
        }
    }

    result = tool_node(state, config)
    payload = json.loads(result["messages"][0].content)

    assert payload["error"]["code"] == "TOOL_NOT_FOUND"
    assert payload["recovery"]["action"] == "alternative"


def test_compress_node_preserves_error_status():
    old = ToolMessage(
        content="x" * 200,
        tool_call_id="old-call",
        name="demo_tool",
        id="old-message",
        status="error",
    )
    messages = [HumanMessage(content="任务"), old]
    messages.extend(AIMessage(content=f"后续{i}") for i in range(6))

    state: AgentState = {
        "messages": messages,
        "step_count": 0,
        "plan": "",
    }
    result = compress_node(
        state,
        {"configurable": {"llm": object()}},
    )

    assert result["messages"][0].status == "error"
    assert result["messages"][0].id == "old-message"

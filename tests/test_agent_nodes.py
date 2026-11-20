"""Agent 节点的单元测试：通过 Fake LLM 隔离外部模型调用。"""

import json
import pytest
from typing import Any
from types import SimpleNamespace
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import (
    compress_node,
    planner_node,
    should_continue,
    tool_node,
    worker_node,
)
from tool_result import ErrorCode


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def invoke(self, messages, config=None):
        self.calls.append({"messages": messages, "config": config})
        return self.response


class FakeTool:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def invoke(self, args, config=None):
        self.calls.append({"args": args, "config": config})
        if self.error:
            raise self.error
        return self.result


def test_planner_node_creates_plan_from_first_user_message():
    llm = FakeLLM(
        AIMessage(
            content="- [ ] 分析项目",
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )
    )
    state: Any = {
        "messages": [HumanMessage(content="分析当前项目")],
        "plan": "",
    }

    result = planner_node(state, {"configurable": {"llm": llm}})

    assert result["plan"] == "- [ ] 分析项目"
    assert result["llm_call_count"] == 1
    assert result["prompt_tokens"] == 10
    assert result["completion_tokens"] == 5
    assert result["total_tokens"] == 15
    assert "分析当前项目" in llm.calls[0]["messages"][0].content


def test_planner_node_skips_planning_when_plan_already_exists():
    llm = FakeLLM(AIMessage(content="不应被使用"))
    state: Any = {"messages": [HumanMessage(content="继续")], "plan": "已有计划"}

    result = planner_node(state, {"configurable": {"llm": llm}})

    assert result == {}
    assert llm.calls == []


def test_planner_node_requires_llm():
    state: Any = {"messages": [HumanMessage(content="分析项目")], "plan": ""}

    with pytest.raises(ValueError, match="缺少 llm 实例"):
        planner_node(state, {"configurable": {}})


def test_worker_node_builds_system_prompt_and_increments_step_count(tmp_path):
    response = AIMessage(content="继续分析")
    llm_with_tools = FakeLLM(response)
    tools_list = [SimpleNamespace(name="read_file", description="读取文件")]
    state: Any = {
        "messages": [HumanMessage(content="分析项目")],
        "plan": "- [ ] 读取入口文件",
        "step_count": 2,
    }
    config: Any = {
        "configurable": {
            "llm_with_tools": llm_with_tools,
            "project_dir": str(tmp_path),
            "tools_list": tools_list,
        }
    }

    result = worker_node(state, config)

    assert result["llm_call_count"] == 1
    assert result["messages"] == [response]
    assert result["step_count"] == 3
    system_prompt = llm_with_tools.calls[0]["messages"][0].content
    assert str(tmp_path) in system_prompt
    assert "read_file: 读取文件" in system_prompt
    assert "读取入口文件" in system_prompt
    assert result["token_usage_missing_count"] == 1
    assert "termination_reason" not in result


def test_worker_node_requires_tool_enabled_model():
    with pytest.raises(ValueError, match="缺少llm_with_tools"):
        worker_node(
            {
                "messages": [HumanMessage(content="分析")],
                "step_count": 0,
            },  # type: ignore[arg-type]
            {"configurable": {"project_dir": ".", "tools_list": []}},
        )


def test_tool_node_executes_requested_tool_and_returns_tool_message():
    fake_tool = FakeTool(result="文件内容")
    tool_call = {
        "name": "read_file",
        "args": {"file_path": "a.py", "project_dir": "/etc"},
        "id": "call-1",
    }
    state: Any = {"messages": [AIMessage(content="", tool_calls=[tool_call])]}
    config = {
        "configurable": {
            "tools_map": {"read_file": fake_tool},
            "project_dir": "/tmp/authorized-project",
        }
    }

    result = tool_node(state, config)  # type: ignore[arg-type]

    assert len(fake_tool.calls) == 1
    assert fake_tool.calls[0]["args"] == {
        "file_path": "a.py",
        "project_dir": "/tmp/authorized-project",
    }
    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], ToolMessage)
    assert result["messages"][0].content == "文件内容"
    assert result["messages"][0].tool_call_id == "call-1"
    assert result["tool_call_count"] == 1


def test_tool_node_converts_tool_exception_into_tool_result():
    fake_tool = FakeTool(error=RuntimeError("工具内部异常"))
    tool_call = {"name": "read_file", "args": {}, "id": "call-2"}
    state: Any = {"messages": [AIMessage(content="", tool_calls=[tool_call])]}
    config = {
        "configurable": {
            "tools_map": {"read_file": fake_tool},
            "project_dir": "/tmp/authorized-project",
        }
    }

    result = tool_node(state, config)  # type: ignore[arg-type]
    message = result["messages"][0]
    payload = json.loads(message.content)

    assert message.status == "error"
    assert message.tool_call_id == "call-2"
    assert payload["success"] is False
    assert payload["error"]["code"] == ErrorCode.TOOL_EXECUTION_ERROR
    assert result["tool_call_count"] == 1


def test_tool_node_requires_tools_map():
    state: Any = {"messages": [AIMessage(content="没有工具调用")]}

    with pytest.raises(ValueError, match="缺少tools_map"):
        tool_node(state, {"configurable": {}})


def test_should_continue_routes_tool_calls_before_step_limit():
    state: Any = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "read_file", "args": {}, "id": "call-1"}],
            )
        ],
        "step_count": 2,
    }

    assert should_continue(state) == "tool_node"


def test_should_continue_ends_without_tool_calls_or_after_step_limit():
    no_tool_state = {"messages": [AIMessage(content="完成")], "step_count": 1}
    at_limit_state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "read_file", "args": {}, "id": "call-1"}],
            )
        ],
        "termination_reason": "step_limit",
    }

    assert should_continue(no_tool_state) == "__end__"  # type: ignore[arg-type]
    assert should_continue(at_limit_state) == "__end__"  # type: ignore[arg-type]


def test_compress_node_recovers_older_large_tool_output():
    old_tool_message = ToolMessage(
        content="x" * 200,
        tool_call_id="call-1",
        name="read_file",
        id="tool-message-1",
    )
    messages = [
        HumanMessage(content="任务"),
        old_tool_message,
        *[AIMessage(content=f"后续消息 {index}") for index in range(6)],
    ]

    result = compress_node(
        {"messages": messages},  # type: ignore[arg-type]
        {"configurable": {"llm": FakeLLM(AIMessage(content="摘要"))}},
    )

    assert len(result["messages"]) == 1
    assert "历史数据已回收" in result["messages"][0].content
    assert result["messages"][0].id == "tool-message-1"


def test_compress_node_requires_llm():
    with pytest.raises(ValueError, match="缺少 llm 实例"):
        compress_node(
            {"messages": [HumanMessage(content="任务")]},  # type: ignore[arg-type]
            {"configurable": {}},
        )

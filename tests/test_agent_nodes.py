"""Agent 节点的单元测试：通过 Fake LLM 隔离外部模型调用。"""

import json
import pytest
from typing import Any
from types import SimpleNamespace
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END

from agent import (
    AgentPlan,
    PlanStep,
    compress_node,
    planner_node,
    should_continue,
    tool_node,
    worker_node,
    AgentState,
    update_plan,
    reject_mixed_tools,
    replanner_node,
    should_replan_after_plan_update,
    verify_plan_completion_node,
)
from tool_result import ErrorCode


class FakeStructuredLLM:
    def __init__(self, parent):
        self.parent = parent

    def invoke(self, messages, config=None):
        self.parent.structured_calls.append({"messages": messages, "config": config})

        return {
            "raw": self.parent.response,
            "parsed": self.parent.parsed,
            "parsing_error": self.parent.parsing_error,
        }


class FakeLLM:
    def __init__(self, response, parsed=None, parsing_error=None):
        self.response = response
        self.parsed = parsed
        self.parsing_error = parsing_error

        self.calls = []
        self.structured_calls = []

    def with_structured_output(self, schema, **kwargs):
        self.structured_output_options = {"schema": schema, **kwargs}

        return FakeStructuredLLM(self)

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
        ),
        parsed=AgentPlan(
            goal="分析当前项目",
            steps=[
                PlanStep(description="分析项目结构"),
                PlanStep(description="检查核心代码"),
            ],
        ),
    )
    state: Any = {
        "messages": [HumanMessage(content="分析当前项目")],
        "plan": "",
    }

    result = planner_node(state, {"configurable": {"llm": llm}})

    assert result["plan"] == {
        "goal": "分析当前项目",
        "steps": [
            {"id": "step-1", "description": "分析项目结构", "status": "pending"},
            {"id": "step-2", "description": "检查核心代码", "status": "pending"},
        ],
    }
    assert result["llm_call_count"] == 1
    assert result["prompt_tokens"] == 10
    assert result["completion_tokens"] == 5
    assert result["total_tokens"] == 15
    assert "分析当前项目" in llm.structured_calls[0]["messages"][0].content


def test_planner_node_skips_planning_when_plan_already_exists():
    llm = FakeLLM(AIMessage(content="不应被使用"))
    state: Any = {
        "messages": [HumanMessage(content="继续")],
        "plan": {
            "goal": "分析当前项目",
            "steps": [{"id": "step-1", "description": "拆解项目"}],
        },
    }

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
        "step_count": 2,
        "plan": {
            "goal": "分析项目",
            "steps": [
                {"id": "step-1", "description": "拆解项目"},
                {"id": "step-2", "description": "分析项目"},
            ],
        },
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
    assert "全局计划" in system_prompt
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

    assert should_continue(no_tool_state) == "verify_plan_completion_node"  # type: ignore[arg-type]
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


def test_planner_node_creates_structured_plan_from_first_user_message():
    llm = FakeLLM(
        AIMessage(
            content="结构化计划原始响应",
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        ),
        parsed=AgentPlan(
            goal="分析当前项目",
            steps=[
                PlanStep(description="分析项目结构"),
                PlanStep(description="检查核心代码"),
            ],
        ),
    )

    state: Any = {"messages": [HumanMessage(content="分析当前项目")], "plan": {}}

    result = planner_node(state, {"configurable": {"llm": llm}})

    assert result["plan"] == {
        "goal": "分析当前项目",
        "steps": [
            {"id": "step-1", "description": "分析项目结构", "status": "pending"},
            {"id": "step-2", "description": "检查核心代码", "status": "pending"},
        ],
    }

    assert result["llm_call_count"] == 1

    assert result["prompt_tokens"] == 10
    assert result["completion_tokens"] == 5
    assert result["total_tokens"] == 15

    assert "分析当前项目" in llm.structured_calls[0]["messages"][0].content

    assert llm.structured_output_options["schema"] is AgentPlan

    assert llm.structured_output_options["method"] == "function_calling"

    assert llm.structured_output_options["include_raw"] is True


def test_planner_node_records_structured_output_failure_and_stops():
    llm = FakeLLM(
        AIMessage(
            content="无法解析的响应",
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        ),
        parsed=None,
        parsing_error=ValueError("字段缺失"),
    )

    state: Any = {"messages": [HumanMessage(content="分析当前项目")], "plan": {}}

    result = planner_node(state, {"configurable": {"llm": llm}})

    assert result["termination_reason"] == "planning_error"

    assert "字段缺失" in result["planning_error"]

    assert result["llm_call_count"] == 1

    assert result["prompt_tokens"] == 10


def test_planner_node_replaces_legacy_markdown_plan():
    llm = FakeLLM(
        AIMessage(
            content="结构化计划原始响应",
        ),
        parsed=AgentPlan(goal="升级后的计划", steps=[PlanStep(description="重新规划")]),
    )

    state: Any = {
        "messages": [HumanMessage(content="继续")],
        "plan": "- [ ] 旧版 Markdown 计划",
    }

    result = planner_node(state, {"configurable": {"llm": llm}})

    assert result["plan"] == {
        "goal": "升级后的计划",
        "steps": [{"id": "step-1", "description": "重新规划", "status": "pending"}],
    }

    assert len(llm.structured_calls) == 1


def test_update_plan_changes_step_status():
    plan = {
        "goal": "分析项目",
        "steps": [{"id": "step-1", "description": "分析项目结构", "status": "pending"}],
    }

    state: Any = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "update_plan",
                        "args": {
                            "step_id": "step-1",
                            "status": "in_progress",
                        },
                        "id": "call-plan-1",
                    }
                ],
            )
        ],
        "plan": plan,
        "step_count": 0,
    }

    builder = StateGraph(AgentState)
    builder.add_node("plan_tool", ToolNode([update_plan]))
    builder.add_edge(START, "plan_tool")
    builder.add_edge("plan_tool", END)

    graph = builder.compile()

    result = graph.invoke(state)

    assert result["plan"]["steps"][0]["status"] == "in_progress"

    assert plan["steps"][0]["status"] == "pending"


def test_update_plan_rejects_unknown_step():
    state: Any = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "update_plan",
                        "args": {
                            "step_id": "step-999",
                            "status": "completed",
                        },
                        "id": "call-invalid",
                    }
                ],
            )
        ],
        "plan": {
            "goal": "分析项目",
            "steps": [
                {
                    "id": "step-1",
                    "description": "分析项目结构",
                    "status": "pending",
                }
            ],
        },
        "step_count": 0,
    }

    builder = StateGraph(AgentState)
    builder.add_node("plan_tool", ToolNode([update_plan]))
    builder.add_edge(START, "plan_tool")
    builder.add_edge("plan_tool", END)

    result = builder.compile().invoke(state)

    # 【验证1】不存在的任务没有改变原计划
    assert result["plan"]["steps"][0]["status"] == "pending"

    # 【验证2】返回错误 ToolMessage，而不是伪造成功
    assert result["messages"][-1].status == "error"
    assert "step-999" in result["messages"][-1].content


def test_reject_mixed_plan_and_business_tools():
    state: Any = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "update_plan",
                        "args": {
                            "step_id": "step-1",
                            "status": "completed",
                        },
                        "id": "call-1",
                    },
                    {
                        "name": "read_file",
                        "args": {"file_path": "a.py"},
                        "id": "call-2",
                    },
                ],
            )
        ],
    }

    assert should_continue(state) == "reject_mixed_tools"

    result = reject_mixed_tools(state)

    assert len(result["messages"]) == 2
    assert all(msg.status == "error" for msg in result["messages"])

    assert "plan" not in result


def test_update_plan_marks_failed_with_reason():
    plan = {
        "goal": "分析项目",
        "steps": [
            {
                "id": "step-1",
                "description": "读取配置文件",
                "status": "pending",
            }
        ],
    }

    state: Any = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "update_plan",
                        "args": {
                            "step_id": "step-1",
                            "status": "failed",
                            "reason": "目标文件不存在",
                        },
                        "id": "call-failed",
                    }
                ],
            )
        ],
        "plan": plan,
        "step_count": 0,
    }

    builder = StateGraph(AgentState)
    builder.add_node("plan_tool", ToolNode([update_plan]))
    builder.add_edge(START, "plan_tool")
    builder.add_edge("plan_tool", END)

    result = builder.compile().invoke(state)

    assert result["plan"]["steps"][0]["status"] == "failed"
    assert result["plan"]["steps"][0]["failure_reason"] == "目标文件不存在"

    assert result["messages"][-1].status == "success"


def test_replanner_node_preserves_completed_steps_and_creates_new_steps():
    llm = FakeLLM(
        AIMessage(
            content="重规划结果",
            usage_metadata={
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
            },
        ),
        parsed=AgentPlan(
            goal="新的目标",
            steps=[
                PlanStep(description="搜索替代配置文件"),
                PlanStep(description="分析替代配置文件"),
            ],
        ),
    )

    state: Any = {
        "messages": [
            HumanMessage(content="分析当前项目"),
            ToolMessage(
                content="步骤 step-2 已更新为 failed，失败原因：文件不存在",
                tool_call_id="call-failed",
                name="update_plan",
            ),
        ],
        "plan": {
            "goal": "分析当前项目",
            "steps": [
                {
                    "id": "step-1",
                    "description": "分析项目结构",
                    "status": "completed",
                },
                {
                    "id": "step-2",
                    "description": "读取配置文件",
                    "status": "failed",
                    "failure_reason": "文件不存在",
                },
                {
                    "id": "step-3",
                    "description": "分析项目依赖",
                    "status": "pending",
                },
            ],
        },
        "llm_call_count": 2,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "total_tokens": 150,
    }

    result = replanner_node(
        state,
        {"configurable": {"llm": llm}},
    )

    # 【验证1】原始目标保持不变
    assert result["plan"]["goal"] == "分析当前项目"

    steps = result["plan"]["steps"]

    # 【验证2】已完成步骤被保留
    assert steps[0]["id"] == "step-1"
    assert steps[0]["status"] == "completed"

    # 【验证3】失败步骤和原有待执行步骤被替换
    assert len(steps) == 3
    assert steps[1]["id"] == "step-4"
    assert steps[1]["description"] == "搜索替代配置文件"
    assert steps[1]["status"] == "pending"

    assert steps[2]["id"] == "step-5"
    assert steps[2]["description"] == "分析替代配置文件"

    # 【验证4】重规划使用了失败原因
    prompt = llm.structured_calls[0]["messages"][0].content
    assert "文件不存在" in prompt
    assert "分析当前项目" in prompt

    # 【验证5】Token 统计正常
    assert result["llm_call_count"] == 3
    assert result["prompt_tokens"] == 120
    assert result["completion_tokens"] == 60
    assert result["total_tokens"] == 180


def test_should_replan_after_plan_update():
    failed_state: Any = {
        "plan": {
            "steps": [
                {"id": "step-1", "status": "completed"},
                {"id": "step-2", "status": "failed"},
            ]
        }
    }

    normal_state: Any = {
        "plan": {
            "steps": [
                {"id": "step-1", "status": "completed"},
                {"id": "step-2", "status": "in_progress"},
            ]
        }
    }

    assert should_replan_after_plan_update(failed_state) == "replanner_node"

    assert should_replan_after_plan_update(normal_state) == "compress_node"


def test_verify_plan_completion_passes_when_all_steps_completed():
    state: Any = {
        "messages": [AIMessage(content="任务已完成")],
        "plan": {
            "goal": "分析项目",
            "steps": [
                {
                    "id": "step-1",
                    "description": "分析项目结构",
                    "status": "completed",
                }
            ],
        },
    }

    result = verify_plan_completion_node(state)

    assert result["completion_verified"] is True
    assert result["completion_feedback"] is None


def test_verify_plan_completion_returns_feedback_for_unfinished_steps():
    state: Any = {
        "messages": [AIMessage(content="任务已完成")],
        "plan": {
            "goal": "分析项目",
            "steps": [
                {
                    "id": "step-1",
                    "description": "分析项目结构",
                    "status": "completed",
                },
                {
                    "id": "step-2",
                    "description": "检查核心代码",
                    "status": "pending",
                },
            ],
        },
    }

    result = verify_plan_completion_node(state)

    assert result["completion_verified"] is False
    assert result["completion_retry_count"] == 1
    assert "step-2" in result["completion_feedback"]


def test_verify_plan_completion_stops_after_retry_limit():
    state: Any = {
        "messages": [AIMessage(content="任务已经完成", id="answer-1")],
        "plan": {
            "goal": "分析项目",
            "steps": [
                {
                    "id": "step-1",
                    "description": "分析项目结构",
                    "status": "pending",
                }
            ],
        },
        "completion_retry_count": 1,
    }

    result = verify_plan_completion_node(state)

    assert result["termination_reason"] == "incomplete_plan"
    assert result["completion_verified"] is False
    assert "未通过计划完成性检查" in result["messages"][0].content
    assert result["messages"][0].id == "answer-1"

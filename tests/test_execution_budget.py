import time
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END
from langgraph.graph.state import RunnableConfig

from agent import (
    AgentPlan,
    PlanStep,
    AgentState,
    compress_node,
    planner_node,
    should_continue,
    tool_node,
    worker_node,
    replanner_node,
)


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
        self.calls.append(
            {
                "messages": messages,
                "config": config,
            }
        )
        return self.response


class FakeTool:
    def __init__(self, error=None):
        self.calls = 0
        self.error = error

    def invoke(self, args, config=None):
        self.calls += 1

        if self.error:
            raise self.error

        return "工具执行成功"


def make_state(
    step_count=0,
    tool_call_count=0,
    tool_call_request_count=0,
    llm_call_count=0,
    prompt_tokens=0,
    completion_tokens=0,
    total_tokens=0,
    execution_deadline=None,
) -> AgentState:

    state: AgentState = {
        "messages": [HumanMessage(content="测试任务")],
        "step_count": step_count,
        "plan": {},
        "tool_call_count": tool_call_count,
        "tool_call_request_count": tool_call_request_count,
        "llm_call_count": llm_call_count,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "token_usage_missing_count": 0,
    }

    if execution_deadline is not None:
        state["execution_deadline"] = execution_deadline

    return state


def make_config(
    tmp_path,
    llm,
    max_steps=30,
    max_tool_calls=50,
    max_execution_seconds=600,
) -> RunnableConfig:

    return {
        "configurable": {
            "llm": llm,
            "llm_with_tools": llm,
            "project_dir": str(tmp_path),
            "tools_list": [
                SimpleNamespace(
                    name="demo_tool",
                    description="测试工具",
                )
            ],
            "max_steps": max_steps,
            "max_tool_calls": max_tool_calls,
            "max_execution_seconds": max_execution_seconds,
        }
    }


def make_ai_message(
    content="",
    prompt_tokens=10,
    completion_tokens=5,
    tool_calls=None,
    include_usage=True,
) -> AIMessage:

    kwargs = {
        "content": content,
        "tool_calls": tool_calls or [],
    }

    if include_usage:
        kwargs["usage_metadata"] = {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

    return AIMessage(**kwargs)


def test_worker_counts_tool_requests_without_execution(tmp_path):

    llm = FakeLLM(
        make_ai_message(
            tool_calls=[
                {
                    "name": "demo_tool",
                    "args": {},
                    "id": "call-1",
                }
            ]
        )
    )

    result = worker_node(
        make_state(),
        make_config(tmp_path, llm),
    )

    assert result["step_count"] == 1

    assert result["tool_call_request_count"] == 1

    assert result["tool_call_count"] == 0

    assert result["llm_call_count"] == 1

    assert "termination_reason" not in result


def test_tool_node_counts_actual_execution(tmp_path):

    tool = FakeTool()

    state = make_state(
        tool_call_request_count=1,
    )

    state["messages"] = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "demo_tool",
                    "args": {},
                    "id": "call-1",
                }
            ],
        )
    ]

    config: Any = {
        "configurable": {
            "tools_map": {"demo_tool": tool},
            "project_dir": str(tmp_path),
        }
    }

    result = tool_node(state, config)

    assert tool.calls == 1

    assert result["tool_call_count"] == 1


def test_tool_node_counts_failed_execution_attempt(tmp_path):

    tool = FakeTool(error=RuntimeError("工具异常"))

    state = make_state()

    state["messages"] = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "demo_tool",
                    "args": {},
                    "id": "call-1",
                }
            ],
        )
    ]

    config: Any = {
        "configurable": {
            "tools_map": {"demo_tool": tool},
            "project_dir": str(tmp_path),
        }
    }

    result = tool_node(state, config)

    assert tool.calls == 1

    assert result["tool_call_count"] == 1

    assert result["messages"][0].status == "error"


def test_step_budget_stops_tool_request(tmp_path):

    llm = FakeLLM(
        make_ai_message(
            tool_calls=[
                {
                    "name": "demo_tool",
                    "args": {},
                    "id": "call-1",
                }
            ]
        )
    )

    result = worker_node(
        make_state(step_count=29),
        make_config(
            tmp_path,
            llm,
            max_steps=30,
        ),
    )

    assert result["step_count"] == 30

    assert result["tool_call_request_count"] == 1

    assert result["tool_call_count"] == 0

    assert result["termination_reason"] == "step_limit"


def test_tool_call_budget_stops_excess_requests(tmp_path):

    llm = FakeLLM(
        make_ai_message(
            tool_calls=[
                {
                    "name": "demo_tool",
                    "args": {},
                    "id": "call-1",
                },
                {
                    "name": "demo_tool",
                    "args": {},
                    "id": "call-2",
                },
            ]
        )
    )

    result = worker_node(
        make_state(tool_call_request_count=2),
        make_config(
            tmp_path,
            llm,
            max_tool_calls=3,
        ),
    )

    assert result["tool_call_request_count"] == 4

    assert result["termination_reason"] == "tool_call_limit"

    assert result["tool_call_count"] == 0


def test_no_tool_call_can_finish_at_step_limit(tmp_path):

    llm = FakeLLM(make_ai_message("任务已经完成"))

    result = worker_node(
        make_state(step_count=29),
        make_config(
            tmp_path,
            llm,
            max_steps=30,
        ),
    )

    assert result["step_count"] == 30

    assert "termination_reason" not in result


def test_llm_and_token_metrics_are_not_hard_limits(tmp_path):

    llm = FakeLLM(make_ai_message("继续执行"))

    state = make_state(
        llm_call_count=100,
        prompt_tokens=800000,
        completion_tokens=200000,
        total_tokens=1000000,
    )

    result = worker_node(
        state,
        make_config(tmp_path, llm),
    )

    assert result["llm_call_count"] == 101

    assert result["total_tokens"] == 1000015

    assert "termination_reason" not in result

    assert len(llm.calls) == 1


def test_token_usage_missing_does_not_terminate_worker(tmp_path):

    llm = FakeLLM(
        make_ai_message(
            "任务完成",
            include_usage=False,
        )
    )

    result = worker_node(
        make_state(),
        make_config(tmp_path, llm),
    )

    assert result["llm_call_count"] == 1

    assert result["token_usage_missing_count"] == 1

    assert "termination_reason" not in result


def test_planner_counts_llm_calls_and_tokens(tmp_path):

    llm = FakeLLM(
        response=make_ai_message("- [ ] 分析项目"),
        parsed=AgentPlan(
            goal="分析项目",
            steps=[
                PlanStep(description="分析项目结构"),
                PlanStep(description="检查核心代码"),
            ],
        ),
    )

    result = planner_node(
        make_state(),
        make_config(tmp_path, llm),
    )

    assert result["plan"] == {
        "goal": "分析项目",
        "steps": [
            {"id": "step-1", "description": "分析项目结构", "status": "pending"},
            {"id": "step-2", "description": "检查核心代码", "status": "pending"},
        ],
    }

    assert result["llm_call_count"] == 1

    assert result["prompt_tokens"] == 10

    assert result["completion_tokens"] == 5

    assert result["total_tokens"] == 15

    assert "execution_deadline" in result


def test_compress_node_counts_summary_llm_call(tmp_path):

    llm = FakeLLM(make_ai_message("历史摘要"))

    state = make_state()

    state["messages"] = [
        HumanMessage(content="任务"),
        *[AIMessage(content=f"历史消息 {index}") for index in range(11)],
    ]

    result = compress_node(
        state,
        make_config(tmp_path, llm),
    )

    assert result["llm_call_count"] == 1

    assert result["prompt_tokens"] == 10

    assert result["completion_tokens"] == 5

    assert result["total_tokens"] == 15

    assert len(llm.calls) == 1


def test_compress_node_continues_when_token_usage_is_missing(tmp_path):

    llm = FakeLLM(
        make_ai_message(
            "历史摘要",
            include_usage=False,
        )
    )

    state = make_state()

    state["messages"] = [
        HumanMessage(content="任务"),
        *[AIMessage(content=f"历史消息 {index}") for index in range(11)],
    ]

    result = compress_node(
        state,
        make_config(tmp_path, llm),
    )

    assert result["llm_call_count"] == 1

    assert result["token_usage_missing_count"] == 1

    assert "termination_reason" not in result


def test_should_continue_stops_after_termination():

    state = make_state()

    state["termination_reason"] = "time_limit"

    assert should_continue(state) == END


def test_planner_stops_when_execution_deadline_is_exceeded(tmp_path):

    llm = FakeLLM(make_ai_message("不应该被调用"))

    state = make_state(
        execution_deadline=time.time() - 1,
    )

    result = planner_node(
        state,
        make_config(tmp_path, llm),
    )

    assert result["termination_reason"] == "time_limit"

    assert llm.calls == []


def test_worker_stops_when_execution_deadline_is_exceeded(tmp_path):

    llm = FakeLLM(make_ai_message("不应该被调用"))

    state = make_state(
        execution_deadline=time.time() - 1,
    )

    result = worker_node(
        state,
        make_config(tmp_path, llm),
    )

    assert result["termination_reason"] == "time_limit"

    assert llm.calls == []


def test_tool_stops_when_execution_deadline_is_exceeded(tmp_path):

    tool = FakeTool()

    state = make_state(
        execution_deadline=time.time() - 1,
    )

    state["messages"] = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "demo_tool",
                    "args": {},
                    "id": "call-1",
                }
            ],
        )
    ]

    config: Any = {
        "configurable": {
            "tools_map": {"demo_tool": tool},
            "project_dir": str(tmp_path),
        }
    }

    result = tool_node(state, config)

    assert result["termination_reason"] == "time_limit"

    assert tool.calls == 0

    assert result["tool_call_count"] == 0


def test_compress_stops_when_execution_deadline_is_exceeded(tmp_path):

    llm = FakeLLM(make_ai_message("不应该被调用"))

    state = make_state(
        execution_deadline=time.time() - 1,
    )

    state["messages"] = [
        HumanMessage(content="任务"),
        *[AIMessage(content=f"历史消息 {index}") for index in range(11)],
    ]

    result = compress_node(
        state,
        make_config(tmp_path, llm),
    )

    assert result["termination_reason"] == "time_limit"

    assert llm.calls == []


def test_replanner_stops_when_execution_deadline_is_exceeded(tmp_path):

    llm = FakeLLM(make_ai_message("不应该被调用"))

    state = make_state(
        execution_deadline=time.time() - 1,
    )

    state["plan"] = {
        "goal": "分析项目",
        "steps": [
            {
                "id": "step-1",
                "description": "读取配置文件",
                "status": "failed",
                "failure_reason": "文件不存在",
            }
        ],
    }

    result = replanner_node(
        state,
        make_config(tmp_path, llm),
    )

    assert result["termination_reason"] == "time_limit"

    assert llm.calls == []

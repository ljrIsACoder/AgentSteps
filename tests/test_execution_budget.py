from types import SimpleNamespace

from langgraph.graph import END
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import RunnableConfig

from agent import (
    AgentState,
    compress_node,
    planner_node,
    should_continue,
    worker_node,
)


class FakeLLM:
    def __init__(self, message):
        self.message = message
        self.last_messages = None
        self.calls = []

    def invoke(self, messages, config=None):
        self.last_messages = messages
        self.calls.append({"messages": messages, "config": config})
        return self.message


def make_state(
    step_count=0,
    tool_call_count=0,
    llm_call_count=0,
    prompt_tokens=0,
    completion_tokens=0,
    total_tokens=0,
) -> AgentState:
    return {
        "messages": [HumanMessage(content="测试任务")],
        "step_count": step_count,
        "plan": "",
        "tool_call_count": tool_call_count,
        "llm_call_count": llm_call_count,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def make_config(
    tmp_path,
    llm,
    max_steps=30,
    max_tool_calls=50,
    max_llm_calls=60,
    max_total_tokens=10000,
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
            "max_llm_calls": max_llm_calls,
            "max_total_tokens": max_total_tokens,
        }
    }


def make_ai_message(
    content="", prompt_tokens=10, completion_tokens=5, tool_calls=None
) -> AIMessage:
    return AIMessage(
        content=content,
        tool_calls=tool_calls or [],
        usage_metadata={
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    )


def test_tool_call_budget_increments(tmp_path):
    llm = FakeLLM(
        make_ai_message(
            content="",
            tool_calls=[
                {
                    "name": "demo_tool",
                    "args": {},
                    "id": "call-1",
                }
            ],
        )
    )

    result = worker_node(
        make_state(),
        make_config(tmp_path, llm),
    )

    assert result["step_count"] == 1
    assert result["tool_call_count"] == 0
    assert result["llm_call_count"] == 1
    assert "termination_reason" not in result


def test_step_budget_stops_tool_call(tmp_path):
    llm = FakeLLM(
        make_ai_message(
            content="",
            tool_calls=[
                {
                    "name": "demo_tool",
                    "args": {},
                    "id": "call-1",
                }
            ],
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
    assert result["tool_call_count"] == 0
    assert result["llm_call_count"] == 1
    assert result["termination_reason"] == "step_limit"


def test_tool_call_budget_stops_excess_calls(tmp_path):
    llm = FakeLLM(
        make_ai_message(
            content="",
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
            ],
        )
    )

    result = worker_node(
        make_state(tool_call_count=2),
        make_config(
            tmp_path,
            llm,
            max_tool_calls=3,
        ),
    )

    assert result["step_count"] == 1
    assert result["tool_call_count"] == 2
    assert result["llm_call_count"] == 1
    assert result["termination_reason"] == "tool_call_limit"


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
    assert result["llm_call_count"] == 1
    assert "termination_reason" not in result


def test_worker_stops_when_llm_budget_is_exhausted(tmp_path):
    llm = FakeLLM(make_ai_message("不应被调用"))

    result = worker_node(
        make_state(llm_call_count=1),
        make_config(
            tmp_path,
            llm,
            max_llm_calls=1,
        ),
    )

    assert result == {"termination_reason": "llm_call_limit"}
    assert llm.calls == []


def test_planner_counts_llm_calls(tmp_path):
    llm = FakeLLM(make_ai_message("- [ ] 分析项目"))

    result = planner_node(
        make_state(),
        make_config(tmp_path, llm),
    )

    assert result["plan"] == "- [ ] 分析项目"
    assert result["llm_call_count"] == 1
    assert len(llm.calls) == 1


def test_planner_stops_when_llm_budget_is_exhausted(tmp_path):
    llm = FakeLLM(make_ai_message("不应被调用"))

    result = planner_node(
        make_state(llm_call_count=1),
        make_config(
            tmp_path,
            llm,
            max_llm_calls=1,
        ),
    )

    assert result == {"termination_reason": "llm_call_limit"}
    assert llm.calls == []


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
    assert len(llm.calls) == 1
    assert result["prompt_tokens"] == 10
    assert result["completion_tokens"] == 5
    assert result["total_tokens"] == 15


def test_compress_node_skips_summary_when_budget_is_exhausted(tmp_path):
    llm = FakeLLM(make_ai_message("不应被调用"))

    state = make_state(llm_call_count=1)
    state["messages"] = [
        HumanMessage(content="任务"),
        *[AIMessage(content=f"历史消息 {index}") for index in range(11)],
    ]

    result = compress_node(
        state,
        make_config(
            tmp_path,
            llm,
            max_llm_calls=1,
        ),
    )

    assert result == {}
    assert llm.calls == []


def test_should_continue_stops_after_budget_termination():
    state = make_state()
    state["termination_reason"] = "llm_call_limit"

    assert should_continue(state) == END


def test_worker_records_token_usage(tmp_path):
    llm = FakeLLM(
        make_ai_message("任务已经完成", prompt_tokens=100, completion_tokens=50)
    )

    result = worker_node(make_state(), make_config(tmp_path, llm))

    assert result["prompt_tokens"] == 100
    assert result["completion_tokens"] == 50
    assert result["total_tokens"] == 150
    assert result["llm_call_count"] == 1


def test_worker_stops_when_token_budget_is_exhausted(tmp_path):
    llm = FakeLLM(make_ai_message("不应该被调用"))

    state = make_state(
        prompt_tokens=800,
        completion_tokens=200,
        total_tokens=1000,
    )

    result = worker_node(state, make_config(tmp_path, llm, max_total_tokens=1000))

    assert result == {"termination_reason": "token_limit"}
    assert llm.calls == []


def test_worker_stops_tool_calls_when_response_exceeds_token_budget(tmp_path):
    llm = FakeLLM(
        make_ai_message(
            content="",
            prompt_tokens=80,
            completion_tokens=30,
            tool_calls=[{"name": "demo_tool", "args": {}, "id": "call-1"}],
        )
    )

    state = make_state(prompt_tokens=60, completion_tokens=30, total_tokens=90)

    result = worker_node(state, make_config(tmp_path, llm, max_total_tokens=100))

    assert result["total_tokens"] == 200
    assert result["termination_reason"] == "token_limit"
    assert result["tool_call_count"] == 0


def test_planner_stops_when_token_usage_is_missing(tmp_path):
    llm = FakeLLM(AIMessage(content="分析计划"))

    result = planner_node(make_state(), make_config(tmp_path, llm))

    assert result["termination_reason"] == "token_usage_unavailable"
    assert result["llm_call_count"] == 1

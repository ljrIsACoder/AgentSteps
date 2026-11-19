"""LangGraph 集成测试：使用确定性的 Fake LLM，不访问真实模型服务。"""

from typing import Any
from langchain_core.messages import AIMessage, HumanMessage

from agent import build_graph


class FakeToolEnabledModel:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def invoke(self, messages, config=None):
        self.calls.append(messages)
        return self.response


class FakeChatModel:
    def __init__(self, plan, final_answer):
        self.plan = plan
        self.tool_enabled_model = FakeToolEnabledModel(final_answer)
        self.bound_tools = None

    def invoke(self, messages, config=None):
        return AIMessage(
            content=self.plan,
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self.tool_enabled_model


def test_graph_runs_planner_and_worker_to_completion(tmp_path):
    llm = FakeChatModel(
        plan="- [ ] 理解用户任务",
        final_answer=AIMessage(
            content="任务已完成",
            usage_metadata={
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
            },
        ),
    )
    graph = build_graph(llm=llm, project_dir=str(tmp_path), memory=None)
    initial_state: Any = {
        "messages": [HumanMessage(content="请分析当前项目")],
        "step_count": 0,
        "llm_call_count": 0,
        "plan": "",
    }

    result = graph.invoke(initial_state)

    assert result["plan"] == "- [ ] 理解用户任务"
    assert result["step_count"] == 1
    assert result["llm_call_count"] == 2
    assert result["prompt_tokens"] == 30
    assert result["completion_tokens"] == 15
    assert result["total_tokens"] == 45
    assert result["messages"][-1].content == "任务已完成"
    if llm.bound_tools:
        assert len(llm.bound_tools) == 7
    assert len(llm.tool_enabled_model.calls) == 1


def test_graph_stops_when_planner_uses_last_llm_call(tmp_path):
    llm = FakeChatModel(
        plan="- [ ] 理解用户任务",
        final_answer=AIMessage(content="不应执行"),
    )

    graph = build_graph(
        llm=llm,
        project_dir=str(tmp_path),
        memory=None,
        max_llm_calls=1,
    )

    initial_state: Any = {
        "messages": [HumanMessage(content="请分析当前项目")],
        "step_count": 0,
        "tool_call_count": 0,
        "llm_call_count": 0,
        "plan": "",
    }

    result = graph.invoke(initial_state)

    assert result["llm_call_count"] == 1
    assert result["termination_reason"] == "llm_call_limit"
    assert llm.tool_enabled_model.calls == []

"""LangGraph 集成测试：使用确定性的 Fake LLM，不访问真实模型服务。"""

import time
from typing import Any
from langchain_core.messages import AIMessage, HumanMessage

from agent import AgentPlan, PlanStep, build_graph


class FakeStructuredOutputModel:
    def __init__(self, parent):
        self.parent = parent

    def invoke(self, messages, config=None):
        raw = self.parent.invoke(messages, config=config)

        return {
            "raw": raw,
            "parsed": self.parent.plan,
            "parsing_error": None,
        }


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
        self.calls = []

    def with_structured_output(self, schema, **kwargs):
        self.structured_output_options = {
            "schema": schema,
            **kwargs,
        }

        return FakeStructuredOutputModel(self)

    def invoke(self, messages, config=None):
        self.calls.append(messages)
        return AIMessage(
            content="Planner structured response",
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self.tool_enabled_model


class FakeChatModelWithoutUsage(FakeChatModel):
    def invoke(self, messages, config=None):
        return AIMessage(content="Planner structured response")


def test_graph_continues_when_token_usage_is_missing(tmp_path):
    llm = FakeChatModelWithoutUsage(
        plan=AgentPlan(
            goal="- [ ] 理解用户任务",
            steps=[PlanStep(description="理解任务")],
        ),
        final_answer=AIMessage(content="任务已完成"),
    )

    graph = build_graph(llm=llm, project_dir=str(tmp_path), memory=None)

    initial_state: Any = {
        "messages": [HumanMessage(content="请分析当前项目")],
        "step_count": 0,
        "tool_call_count": 0,
        "tool_call_request_count": 0,
        "llm_call_count": 0,
        "plan": "",
    }

    result = graph.invoke(initial_state)

    assert result["llm_call_count"] == 2
    assert result["token_usage_missing_count"] == 2
    assert result.get("termination_reason") is None
    assert result["messages"][-1].content == "任务已完成"


def test_graph_runs_planner_and_worker_to_completion(tmp_path):
    llm = FakeChatModel(
        plan=AgentPlan(
            goal="理解用户任务", steps=[PlanStep(description="理解用户任务")]
        ),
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

    assert result["plan"] == {
        "goal": "理解用户任务",
        "steps": [{"id": "step-1", "description": "理解用户任务"}],
    }
    assert result["step_count"] == 1
    assert result["llm_call_count"] == 2
    assert result["prompt_tokens"] == 30
    assert result["completion_tokens"] == 15
    assert result["total_tokens"] == 45
    assert result["messages"][-1].content == "任务已完成"
    if llm.bound_tools:
        assert len(llm.bound_tools) == 7
    assert len(llm.tool_enabled_model.calls) == 1


def test_graph_stops_when_execution_deadline_is_exceeded(tmp_path):
    llm = FakeChatModel(
        plan=AgentPlan(
            goal="- [ ] 理解用户任务", steps=[PlanStep(description="理解用户任务")]
        ),
        final_answer=AIMessage(content="不应该执行"),
    )

    graph = build_graph(llm=llm, project_dir=str(tmp_path), memory=None)

    initial_state: Any = {
        "messages": [HumanMessage(content="请分析当前项目")],
        "step_count": 0,
        "tool_call_count": 0,
        "llm_call_count": 0,
        "plan": "",
        "execution_deadline": time.time() - 1,
    }

    result = graph.invoke(initial_state)

    assert result["termination_reason"] == "time_limit"

    assert llm.calls == []

    assert llm.tool_enabled_model.calls == []


def test_graph_passes_structured_plan_to_worker(tmp_path):

    plan = AgentPlan(
        goal="分析当前项目",
        steps=[
            PlanStep(description="分析项目结构"),
            PlanStep(description="阅读核心代码"),
        ],
    )

    llm = FakeChatModel(
        plan=plan,
        final_answer=AIMessage(content="任务已完成"),
    )

    graph = build_graph(
        llm=llm,
        project_dir=str(tmp_path),
        memory=None,
    )

    initial_state: Any = {
        "messages": [HumanMessage(content="请分析当前项目")],
        "step_count": 0,
        "tool_call_count": 0,
        "tool_call_request_count": 0,
        "llm_call_count": 0,
        "plan": {},
    }

    result = graph.invoke(initial_state)

    assert result["plan"] == {
        "goal": "分析当前项目",
        "steps": [
            {
                "id": "step-1",
                "description": "分析项目结构",
            },
            {
                "id": "step-2",
                "description": "阅读核心代码",
            },
        ],
    }

    assert len(llm.tool_enabled_model.calls) == 1

    worker_messages = llm.tool_enabled_model.calls[0]

    system_prompt = worker_messages[0].content

    assert "结构化 JSON" in system_prompt

    assert "分析当前项目" in system_prompt

    assert "step-1" in system_prompt
    assert "step-2" in system_prompt

    assert "分析项目结构" in system_prompt
    assert "阅读核心代码" in system_prompt

    assert result["messages"][-1].content == "任务已完成"

"""LangGraph 集成测试：使用确定性的 Fake LLM，不访问真实模型服务。"""

import time
from typing import Any
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import AgentPlan, PlanStep, build_graph


class FakeStructuredOutputModel:
    def __init__(self, parent):
        self.parent = parent

    def invoke(self, messages, config=None):
        index = self.parent.structured_index
        self.parent.structured_index += 1

        raw = self.parent.invoke(messages, config=config)

        plan = self.parent.structured_plans[
            min(index, len(self.parent.structured_plans) - 1)
        ]

        return {
            "raw": raw,
            "parsed": plan,
            "parsing_error": None,
        }


class FakeToolEnabledModel:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def invoke(self, messages, config=None):
        self.calls.append(messages)

        if isinstance(self.response, list):
            index = len(self.calls) - 1
            return self.response[index]

        return self.response


class FakeChatModel:
    def __init__(self, plan, final_answer, replan_plan=None):
        self.plan = plan

        self.structured_plans = [plan]

        if replan_plan is not None:
            self.structured_plans.append(replan_plan)

        self.structured_index = 0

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
        "steps": [{"id": "step-1", "description": "理解用户任务", "status": "pending"}],
    }
    assert result["step_count"] == 1
    assert result["llm_call_count"] == 2
    assert result["prompt_tokens"] == 30
    assert result["completion_tokens"] == 15
    assert result["total_tokens"] == 45
    assert result["messages"][-1].content == "任务已完成"
    if llm.bound_tools:
        assert len(llm.bound_tools) == 8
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
            {"id": "step-1", "description": "分析项目结构", "status": "pending"},
            {"id": "step-2", "description": "阅读核心代码", "status": "pending"},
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


def test_graph_tracks_plan_step_progress(tmp_path):
    plan = AgentPlan(
        goal="分析项目结构",
        steps=[
            PlanStep(description="分析目录结构"),
        ],
    )

    # 【新增】模拟 Worker 连续三轮决策
    responses = [
        # 第一轮：开始执行步骤
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "update_plan",
                    "args": {
                        "step_id": "step-1",
                        "status": "in_progress",
                    },
                    "id": "call-progress-1",
                }
            ],
        ),
        # 第二轮：报告步骤完成
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "update_plan",
                    "args": {
                        "step_id": "step-1",
                        "status": "completed",
                    },
                    "id": "call-progress-2",
                }
            ],
        ),
        # 第三轮：生成最终答案
        AIMessage(content="项目结构分析完成"),
    ]

    llm = FakeChatModel(
        plan=plan,
        final_answer=responses,
    )

    graph = build_graph(
        llm=llm,
        project_dir=str(tmp_path),
        memory=None,
    )

    initial_state: Any = {
        "messages": [HumanMessage(content="分析当前项目结构")],
        "plan": {},
        "step_count": 0,
        "tool_call_count": 0,
        "tool_call_request_count": 0,
        "llm_call_count": 0,
    }

    result = graph.invoke(initial_state)

    # 【验证1】最后的计划状态为 completed
    assert result["plan"]["steps"][0]["status"] == "completed"

    # 【验证2】Worker 经历了三次决策
    assert len(llm.tool_enabled_model.calls) == 3

    # 【验证3】两次进度更新都产生了 ToolMessage
    progress_messages = [
        msg
        for msg in result["messages"]
        if isinstance(msg, ToolMessage) and msg.name == "update_plan"
    ]

    assert len(progress_messages) == 2
    assert all(msg.status == "success" for msg in progress_messages)

    # 【验证4】进度更新也属于模型发起的工具请求
    assert result["tool_call_request_count"] == 2

    # 【验证5】没有调用文件/终端业务工具
    assert result["tool_call_count"] == 0

    # 【验证6】最终答案正常返回
    assert result["messages"][-1].content == "项目结构分析完成"


def test_graph_replans_after_failed_plan_step(tmp_path):
    # 原始计划
    initial_plan = AgentPlan(
        goal="分析当前项目",
        steps=[
            PlanStep(description="分析项目结构"),
            PlanStep(description="读取项目配置文件"),
        ],
    )

    # Replanner 生成的新计划
    replan_plan = AgentPlan(
        goal="分析当前项目",
        steps=[
            PlanStep(description="搜索替代配置文件"),
            PlanStep(description="分析替代配置文件"),
        ],
    )

    # 模拟 Worker 的三轮决策
    responses = [
        # 第一轮：第一个步骤完成
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "update_plan",
                    "args": {
                        "step_id": "step-1",
                        "status": "completed",
                    },
                    "id": "call-complete",
                }
            ],
        ),
        # 第二轮：第二个步骤失败
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "update_plan",
                    "args": {
                        "step_id": "step-2",
                        "status": "failed",
                        "reason": "目标配置文件不存在",
                    },
                    "id": "call-failed",
                }
            ],
        ),
        # 第三轮：重规划完成后，Worker 给出最终答案
        AIMessage(content="项目分析完成"),
    ]

    llm = FakeChatModel(
        plan=initial_plan,
        replan_plan=replan_plan,
        final_answer=responses,
    )

    graph = build_graph(
        llm=llm,
        project_dir=str(tmp_path),
        memory=None,
    )

    initial_state: Any = {
        "messages": [HumanMessage(content="分析当前项目")],
        "plan": {},
        "step_count": 0,
        "tool_call_count": 0,
        "tool_call_request_count": 0,
        "llm_call_count": 0,
    }

    result = graph.invoke(initial_state)

    # 【验证1】已完成步骤保留
    steps = result["plan"]["steps"]

    assert steps[0]["id"] == "step-1"
    assert steps[0]["status"] == "completed"

    # 【验证2】失败步骤被替换
    assert steps[1]["id"] == "step-3"
    assert steps[1]["description"] == "搜索替代配置文件"

    assert steps[2]["id"] == "step-4"
    assert steps[2]["description"] == "分析替代配置文件"

    # 【验证3】Planner 和 Replanner 分别调用一次
    assert len(llm.calls) == 2

    # 【验证4】Replanner 获得了失败原因
    replan_prompt = llm.calls[1][0].content

    assert "目标配置文件不存在" in replan_prompt

    # 【验证5】Worker 一共进行了三轮决策
    assert len(llm.tool_enabled_model.calls) == 3

    # 【验证6】计划更新属于工具请求
    assert result["tool_call_request_count"] == 2

    # 【验证7】最终答案正常返回
    assert result["messages"][-1].content == "项目分析完成"

import os
import time
import json
import hashlib
import platform
from string import Template
from pydantic import BaseModel, Field
from typing import TypedDict, Annotated, Any, NotRequired, Literal

from langchain_core.messages import (
    BaseMessage,
    AIMessage,
    ToolMessage,
    SystemMessage,
    HumanMessage,
    RemoveMessage,
)
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

from langgraph.types import Command
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, ToolRuntime

from tools import (
    read_file,
    run_terminal_command,
    write_to_file,
    edit_file,
    search_in_file_fuzzy,
    search_workspace,
    get_outline_with_treesitter,
)
from tool_result import ToolResult, ErrorCode
from recovery_policy import get_recovery_advice
from prompt_template import (
    react_system_prompt_template,
    planner_prompt_template,
    replanner_prompt_template,
    plan_progress_prompt_template,
    history_summary_prompt_template,
    completion_feedback_prompt_template,
)

# 最多允许一次补充执行，防止无限循环
MAX_COMPLETION_RETRIES = 1


# 全局状态（State）的数据结构
# 所有的上下文、计数器和执行状态都集中在这里，节点只负责读取和更新这个状态
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int
    last_failed_call: NotRequired[str | None]
    termination_reason: NotRequired[str | None]

    # 调用次数统计
    tool_call_count: NotRequired[int]  # 工具实际执行次数
    tool_call_request_count: NotRequired[int]  # 模型发起的工具调用请求次数

    llm_call_count: NotRequired[int]  # 模型调用次数

    # Token 使用量统计
    prompt_tokens: NotRequired[int]
    completion_tokens: NotRequired[int]
    total_tokens: NotRequired[int]

    token_usage_missing_count: NotRequired[int]  # 无法获取Token用量的调用次数

    execution_deadline: NotRequired[float]

    plan: dict[str, Any]
    planning_error: NotRequired[str]

    # 计划完成性检查状态
    completion_retry_count: NotRequired[int]
    completion_feedback: NotRequired[str | None]
    completion_verified: NotRequired[bool]


class PlanStep(BaseModel):
    """单个计划步骤"""

    description: str = Field(min_length=1, description="当前子任务的具体描述")


class AgentPlan(BaseModel):
    """planner的结构化输出"""

    goal: str = Field(min_length=1, description="本次任务的总体目标")
    steps: list[PlanStep] = Field(min_length=1, description="按照执行顺序排列的子任务")


@tool
def update_plan(
    step_id: str,
    status: Literal["in_progress", "completed", "failed"],
    runtime: ToolRuntime,
    reason: str | None = None,
) -> Command:
    """
    更新现有计划中某个步骤的执行状态

    每次只更新一个步骤。
    只有实际开始执行时才能标记 in_progress:
    有充分执行依据时才能标记 completed：
    无法完成时标记 failed, 并提供原因。
    """

    # 通过LangGraph原生运行时读取State
    # runtime参数不会暴露在LLM的工具Schema中
    plan = runtime.state.get("plan", {})

    steps = plan.get("steps", []) if isinstance(plan, dict) else []

    # 复制现有步骤，避免直接修改输入State
    updated_steps = [dict(step) for step in steps]

    target = next((step for step in updated_steps if step["id"] == step_id), None)

    # 不允许更新不存在的计划步骤
    if target is None:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"更新失败：计划中不存在步骤{step_id}",
                        tool_call_id=runtime.tool_call_id,
                        name="update_plan",
                        status="error",
                    )
                ]
            }
        )

    if status == "failed" and not (reason and reason.strip()):
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="更新失败，将步骤标记为failed时必须提供reason",
                        tool_call_id=runtime.tool_call_id,
                        name="update_plan",
                        status="error",
                    )
                ]
            }
        )

    target["status"] = status

    if status == "failed" and reason:
        target["failure_reason"] = reason.strip()
    else:
        target.pop("failure_reason", None)

    message_content = f"步骤 {step_id} 已更新为 {status}"

    if status == "failed" and reason:
        message_content += f", 失败原因：{reason.strip()}"

    return Command(
        update={
            "plan": {
                **plan,
                "steps": updated_steps,
            },
            # 重点：工具调用必须有对应的 ToolMessage
            "messages": [
                ToolMessage(
                    content=message_content,
                    tool_call_id=runtime.tool_call_id,
                    name="update_plan",
                    status="success",
                )
            ],
        }
    )


def planner_node(state: AgentState, config: RunnableConfig) -> dict:
    """规划节点"""
    existing_plan = state.get("plan")

    if (isinstance(existing_plan, dict) and existing_plan) or state.get(
        "termination_reason"
    ):
        return {}

    deadline = _get_execution_deadline(state, config)

    if time.time() >= deadline:
        return {"execution_deadline": deadline, "termination_reason": "time_limit"}

    configurable = config.get("configurable", {})
    llm = configurable.get("llm")

    if not llm:
        raise ValueError("Config 字典中缺少 llm 实例，请检查 build_graph 的依赖注入")

    user_input = state["messages"][0].content
    prompt = Template(planner_prompt_template).substitute(user_input=user_input)

    structured_llm = llm.with_structured_output(
        AgentPlan, method="function_calling", include_raw=True
    )

    structured_result = structured_llm.invoke(
        [HumanMessage(content=prompt)], config=config
    )

    raw_msg = structured_result.get("raw")
    parsed_plan = structured_result.get("parsed")
    parsing_error = structured_result.get("parsing_error")

    if isinstance(raw_msg, AIMessage):
        usage_updates = _record_token_usage(state, raw_msg)
    else:
        usage_updates = {
            "llm_call_count": state.get("llm_call_count", 0) + 1,
            "token_usage_missing_count": state.get("token_usage_missing_count", 0) + 1,
        }

    try:
        if parsing_error is not None:
            raise ValueError(f"结构化输出解析失败：{parsing_error}")

        if parsed_plan is None:
            raise ValueError("模型没有返回有效的结构化计划")

        validated_plan = (
            parsed_plan
            if isinstance(parsed_plan, AgentPlan)
            else AgentPlan.model_validate(parsed_plan)
        )

    except Exception as e:
        return {
            "execution_deadline": deadline,
            "termination_reason": "planning_error",
            "planning_error": str(e),
            **usage_updates,
        }

    plan_data = validated_plan.model_dump(mode="json")

    plan_data["steps"] = [
        {"id": f"step-{index}", "status": "pending", **step}
        for index, step in enumerate(plan_data["steps"], start=1)
    ]

    result = {"plan": plan_data, "execution_deadline": deadline, **usage_updates}

    if time.time() >= deadline:
        result["termination_reason"] = "time_limit"
        return result

    return result


def replanner_node(state: AgentState, config: RunnableConfig) -> dict:
    """重新规划节点：根据执行反馈重新生成未完成部分的计划"""

    if state.get("termination_reason"):
        return {}

    deadline = _get_execution_deadline(state, config)

    if time.time() >= deadline:
        return {"execution_deadline": deadline, "termination_reason": "time_limit"}

    plan = state.get("plan", {})

    if not isinstance(plan, dict) or not plan:
        return {}

    existing_steps = [
        dict(step) for step in plan.get("steps", []) if isinstance(step, dict)
    ]

    failed_steps = [step for step in existing_steps if step.get("status") == "failed"]

    if not failed_steps:
        return {}

    completed_steps = [
        step for step in existing_steps if step.get("status") == "completed"
    ]

    configurable = config.get("configurable", {})
    llm = configurable.get("llm")

    if not llm:
        raise ValueError("Config 字典中缺少 llm 实例")

    user_task = str(state["messages"][0].content)

    recent_context = []

    for message in state.get("messages", [])[-8:]:
        content = str(getattr(message, "content", ""))

        if len(content) > 1200:
            content = content[:1200] + "\n...[截断]"

        recent_context.append(f"[{message.type}]: {content}")

    context_text = "\n".join(recent_context)

    prompt = Template(replanner_prompt_template).substitute(
        user_task=user_task,
        current_plan=json.dumps(plan, ensure_ascii=False, indent=2),
        failed_steps=json.dumps(failed_steps, ensure_ascii=False, indent=2),
        recent_context=context_text,
    )

    structured_llm = llm.with_structured_output(
        AgentPlan, method="function_calling", include_raw=True
    )

    structured_result = structured_llm.invoke(
        [HumanMessage(content=prompt)], config=config
    )

    raw_msg = (
        structured_result.get("raw") if isinstance(structured_result, dict) else None
    )

    parsed_plan = (
        structured_result.get("parsed") if isinstance(structured_result, dict) else None
    )

    parsing_error = (
        structured_result.get("parsing_error")
        if isinstance(structured_result, dict)
        else None
    )

    if isinstance(raw_msg, AIMessage):
        usage_updates = _record_token_usage(state, raw_msg)
    else:
        usage_updates = {
            "llm_call_count": state.get("llm_call_count", 0) + 1,
            "token_usage_missing_count": (
                state.get("token_usage_missing_count", 0) + 1
            ),
        }

    try:
        if not isinstance(structured_result, dict):
            raise ValueError("Replanner 返回结果不是预期的字典")

        if parsing_error is not None:
            raise ValueError(f"重规划结构化输出解析失败：{parsing_error}")

        if parsed_plan is None:
            raise ValueError("Replanner 没有返回有效计划")

        validated_plan = (
            parsed_plan
            if isinstance(parsed_plan, AgentPlan)
            else AgentPlan.model_validate(parsed_plan)
        )

    except Exception as exc:
        return {
            "execution_deadline": deadline,
            "termination_reason": "planning_error",
            "planning_error": str(exc),
            **usage_updates,
        }

    next_step_number = 1

    for step in existing_steps:
        step_id = step.get("id")

        if isinstance(step_id, str) and step_id.startswith("step-"):
            suffix = step_id[5:]

            if suffix.isdigit():
                next_step_number = max(next_step_number, int(suffix) + 1)

    new_steps = [
        {
            "id": f"step-{next_step_number + index}",
            "description": step.description,
            "status": "pending",
        }
        for index, step in enumerate(validated_plan.steps)
    ]

    updated_plan = {
        **plan,
        "goal": plan.get("goal") or validated_plan.goal,
        "steps": completed_steps + new_steps,
    }

    result = {"plan": updated_plan, "execution_deadline": deadline, **usage_updates}

    if time.time() >= deadline:
        result["termination_reason"] = "time_limit"

    return result


def _get_execution_deadline(state: AgentState, config: RunnableConfig) -> float:
    """获取任务截止时间，兼容尚未初始化 deadline 的旧 State"""

    deadline = state.get("execution_deadline")

    if deadline is not None:
        return float(deadline)

    configurable = config.get("configurable", {})
    max_execution_seconds = float(configurable.get("max_execution_seconds", 600))

    if max_execution_seconds <= 0:
        raise ValueError("Max_execution_seconds 必须大于 0")

    return time.time() + max_execution_seconds


def _get_execution_limits(config: RunnableConfig) -> tuple[int, int]:
    """读取并校验本次运行的执行预算"""
    configurable = config.get("configurable", {})

    max_steps = int(configurable.get("max_steps", 30))
    max_tool_calls = int(configurable.get("max_tool_calls", 50))

    if max_steps <= 0:
        raise ValueError("max_steps 必须大于 0")

    if max_tool_calls <= 0:
        raise ValueError("max_tool_calls 必须大于 0")

    return max_steps, max_tool_calls


def _extract_token_usage(ai_msg: AIMessage) -> tuple[int, int, int] | None:
    """从AIMessage中提取Token使用量"""
    usage = getattr(ai_msg, "usage_metadata", None) or {}

    response_metadata = getattr(ai_msg, "response_metadata", {}) or {}
    response_usage = response_metadata.get("token_usage", {})

    if not isinstance(usage, dict):
        usage = {}

    if not isinstance(response_usage, dict):
        response_usage = {}

    # 优先读取 LangChain 标准字段
    prompt_tokens = usage.get("input_tokens")
    completion_tokens = usage.get("output_tokens")
    total_tokens = usage.get("total_tokens")

    # 兼容 OpenAI 原始响应中的 token_usage
    if prompt_tokens is None:
        prompt_tokens = response_usage.get("prompt_tokens")

    if completion_tokens is None:
        completion_tokens = response_usage.get("completion_tokens")

    if total_tokens is None:
        total_tokens = response_usage.get("total_tokens")

    # 无法获取完整输入、输出统计时，明确标记数据缺失
    if prompt_tokens is None or completion_tokens is None:
        return None

    prompt_tokens = int(prompt_tokens)
    completion_tokens = int(completion_tokens)

    if total_tokens is None:
        total_tokens = prompt_tokens + completion_tokens
    else:
        total_tokens = int(total_tokens)

    return prompt_tokens, completion_tokens, total_tokens


def _record_token_usage(state: AgentState, ai_msg: AIMessage) -> dict[str, Any]:
    """累计本次模型调用的 Token 使用量"""
    updates: dict[str, str | int] = {
        "llm_call_count": state.get("llm_call_count", 0) + 1
    }

    usage = _extract_token_usage(ai_msg)

    if usage is None:
        updates["token_usage_missing_count"] = (
            state.get("token_usage_missing_count", 0) + 1
        )
        return updates

    prompt_tokens, completion_tokens, total_tokens = usage

    updates.update(
        {
            "prompt_tokens": state.get("prompt_tokens", 0) + prompt_tokens,
            "completion_tokens": state.get("completion_tokens", 0) + completion_tokens,
            "total_tokens": state.get("total_tokens", 0) + total_tokens,
        }
    )

    return updates


def worker_node(state: AgentState, config: RunnableConfig) -> dict:
    """执行节点：动态拼装 Prompt"""
    if state.get("termination_reason"):
        return {}

    deadline = _get_execution_deadline(state, config)

    if time.time() >= deadline:
        return {"execution_deadline": deadline, "termination_reason": "time_limit"}

    configurable = config.get("configurable", {})
    llm_with_tools = configurable.get("llm_with_tools")
    proj_dir = configurable.get("project_dir")
    tools_list = configurable.get("tools_list")

    max_steps, max_tool_calls = _get_execution_limits(config)

    if not llm_with_tools:
        raise ValueError("Config 字典中缺少llm_with_tools")

    if not proj_dir or not tools_list:
        raise ValueError("Config 字典中缺少 project_dir 或者 tools_list 配置")

    current_step = state.get("step_count", 0)
    current_tool_calls = state.get("tool_call_count", 0)
    current_tool_requests = state.get("tool_call_request_count", 0)

    sys_prompt = Template(react_system_prompt_template).substitute(
        operating_system=platform.system(),
        tool_list="\n".join([f"- {t.name}: {t.description}" for t in tools_list]),
        file_list=", ".join(os.listdir(proj_dir)) if os.listdir(proj_dir) else "空目录",
        project_directory=proj_dir,
    )

    plan = state.get("plan")
    if plan and isinstance(plan, dict):
        plan_text = json.dumps(state["plan"], ensure_ascii=False, indent=2)

        sys_prompt += Template(plan_progress_prompt_template).substitute(
            plan_text=plan_text
        )

    completion_feedback = state.get("completion_feedback")
    if completion_feedback:
        sys_prompt += Template(completion_feedback_prompt_template).substitute(
            feedback=completion_feedback
        )

    messages = [SystemMessage(content=sys_prompt)] + state["messages"]

    ai_msg = llm_with_tools.invoke(messages, config=config)

    usage_updates = _record_token_usage(state, ai_msg)

    next_step = current_step + 1
    requested_tool_calls = len(getattr(ai_msg, "tool_calls", []))

    next_tool_requests = current_tool_requests + requested_tool_calls

    result = {
        "messages": [ai_msg],
        "step_count": next_step,
        "tool_call_count": current_tool_calls,
        "tool_call_request_count": next_tool_requests,
        "execution_deadline": deadline,
        "completion_feedback": None,
        "completion_verified": False,
        **usage_updates,
    }

    if time.time() >= deadline:
        result["termination_reason"] = "time_limit"
        return result

    if requested_tool_calls and next_step >= max_steps:
        result["termination_reason"] = "step_limit"
        return result

    if next_tool_requests > max_tool_calls:
        result["termination_reason"] = "tool_call_limit"
        return result

    return result


def _to_tool_message(raw: Any, tool_name: str, tool_id: str) -> ToolMessage:
    """结构化结果使用标准契约；旧版字符串结果维持兼容。"""
    if isinstance(raw, dict) and raw.get("version") == "v1":
        result = ToolResult.model_validate(raw)
        payload = result.model_dump(mode="json")
        data = payload.get("data")

        if not result.success and result.error is not None:
            payload["recovery"] = get_recovery_advice(result.error.code)

        if isinstance(data, dict) and isinstance(data.get("content"), str):
            if len(data["content"]) > 2000:
                data["content"] = data["content"][:1000] + "\n...[截断]"
                data["truncated"] = True

        return ToolMessage(
            content=json.dumps(payload, ensure_ascii=False),
            tool_call_id=tool_id,
            name=tool_name,
            status="success" if result.success else "error",
        )

    legacy_content = str(raw)
    if len(legacy_content) > 2000:
        legacy_content = legacy_content[:1000] + "\n...[截断]"

    return ToolMessage(
        content=legacy_content,
        tool_call_id=tool_id,
        name=tool_name,
        additional_kwargs={"tool_contract": "legacy"},
    )


def _tool_call_fingerprint(name: str, args: dict[str, Any]) -> str:
    """生成稳定指纹，不包含tool_call_id"""
    serializable = json.dumps(
        {"name": name, "args": args},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serializable.encode("utf-8")).hexdigest()


def tool_node(state: AgentState, config: RunnableConfig) -> dict:
    """工具执行节点"""
    if state.get("termination_reason"):
        return {}

    deadline = _get_execution_deadline(state, config)

    configurable = config.get("configurable", {})
    tools_map = configurable.get("tools_map")
    project_dir = configurable.get("project_dir")

    last_msg = state["messages"][-1]
    tool_msgs = []
    last_failed_call = state.get("last_failed_call")
    current_tool_calls = state.get("tool_call_count", 0)

    termination_reason = None

    if not tools_map:
        raise ValueError("Config 字典中缺少tools_map")

    if not project_dir:
        raise ValueError("Config 字典中缺少project_dir")

    for tc in getattr(last_msg, "tool_calls", []):
        tool_name, tool_args, tool_id = tc["name"], tc["args"], tc["id"]

        fingerprint = _tool_call_fingerprint(tool_name, tool_args)

        if time.time() >= deadline:
            tool_msgs.append(
                ToolMessage(
                    content="Agent 执行时间预算已耗尽，工具未执行。",
                    tool_call_id=tool_id,
                    name=tool_name,
                    status="error",
                )
            )
            termination_reason = "time_limit"
            continue

        try:
            if fingerprint == last_failed_call:
                raw = ToolResult.fail(
                    ErrorCode.REPEATED_FAILED_CALL,
                    "相同工具和参数刚刚执行失败，已阻止重复执行",
                ).model_dump(mode="json")
            elif tool_name not in tools_map:
                raw = ToolResult.fail(
                    ErrorCode.TOOL_NOT_FOUND, f"未知工具：{tool_name}"
                ).model_dump(mode="json")
            else:
                current_tool_calls += 1
                trusted_tool_args = {**tool_args, "project_dir": project_dir}
                raw = tools_map[tool_name].invoke(trusted_tool_args, config=config)
            message = _to_tool_message(raw, tool_name, tool_id)
        except Exception as e:
            failure = ToolResult.fail(ErrorCode.TOOL_EXECUTION_ERROR, str(e))
            message = _to_tool_message(
                failure.model_dump(mode="json"), tool_name, tool_id
            )

        tool_msgs.append(message)

        if message.status == "error":
            last_failed_call = fingerprint
        else:
            last_failed_call = None

        if time.time() >= deadline:
            termination_reason = "time_limit"

    result = {
        "messages": tool_msgs,
        "last_failed_call": last_failed_call,
        "tool_call_count": current_tool_calls,
        "execution_deadline": deadline,
    }

    if termination_reason or time.time() >= deadline:
        result["termination_reason"] = "time_limit"

    return result


def compress_node(state: AgentState, config: RunnableConfig) -> dict:
    """记忆压缩节点： 结合工具内容回收与语义安全切片"""
    if state.get("termination_reason"):
        return {}

    deadline = _get_execution_deadline(state, config)
    if time.time() >= deadline:
        return {"execution_deadline": deadline, "termination_reason": "time_limit"}

    messages = state["messages"]
    configurable = config.get("configurable", {})
    llm = configurable.get("llm")

    if not llm:
        raise ValueError("Config 字典中缺少 llm 实例，请检查 build_graph 的依赖注入")

    updates = []
    # ==== 阶段一：工具大文本内容回收 ====
    protext_tail = max(0, len(messages) - 6)
    for i in range(1, protext_tail):
        msg = messages[i]
        if isinstance(msg, ToolMessage) and len(str(msg.content)) > 150:
            updates.append(
                ToolMessage(
                    content=f"[历史数据已回收。工具：{msg.name}]",
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                    id=msg.id,
                    status=msg.status,
                )
            )

    if len(messages) < 12:
        result: Any = {"execution_deadline": deadline}

        if updates:
            result["messages"] = updates

        return result

    # ==== 阶段二：历史记录截断与总结 ====
    split_index = len(messages) - 8

    # 寻找语义安全边界
    # 向上回溯，绝不能把刀砍在AI（带有tool_calls）和 Tool 的配对链条中间
    while split_index > 1:
        current_msg = messages[split_index]
        prev_msg = messages[split_index - 1]

        if isinstance(current_msg, ToolMessage):
            split_index -= 1
            continue

        if isinstance(prev_msg, AIMessage) and getattr(prev_msg, "tool_calls", None):
            split_index -= 1
            continue

        break

    if split_index <= 1:
        result: Any = {"execution_deadline": deadline}

        if updates:
            result["messages"] = updates

        return result

    history_to_compress = messages[1:split_index]
    if not history_to_compress:
        result: Any = {"execution_deadline": deadline}

        if updates:
            result["messages"] = updates

        return result

    history_text = "".join(
        [
            f"[{m.type}]: "
            f"{'[历史数据已回收。工具：' + (m.name or '未知工具') + ']' if isinstance(m, ToolMessage) and len(str(m.content)) > 150 else m.content}\n"
            for m in history_to_compress
        ]
    )

    if time.time() >= deadline:
        result = {
            "execution_deadline": deadline,
            "termination_reason": "time_limit",
        }
        if updates:
            result["messages"] = updates

        return result

    summary_prompt = Template(history_summary_prompt_template).substitute(
        history_text=history_text
    )
    ai_msg = llm.invoke([HumanMessage(content=summary_prompt)], config=config)

    usage_updates = _record_token_usage(state, ai_msg)

    delete_msgs = [RemoveMessage(id=m.id) for m in history_to_compress if m.id]
    summary_msg = AIMessage(content=f"📋 历史摘要:\n{ai_msg.content}")

    result = {
        "messages": updates + delete_msgs + [summary_msg],
        "execution_deadline": deadline,
        **usage_updates,
    }

    if time.time() >= deadline:
        result["termination_reason"] = "time_limit"

    return result


# 拒绝不符合本轮执行约定的混合工具调用
def reject_mixed_tools(state: AgentState) -> dict:
    raw = ToolResult.fail(
        ErrorCode.INVALID_ARGUMENT, "update_plan 必须单独调用，不能与其他工具同时调用"
    ).model_dump(mode="json")

    last_message = state["messages"][-1]

    if not isinstance(last_message, AIMessage):
        raise TypeError("reject_mixed_tools expects the last message to be AIMessage")

    tool_messages = []

    for tc in last_message.tool_calls:
        tool_id = tc.get("id")

        if not isinstance(tool_id, str) or not tool_id.strip():
            raise ValueError(
                "工具调用缺少有效的 tool_call_id，无法生成对应的 ToolMessage"
            )

        tool_messages.append(_to_tool_message(raw, tc["name"], tool_id))

    return {"messages": tool_messages}


def verify_plan_completion_node(state: AgentState) -> dict:
    """
    计划完成性检查节点

    检查所有计划步骤是否已经完成
    如果仍有未完成步骤，则反馈给 Worker
    最多允许一次补充执行
    """

    if state.get("termination_reason"):
        return {}

    plan = state.get("plan", {})
    steps = plan.get("steps", []) if isinstance(plan, dict) else []

    # 【检查1】找出所有未完成的步骤
    # 只有 completed 才算真正通过计划完成性检查
    unfinished_steps = [
        step
        for step in steps
        if not isinstance(step, dict) or step.get("status") != "completed"
    ]

    # 【检查2】所有步骤均已完成，允许结束
    if not unfinished_steps:
        return {"completion_verified": True, "completion_feedback": None}

    # 整理未完成步骤，提供给 Worker
    unfinished_text = "\n".join(
        (
            f"- {step.get('id', 'unknown')}: "
            f"{step.get('description', '未命名步骤')} "
            f"(当前状态：{step.get('status', 'unknown')})"
        )
        if isinstance(step, dict)
        else f"- 无效计划步骤: {step!r}"
        for step in unfinished_steps
    )

    retry_count = state.get("completion_retry_count", 0)

    # 【检查3】第一次检查失败，要求 Worker 补充执行
    if retry_count < MAX_COMPLETION_RETRIES:
        feedback = (
            "计划完成性检查未通过，不能直接向用户报告任务已经完成。\n"
            f"尚未完成的步骤：\n{unfinished_text}\n"
            "请继续执行尚未完成的步骤。"
            "如果确实无法完成，请调用 update_plan 标记 failed 并提供原因。"
        )

        return {
            "completion_retry_count": retry_count + 1,
            "completion_verified": False,
            "completion_feedback": feedback,
        }

    # 【检查4】补充执行后仍然没有完成，不再无限循环
    last_message = state["messages"][-1]

    previous_content = (
        str(last_message.content).strip() if isinstance(last_message, AIMessage) else ""
    )

    warning = (
        "⚠️ 任务未通过计划完成性检查，以下步骤尚未标记为 completed：\n"
        f"{unfinished_text}\n"
        "系统已停止自动执行，当前结果不能视为完整完成。"
    )

    final_content = f"{previous_content}\n\n{warning}" if previous_content else warning

    # 使用相同 message id时， add_messages 会替换原消息
    # 避免重复保留一条未经验证的最终答复

    if isinstance(last_message, AIMessage) and last_message.id:
        final_message = AIMessage(content=final_content, id=last_message.id)
    else:
        final_message = AIMessage(content=final_content)

    return {
        "messages": [final_message],
        "completion_verified": False,
        "completion_feedback": None,
        "termination_reason": "incomplete_plan",
    }


def route_after_completion_check(state: AgentState) -> str:
    """根据计划完成性检查结果决定下一步"""

    if state.get("termination_reason") or state.get("completion_verified"):
        return END

    return "worker_node"


def should_continue(state: AgentState) -> str:
    if state.get("termination_reason"):
        return END

    tool_calls = getattr(state["messages"][-1], "tool_calls", [])

    if not tool_calls:
        return "verify_plan_completion_node"

    has_plan_update = any(call["name"] == "update_plan" for call in tool_calls)

    if has_plan_update:
        if len(tool_calls) != 1:
            return "reject_mixed_tools"

        return "plan_tool_node"

    return "tool_node"


def should_replan_after_plan_update(state: AgentState) -> str:
    """判断计划更新后是否需要触发重规划"""

    if state.get("termination_reason"):
        return END

    plan = state.get("plan", {})
    steps = plan.get("steps", []) if isinstance(plan, dict) else []

    has_failed_step = any(step.get("status") == "failed" for step in steps)

    if has_failed_step:
        return "replanner_node"

    return "compress_node"


def build_graph(
    llm,
    project_dir,
    memory,
    *,
    max_steps=30,
    max_tool_calls=50,
    max_execution_seconds=600,
):
    """对外暴露的工厂函数，用于组装并返回编译好的可执行图"""

    if max_steps <= 0:
        raise ValueError("max_steps 必须大于 0")

    if max_tool_calls <= 0:
        raise ValueError("max_tool_calls 必须大于 0")

    if max_execution_seconds <= 0:
        raise ValueError("max_execution_seconds 必须大于 0")

    business_tools = [
        read_file,
        write_to_file,
        edit_file,
        get_outline_with_treesitter,
        search_in_file_fuzzy,
        run_terminal_command,
        search_workspace,
    ]

    tools_list = [*business_tools, update_plan]

    llm_with_tools = llm.bind_tools(tools_list)
    tools_map = {t.name: t for t in business_tools}

    configurable = {
        "llm": llm,
        "llm_with_tools": llm_with_tools,
        "tools_list": tools_list,
        "tools_map": tools_map,
        "project_dir": project_dir,
        "max_steps": max_steps,
        "max_tool_calls": max_tool_calls,
        "max_execution_seconds": max_execution_seconds,
    }

    workflow = StateGraph(AgentState)

    workflow.add_node("planner_node", planner_node)
    workflow.add_node("worker_node", worker_node)
    workflow.add_node("tool_node", tool_node)
    workflow.add_node("compress_node", compress_node)
    workflow.add_node("plan_tool_node", ToolNode([update_plan]))
    workflow.add_node("reject_mixed_tools", reject_mixed_tools)
    workflow.add_node("replanner_node", replanner_node)
    workflow.add_node("verify_plan_completion_node", verify_plan_completion_node)

    workflow.add_edge(START, "planner_node")
    workflow.add_edge("planner_node", "worker_node")
    workflow.add_conditional_edges(
        "worker_node",
        should_continue,
        {
            "tool_node": "tool_node",
            "plan_tool_node": "plan_tool_node",
            "reject_mixed_tools": "reject_mixed_tools",
            "verify_plan_completion_node": "verify_plan_completion_node",
            END: END,
        },
    )
    workflow.add_conditional_edges(
        "verify_plan_completion_node",
        route_after_completion_check,
        {
            "worker_node": "worker_node",
            END: END,
        },
    )
    workflow.add_edge("tool_node", "compress_node")
    workflow.add_edge("compress_node", "worker_node")

    workflow.add_conditional_edges(
        "plan_tool_node",
        should_replan_after_plan_update,
        {
            "replanner_node": "replanner_node",
            "compress_node": "compress_node",
            END: END,
        },
    )
    workflow.add_edge("replanner_node", "compress_node")

    workflow.add_edge("reject_mixed_tools", "compress_node")

    # 普通执行路径：worker -> tool -> compress
    # 重规划路径：worker -> plan_tool -> replanner -> compress
    # 重规划路径比普通路径多经过一个节点
    recursion_limit = max_steps * 4 + 10

    return workflow.compile(
        checkpointer=memory, interrupt_before=["tool_node"]
    ).with_config({"configurable": configurable, "recursion_limit": recursion_limit})

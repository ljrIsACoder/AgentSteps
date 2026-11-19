import os
import json
import hashlib
import platform
from string import Template
from typing import TypedDict, Annotated, Any, NotRequired

from langgraph.graph import StateGraph, START, END
from langchain_core.messages import (
    BaseMessage,
    AIMessage,
    ToolMessage,
    SystemMessage,
    HumanMessage,
    RemoveMessage,
)
from langgraph.graph.message import add_messages
from langchain_core.runnables import RunnableConfig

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
from prompt_template import react_system_prompt_template


# 全局状态（State）的数据结构
# 所有的上下文、计数器和执行状态都集中在这里，节点只负责读取和更新这个状态
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    plan: str
    last_failed_call: NotRequired[str | None]
    termination_reason: NotRequired[str | None]

    # 调用次数统计
    step_count: int  # worker 决策次数
    tool_call_count: NotRequired[int]  # 工具调用次数
    llm_call_count: NotRequired[int]  # 模型调用次数

    # Token 使用量统计
    prompt_tokens: NotRequired[int]
    completion_tokens: NotRequired[int]
    total_tokens: NotRequired[int]


def planner_node(state: AgentState, config: RunnableConfig) -> dict:
    """规划节点"""
    if state.get("plan") or state.get("termination_reason"):
        return {}

    configurable = config.get("configurable", {})
    llm = configurable.get("llm")

    if not llm:
        raise ValueError("Config 字典中缺少 llm 实例，请检查 build_graph 的依赖注入")

    _, _, max_llm_calls, max_total_tokens = _get_execution_limits(config)

    current_llm_calls = state.get("llm_call_count", 0)
    current_total_token = state.get("total", 0)

    if current_llm_calls >= max_llm_calls:
        return {"termination_reason": "llm_call_limit"}

    if current_total_token >= max_total_tokens:
        return {"termination_reason": "token_limit"}

    user_input = state["messages"][0].content
    prompt = f"作为架构师，请用 Markdown CheckList 拆解任务。任务：{user_input}"

    ai_msg = llm.invoke([HumanMessage(content=prompt)], config=config)

    usage_updates = _record_token_usage(state, ai_msg)

    result = {"plan": ai_msg.content, **usage_updates}

    if result.get("termination_reason"):
        return result

    if result["total_tokens"] >= max_total_tokens:
        result["termination_reason"] = "token_limit"

    return result


def _get_execution_limits(config: RunnableConfig) -> tuple[int, int, int, int]:
    """读取并校验本次运行的执行预算"""
    configurable = config.get("configurable", {})

    max_steps = int(configurable.get("max_steps", 30))
    max_tool_calls = int(configurable.get("max_tool_calls", 50))
    max_llm_calls = int(configurable.get("max_llm_calls", 60))
    max_total_tokens = int(configurable.get("max_total_tokens", 60))

    if max_steps <= 0:
        raise ValueError("max_steps 必须大于 0")

    if max_tool_calls <= 0:
        raise ValueError("max_tool_calls 必须大于 0")

    if max_llm_calls <= 0:
        raise ValueError("max_llm_calls 必须大于 0")

    if max_total_tokens <= 0:
        raise ValueError("max_total_tokens 必须大于 0")

    return max_steps, max_tool_calls, max_llm_calls, max_total_tokens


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
        updates["termination_reason"] = "token_usage_unavailable"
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

    configurable = config.get("configurable", {})
    llm_with_tools = configurable.get("llm_with_tools")
    proj_dir = configurable.get("project_dir")
    tools_list = configurable.get("tools_list")

    max_steps, max_tool_calls, max_llm_calls, max_total_tokens = _get_execution_limits(
        config
    )

    if not llm_with_tools:
        raise ValueError("Config 字典中缺少llm_with_tools")

    if not proj_dir or not tools_list:
        raise ValueError("Config 字典中缺少 project_dir 或者 tools_list 配置")

    current_step = state.get("step_count", 0)
    current_tool_calls = state.get("tool_call_count", 0)
    current_llm_calls = state.get("llm_call_count", 0)
    current_total_tokens = state.get("total_tokens", 0)

    if current_llm_calls >= max_llm_calls:
        return {"termination_reason": "llm_call_limit"}

    if current_total_tokens >= max_total_tokens:
        return {"termination_reason": "token_limit"}

    sys_prompt = Template(react_system_prompt_template).substitute(
        operating_system=platform.system(),
        tool_list="\n".join([f"- {t.name}: {t.description}" for t in tools_list]),
        file_list=", ".join(os.listdir(proj_dir)) if os.listdir(proj_dir) else "空目录",
        project_directory=proj_dir,
    )

    if state.get("plan"):
        sys_prompt += f"\n\n📋 全局计划：\n{state['plan']}\n请在 <thought> 中声明进度。"

    messages = [SystemMessage(content=sys_prompt)] + state["messages"]

    ai_msg = llm_with_tools.invoke(messages, config=config)

    usage_updates = _record_token_usage(state, ai_msg)

    next_step = current_step + 1
    # next_llm_calls = current_llm_calls + 1
    requested_tool_calls = len(getattr(ai_msg, "tool_calls", []))

    result = {
        "messages": [ai_msg],
        "step_count": next_step,
        "tool_call_count": current_tool_calls,
        **usage_updates,
    }

    if result.get("termination_reason"):
        return result

    if requested_tool_calls and result["total_tokens"] >= max_total_tokens:
        result["termination_reason"] = "token_limit"
        return result

    if requested_tool_calls and next_step >= max_steps:
        result["termination_reason"] = "step_limit"
        return result

    if current_tool_calls + requested_tool_calls > max_tool_calls:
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
    configurable = config.get("configurable", {})
    tools_map = configurable.get("tools_map")
    project_dir = configurable.get("project_dir")

    last_msg = state["messages"][-1]
    tool_msgs = []
    last_failed_call = state.get("last_failed_call")

    if not tools_map:
        raise ValueError("Config 字典中缺少tools_map")

    if not project_dir:
        raise ValueError("Config 字典中缺少project_dir")

    for tc in getattr(last_msg, "tool_calls", []):
        tool_name, tool_args, tool_id = tc["name"], tc["args"], tc["id"]

        fingerprint = _tool_call_fingerprint(tool_name, tool_args)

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

    return {"messages": tool_msgs, "last_failed_call": last_failed_call}


def compress_node(state: AgentState, config: RunnableConfig) -> dict:
    """记忆压缩节点： 结合工具内容回收与语义安全切片"""
    messages = state["messages"]
    configurable = config.get("configurable", {})
    llm = configurable.get("llm")

    if not llm:
        raise ValueError("Config 字典中缺少 llm 实例，请检查 build_graph 的依赖注入")

    current_llm_calls = state.get("llm_call_count", 0)
    current_total_tokens = state.get("total_tokens", 0)

    _, _, max_llm_calls, max_total_tokens = _get_execution_limits(config)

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
        return {"messages": updates} if updates else {}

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
        return {"messages": updates} if updates else {}

    history_to_compress = messages[1:split_index]
    if not history_to_compress:
        return {"messages": updates} if updates else {}

    history_text = "".join([f"[{m.type}]: {m.content}\n" for m in history_to_compress])

    if current_total_tokens >= max_total_tokens:
        return (
            {"messages": updates, "termination_reason": "token_limit"}
            if updates
            else {"termination_reason": "token_limit"}
        )

    if current_llm_calls >= max_llm_calls:
        return {"messages": updates} if updates else {}

    ai_msg = llm.invoke(
        [HumanMessage(content=f"提炼核心结论：\n{history_text}")], config=config
    )

    usage_updates = _record_token_usage(state, ai_msg)

    delete_msgs = [RemoveMessage(id=m.id) for m in history_to_compress if m.id]
    summary_msg = AIMessage(content=f"📋 历史摘要:\n{ai_msg.content}")

    result = {"messages": updates + delete_msgs + [summary_msg], **usage_updates}

    if result.get("termination_reason"):
        return result

    if result["total_tokens"] >= max_total_tokens:
        result["termination_reason"] = "token_limit"

    return result


def should_continue(state: AgentState) -> str:
    if state.get("termination_reason"):
        return END

    if getattr(state["messages"][-1], "tool_calls", None):
        return "tool_node"

    return END


def build_graph(
    llm,
    project_dir,
    memory,
    *,
    max_steps=30,
    max_tool_calls=50,
    max_llm_calls=60,
    max_total_tokens=1000000,
):
    """对外暴露的工厂函数，用于组装并返回编译好的可执行图"""

    if max_steps <= 0:
        raise ValueError("max_steps 必须大于 0")

    if max_tool_calls <= 0:
        raise ValueError("max_tool_calls 必须大于 0")

    if max_llm_calls <= 0:
        raise ValueError("max_llm_calls 必须大于 0")

    if max_total_tokens <= 0:
        raise ValueError("max_total_tokens 必须大于 0")

    tools_list = [
        read_file,
        write_to_file,
        edit_file,
        get_outline_with_treesitter,
        search_in_file_fuzzy,
        run_terminal_command,
        search_workspace,
    ]
    llm_with_tools = llm.bind_tools(tools_list)
    tools_map = {t.name: t for t in tools_list}

    configurable = {
        "llm": llm,
        "llm_with_tools": llm_with_tools,
        "tools_list": tools_list,
        "tools_map": tools_map,
        "project_dir": project_dir,
        "max_steps": max_steps,
        "max_tool_calls": max_tool_calls,
        "max_llm_calls": max_llm_calls,
        "max_total_tokens": max_total_tokens,
    }

    workflow = StateGraph(AgentState)

    workflow.add_node("planner_node", planner_node)
    workflow.add_node("worker_node", worker_node)
    workflow.add_node("tool_node", tool_node)
    workflow.add_node("compress_node", compress_node)

    workflow.add_edge(START, "planner_node")
    workflow.add_edge("planner_node", "worker_node")
    workflow.add_conditional_edges(
        "worker_node", should_continue, {"tool_node": "tool_node", END: END}
    )
    workflow.add_edge("tool_node", "compress_node")
    workflow.add_edge("compress_node", "worker_node")

    return workflow.compile(
        checkpointer=memory, interrupt_before=["tool_node"]
    ).with_config(configurable=configurable)

import os
import time
import json
import uuid
from dotenv import load_dotenv

from langchain_core.messages import ToolMessage
from langchain_core.messages import HumanMessage
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.runnables import RunnableConfig
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agent import build_graph
from llm import get_chat_model
from security import resolve_allowed_project_dir

load_dotenv()


def _resolve_server_project_dir(requested_dir: str) -> str:
    """将客户端请求限制在服务端显示配置的工作区根目录内。"""
    allowed_root = os.getenv("AGENT_WORKSPACE_ROOT")

    if not allowed_root:
        raise ValueError("服务端未配置AGENT_WORKSPACE_ROOT")

    return str(resolve_allowed_project_dir(requested_dir, allowed_root))


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.websocket("/ws/agent")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()

    try:
        while True:
            data = await ws.receive_text()

            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                await ws.send_text(
                    json.dumps({"type": "error", "data": {"message": "无效的JSON格式"}})
                )
                continue

            raw_task = payload.get("task", "")
            requested_project_dir = payload.get("project_dir", "").strip()
            thread_id = payload.get("thread_id", str(uuid.uuid4()))

            if not isinstance(raw_task, str):
                await ws.send_json(
                    {"type": "error", "data": {"message": "task 必须是字符串"}}
                )
                continue

            task = raw_task.strip()

            if (
                not isinstance(requested_project_dir, str)
                or not requested_project_dir.strip()
            ):
                await ws.send_json(
                    {
                        "type": "error",
                        "data": {"message": "project_dir必须是非空字符串"},
                    }
                )
                continue

            try:
                project_dir = _resolve_server_project_dir(requested_project_dir.strip())
            except (OSError, RuntimeError, ValueError) as e:
                await ws.send_json(
                    {
                        "type": "error",
                        "data": {"message": f"项目目录未获取授权或不可用：{e}"},
                    }
                )
                continue

            await ws.send_json(
                {"type": "system", "data": {"message": f"🔗 挂载目录: {project_dir}"}}
            )

            llm = get_chat_model()
            async with AsyncSqliteSaver.from_conn_string("checkpoints.db") as memory:
                app_graph = build_graph(llm, project_dir, memory)

                base_configurable = (app_graph.config or {}).get("configurable", {})
                merged_configurable = {**base_configurable, "thread_id": thread_id}
                run_config: RunnableConfig = {
                    "configurable": merged_configurable,
                    "recursion_limit": merged_configurable.get("recursion_limit", 100),
                }

                current_input = (
                    {
                        "messages": [HumanMessage(content=task)],
                        "execution_deadline": (
                            time.time()
                            + float(
                                merged_configurable.get("max_execution_seconds", 600)
                            )
                        ),
                    }
                    if task
                    else None
                )

                try:
                    while True:
                        async for event in app_graph.astream_events(
                            current_input,  # type: ignore
                            config=run_config,
                            version="v2",
                        ):
                            kind = event["event"]
                            if kind == "on_chat_model_stream":
                                chunk = event["data"].get("chunk")
                                if chunk and chunk.content:
                                    await ws.send_json(
                                        {
                                            "type": "thought",
                                            "data": {"text": chunk.content},
                                        }
                                    )

                            elif kind == "on_tool_start":
                                await ws.send_json(
                                    {
                                        "type": "tool_call",
                                        "data": {
                                            "tool": event["name"],
                                            "args": event["data"].get("input"),
                                        },
                                    }
                                )

                            elif kind == "on_tool_end":
                                output = event["data"].get("output", "")
                                preview = (
                                    output
                                    if len(output) < 500
                                    else output[:500] + "\n...[截断]..."
                                )
                                await ws.send_json(
                                    {
                                        "type": "tool_result",
                                        "data": {
                                            "tool": event["name"],
                                            "result": preview,
                                        },
                                    }
                                )

                        state = await app_graph.aget_state(run_config)
                        if not state.next:
                            termination_reason = state.values.get("termination_reason")

                            if termination_reason:
                                reason_messages = {
                                    "step_limit": "Agent 执行步骤达到上限",
                                    "tool_call_limit": "Agent 工具调用达到上限",
                                    "time_limit": "Agent 执行时间达到上限",
                                }
                                final_answer = (
                                    f"⚠️ Agent 已停止："
                                    f"{reason_messages.get(termination_reason, termination_reason)}"
                                )
                            else:
                                final_answer = getattr(
                                    state.values["messages"][-1], "content", "无输出"
                                )
                            await ws.send_json(
                                {
                                    "type": "finish",
                                    # "data": {"answer": "✅ 任务执行完毕"},
                                    "data": {"answer": final_answer},
                                }
                            )
                            break

                        if "tool_node" in state.next:
                            last_msg = state.values["messages"][-1]
                            tool_calls = getattr(last_msg, "tool_calls", [])

                            dangerous_calls = [
                                tc
                                for tc in tool_calls
                                if tc["name"] == "run_terminal_command"
                            ]

                            if dangerous_calls:
                                await ws.send_json(
                                    {
                                        "type": "interrupt",
                                        "data": {
                                            "message": "系统检测到高危终端命令，等待管理员授权",
                                            "tool_calls": dangerous_calls,
                                        },
                                    }
                                )

                                auth_data_text = await ws.receive_text()
                                auth_data = json.loads(auth_data_text)
                                action = auth_data.get("action", "reject")

                                if action != "approve":
                                    await ws.send_json(
                                        {
                                            "type": "system",
                                            "data": {
                                                "message": "🚫 已拒绝执行，正在引导 AI 重新规划..."
                                            },
                                        }
                                    )

                                    mock_tool_msgs = []
                                    for tc in tool_calls:
                                        mock_tool_msgs.append(
                                            ToolMessage(
                                                content="执行失败：人类管理员拒绝了该终端命令。请考虑其他替代方案。",
                                                name=tc["name"],
                                                tool_call_id=tc["id"],
                                                id=str(uuid.uuid4()),
                                            )
                                        )

                                    await app_graph.aupdate_state(
                                        run_config,
                                        {"messages": mock_tool_msgs},
                                        as_node="tool_node",
                                    )

                                    current_input = None
                                    continue

                                await ws.send_json(
                                    {
                                        "type": "system",
                                        "data": {
                                            "message": "✅ 授权通过，正在执行命令..."
                                        },
                                    }
                                )

                            current_input = None
                except Exception as e:
                    await ws.send_json(
                        {"type": "error", "data": {"message": f"引擎异常: {str(e)}"}}
                    )

    except WebSocketDisconnect:
        print("💡 客户端已断开 WebSocket 连接")

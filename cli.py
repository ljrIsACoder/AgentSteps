import os
import time
import uuid
import click
import asyncio
from prompt_toolkit import prompt, PromptSession
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from llm import get_chat_model
from agent import build_graph, AgentState
from event_center import ConsoleCallbackHandler


async def run_agent(project_dir):
    llm = get_chat_model()
    console_hanlder = ConsoleCallbackHandler()

    session = PromptSession()

    async with AsyncSqliteSaver.from_conn_string("checkpoints.db") as memory:
        app_graph = build_graph(llm, project_dir, memory)

        base_configurable = (app_graph.config or {}).get("configurable", {})
        merged_configurable = {
            **base_configurable,
            "thread_id": "test_session_001",
        }

        run_config: RunnableConfig = {
            "configurable": merged_configurable,
            "callbacks": [console_hanlder],
        }

        task = await session.prompt_async("请输入任务：")
        enhanced_task = f"{task}\n\n[系统环境上下文：当前用户的绝对工作目录为 {project_dir}。你已被授权在此目录下执行任何合法的终端命令以满足用户需求，请直接调用工具，绝对不要向用户反问路径。]"

        initial_state: AgentState = {
            "messages": [HumanMessage(content=enhanced_task)],
            "step_count": 0,
            "tool_call_count": 0,
            "tool_call_request_count": 0,
            "llm_call_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "token_usage_missing_count": 0,
            "plan": {},
            "execution_deadline": (
                time.time()
                + float(merged_configurable.get("max_execution_seconds", 600))
            ),
        }

        await app_graph.ainvoke(
            initial_state,
            config=run_config,
        )

        state = await app_graph.aget_state(run_config)

        while state.next:
            last_msg = state.values["messages"][-1]
            tool_calls = getattr(last_msg, "tool_calls", [])

            is_dangerous = any(
                tc["name"] == "run_terminal_command" for tc in tool_calls
            )

            if is_dangerous:
                print("\n" + "=" * 50)
                print("⚠️ 警告：拦截到敏感的终端命令调用！")

                for tc in tool_calls:
                    if tc["name"] == "run_terminal_command":
                        print(f"🔧 计划执行: {tc['args']}")

                print("=" * 50)

                user_decision = await session.prompt_async(
                    "\n是否允许执行此命令？（Y/N）:"
                )

                if user_decision.lower() != "y":
                    print("🚫 已拒绝执行。正在伪造阻断信息返回给大脑...")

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

                    # 🔥 [重点修改 6]：update_state 替换为 aupdate_state
                    await app_graph.aupdate_state(
                        run_config, {"messages": mock_tool_msgs}, as_node="tool_node"
                    )

                    # 继续唤醒图引擎
                    await app_graph.ainvoke(None, config=run_config)
                    state = await app_graph.aget_state(run_config)
                    continue

            print("\n▶️ 引擎唤醒，放行工具执行...")
            await app_graph.ainvoke(None, config=run_config)

            # 再次获取状态，进入下一轮循环判断
            state = await app_graph.aget_state(run_config)

        final_state = await app_graph.aget_state(run_config)

        metrics = final_state.values

        # 输出资源统计
        print("\n📊 本次任务资源统计：")

        print(f"LLM 调用次数：{metrics.get('llm_call_count', 0)}")

        print(f"工具调用请求次数：{metrics.get('tool_call_request_count', 0)}")

        print(f"工具实际执行次数：{metrics.get('tool_call_count', 0)}")

        print(
            f"Token 使用量："
            f"输入 {metrics.get('prompt_tokens', 0)} / "
            f"输出 {metrics.get('completion_tokens', 0)} / "
            f"合计 {metrics.get('total_tokens', 0)}"
        )

        missing_count = metrics.get("token_usage_missing_count", 0)
        if missing_count:
            print(f"Token 用量缺失次数：{missing_count}")

        termination_reason = metrics.get("termination_reason")

        if termination_reason:
            reason_messages = {
                "step_limit": "Agent 执行步骤达到上限",
                "tool_call_limit": "Agent 工具调用达到上限",
                "time_limit": "Agent 执行时间达到上限",
                "planning_error": "Planner 结构化计划生成失败",
            }

            if termination_reason == "planning_error":
                print(f"规划错误详情：{metrics.get('planning_error', '未知错误')}")

            print(
                f"\n\n⚠️ Agent 已停止："
                f"{reason_messages.get(termination_reason, termination_reason)}"
            )
        else:
            final_answer = getattr(
                final_state.values["messages"][-1],
                "content",
                "无输出",
            )
            print(f"\n\n✅ Final Answer：{final_answer}")


@click.command()
@click.argument(
    "project_directory", type=click.Path(exists=False, file_okay=False, dir_okay=True)
)
def main(project_directory):
    project_dir = os.path.abspath(project_directory)
    if not os.path.exists(project_dir):
        should_create = prompt(f"目录 '{project_dir}' 不存在，是否创建？（Y/N): ")
        if should_create.lower() == "y":
            os.makedirs(project_dir)
            print(f"✅ 成功创建目录: {project_dir}")
        else:
            print("❌ 操作已取消，请提供一个存在的目录。")
            return

    asyncio.run(run_agent(project_dir))


if __name__ == "__main__":
    main()

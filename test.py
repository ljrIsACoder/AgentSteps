import os
import uuid
import click
from langchain_core.runnables import RunnableConfig
from prompt_toolkit import prompt
from langchain_core.messages import HumanMessage, ToolMessage

from llm import get_chat_model
from agent import build_graph, AgentState
from event_center import ConsoleCallbackHandler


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

    llm = get_chat_model()

    app_graph = build_graph(llm, project_dir)

    console_hanlder = ConsoleCallbackHandler()

    base_configurable = (app_graph.config or {}).get("configurable", {})

    merged_configurable = {**base_configurable, "thread_id": "test_session_001"}

    task = prompt("请输入任务：")

    initial_state: AgentState = {
        "messages": [HumanMessage(content=task)],
        "step_count": 0,
        "plan": "",
    }

    app_graph.invoke(
        initial_state,
        config={
            "configurable": merged_configurable,
            "callbacks": [console_hanlder],
        },
    )

    run_config: RunnableConfig = {
        "configurable": merged_configurable,
        "callbacks": [console_hanlder],
    }

    state = app_graph.get_state(run_config)

    while state.next:
        last_msg = state.values["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", [])

        is_dangerous = any(tc["name"] == "run_terminal_command" for tc in tool_calls)

        if is_dangerous:
            print("\n" + "=" * 50)
            print("⚠️ 警告：拦截到敏感的终端命令调用！")

            for tc in tool_calls:
                if tc["name"] == "run_terminal_command":
                    print(f"🔧 计划执行: {tc['args']}")

            print("=" * 50)

            user_decision = prompt("\n是否允许执行此命令？（Y/N）:")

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

                app_graph.update_state(
                    run_config, {"messages": mock_tool_msgs}, as_node="tool_node"
                )

                app_graph.invoke(None, config=run_config)
                state = app_graph.get_state(run_config)
                continue

        print("\n▶️ 引擎唤醒，放行工具执行...")
        app_graph.invoke(None, config=run_config)

        # 再次获取状态，进入下一轮循环判断
        state = app_graph.get_state(run_config)

    final_state = app_graph.get_state(run_config)
    final_answer = getattr(final_state.values["messages"][-1], "content", "无输出")

    print(f"\n\n✅ Final Answer：{final_answer}")


if __name__ == "__main__":
    main()

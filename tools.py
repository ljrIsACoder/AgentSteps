import os
import re
import uuid
import subprocess
from typing import Any, Annotated
from langchain_core.tools import InjectedToolArg, tool

from tree_sitter import Parser, Language, Query, QueryCursor

from lanuage_config import LANGUAGE_CONFIGS
from tool_result import ToolResult, ErrorCode
from security import resolve_project_path, resolve_project_root


def _resolve_tool_path(file_path: str, project_dir: str):
    """解析工具目标路径，并阻止访问授权项目目录之外的文件。"""
    return resolve_project_path(project_dir, file_path)


def _tool_ok(**data: Any) -> dict[str, Any]:
    """构建标准成功结果"""
    return ToolResult.ok(data).model_dump(mode="json")


def _tool_fail(
    code: ErrorCode,
    message: str,
    retryable: bool = False,
    *,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构建标准失败结果"""
    return ToolResult.fail(
        code=code, message=message, retryable=retryable, data=data
    ).model_dump(mode="json")


@tool
def read_file(
    file_path: str,
    project_dir: Annotated[str, InjectedToolArg],
    start_line: int = 1,
    end_line: int | None = None,
) -> dict[str, Any]:
    """读取文件的指定行数内容，如果不指定end_line，默认读取整个文件。如果文件过大，请尝试分段读取。"""
    if start_line < 1 or (end_line is not None and end_line < start_line):
        return ToolResult.fail(
            ErrorCode.INVALID_ARGUMENT, "start_line必须>=1,且end_line不得小于start_line"
        ).model_dump(mode="json")

    try:
        safe_path = _resolve_tool_path(file_path, project_dir)

        with safe_path.open("r", encoding="utf-8") as f:
            lines = f.readlines()

        if end_line is None:
            end_line = len(lines)

        start_idx = max(0, start_line - 1)
        end_idx = min(len(lines), end_line)

        result = ToolResult.ok(
            {
                "file_path": str(safe_path),
                "start_line": start_line,
                "end_line": end_idx,
                "total_lines": len(lines),
                "content": "".join(lines[start_idx:end_idx]),
            }
        )
        return result.model_dump(mode="json")
    except PermissionError as e:
        error = ToolResult.fail(ErrorCode.PERMISSION_DENIED, str(e))
    except FileNotFoundError as e:
        error = ToolResult.fail(ErrorCode.FILE_NOT_FOUND, str(e))
    except (ValueError, IsADirectoryError, NotADirectoryError) as e:
        error = ToolResult.fail(ErrorCode.INVALID_ARGUMENT, str(e))
    except (OSError, UnicodeError) as e:
        error = ToolResult.fail(ErrorCode.IO_ERROR, str(e))

    return error.model_dump(mode="json")


@tool
def write_to_file(
    file_path: str, content: str, project_dir: Annotated[str, InjectedToolArg]
) -> dict[str, Any]:
    """在授权项目目录内创建或覆盖文件。"""
    try:
        safe_path = _resolve_tool_path(file_path, project_dir)

        if safe_path.is_dir():
            return _tool_fail(
                ErrorCode.INVALID_ARGUMENT, "目标路径是目录，不能写入文件"
            )

        existed = safe_path.exists()
        text = content.replace("\\n", "\n")

        with safe_path.open("w", encoding="utf-8") as f:
            f.write(text)

        return _tool_ok(
            file_path=str(safe_path), characters_written=len(text), overwritten=existed
        )
    except PermissionError as e:
        return _tool_fail(ErrorCode.PERMISSION_DENIED, str(e))
    except FileNotFoundError as e:
        return _tool_fail(ErrorCode.FILE_NOT_FOUND, str(e))
    except (OSError, UnicodeError) as e:
        return _tool_fail(ErrorCode.IO_ERROR, str(e))
    except ValueError as e:
        return _tool_fail(ErrorCode.INVALID_ARGUMENT, str(e))


@tool
def edit_file(
    file_path: str,
    seach_block: str,
    replace_block: str,
    project_dir: Annotated[str, InjectedToolArg],
) -> dict[str, Any]:
    """
    通过精准的文本替换来修改现有文件（外壳手术式编辑）。
    当你只需要修改文件中的某几个函数或某几行代码时，必须使用此工具，绝对禁止使用write_to_file全量覆盖。
    """

    if not seach_block:
        return _tool_fail(ErrorCode.INVALID_ARGUMENT, "seach_block不能为空")

    try:
        safe_path = _resolve_tool_path(file_path, project_dir)
        if not safe_path.exists():
            return _tool_fail(
                ErrorCode.FILE_NOT_FOUND, f"错误：文件 {safe_path} 不存在。"
            )

        if not safe_path.is_file():
            return _tool_fail(
                ErrorCode.INVALID_ARGUMENT, f"错误：目标路径不是文件：{safe_path}"
            )

        with safe_path.open("r", encoding="utf-8") as f:
            content = f.read()

        # 统计出现次数，防止误替换多处相同代码
        occurrences = content.count(seach_block)
        if occurrences == 0:
            return _tool_fail(
                ErrorCode.TEXT_NOT_FOUND,
                "未找到完全匹配的代码片段，请重新读取文件后定位",
            )

        if occurrences > 1:
            return _tool_fail(
                ErrorCode.AMBIGUOUS_MATCH,
                f"目标代码出现{occurrences}次，请提供更多上下文",
            )

        # 执行替换
        new_content = content.replace(seach_block, replace_block)

        with safe_path.open("w", encoding="utf-8") as f:
            f.write(new_content)

        return _tool_ok(
            file_path=str(safe_path),
            replace_count=1,
            characters_before=len(content),
            characters_after=len(new_content),
        )

    except PermissionError as e:
        return _tool_fail(ErrorCode.PERMISSION_DENIED, str(e))
    except FileNotFoundError as e:
        return _tool_fail(ErrorCode.FILE_NOT_FOUND, str(e))
    except (OSError, UnicodeError) as e:
        return _tool_fail(ErrorCode.IO_ERROR, str(e))
    except ValueError as e:
        return _tool_fail(ErrorCode.INVALID_ARGUMENT, str(e))


def _process_node(
    node: Any,
    capture_name: str,
    ext: str,
    code_bytes: bytes,
    outline_items: list[tuple[int, str]],
):
    """辅助函数：处理单个 Tree-sitter 节点并将其添加到 outline_items"""
    line_num = node.start_point[0] + 1

    if ext == ".html":
        if capture_name == "tag":
            tag_text = code_bytes[node.start_byte : node.end_byte].decode("utf-8")
            parent = node.parent
            attr_info = ""
            if parent:
                for child in parent.children:
                    if child.type == "attribute":
                        attr_text = code_bytes[
                            child.start_byte : child.end_byte
                        ].decode("utf-8")
                        if "id=" in attr_text or "class=" in attr_text:
                            attr_info += f" {attr_text}"

            outline_str = f"行 {line_num}: 标签 <{tag_text}{attr_info}>"
            if not any(outline_str in item[1] for item in outline_items):
                outline_items.append((line_num, outline_str))
    elif ext == ".css":
        if capture_name == "selector":
            node_text = code_bytes[node.start_byte : node.end_byte].decode("utf-8")
            node_text = " ".join(node_text.split())
            outline_items.append((line_num, f"行 {line_num}: CSS选择器 {node_text}"))
    else:
        node_text = code_bytes[node.start_byte : node.end_byte].decode("utf-8")
        node_type = (
            "类"
            if "class" in capture_name
            else "接口"
            if "interface" in capture_name
            else "函数"
        )
        outline_items.append((line_num, f"行 {line_num}: {node_type} {node_text}"))


@tool
def get_outline_with_treesitter(
    file_path: str, project_dir: Annotated[str, InjectedToolArg]
) -> dict[str, Any]:
    """获取代码文件的大纲（提取类、函数、接口等定义），帮助快速了解文件全貌。使用工业级 Tree-sitter解析。"""
    try:
        safe_path = _resolve_tool_path(file_path, project_dir)
    except PermissionError as e:
        return _tool_fail(ErrorCode.PERMISSION_DENIED, str(e))

    if not safe_path.exists():
        return _tool_fail(ErrorCode.FILE_NOT_FOUND, "文件未找到")

    if not safe_path.is_file():
        return _tool_fail(ErrorCode.INVALID_ARGUMENT, f"{safe_path} 不是文件")

    file_path = str(safe_path)
    ext = os.path.splitext(file_path)[1].lower()

    if Parser and Language and Query and QueryCursor and ext in LANGUAGE_CONFIGS:
        try:
            language_config = LANGUAGE_CONFIGS[ext]
            raw_lang = language_config["language"]()
            # 兼容处理：有的新版本包直接返回 Language 对象，老版本返回 PyCapsule
            if isinstance(raw_lang, Language):
                lang = raw_lang
            else:
                # 如果是 PyCapsule，则需要用 Language 类显式包装一层
                lang = Language(raw_lang)

            query_str = language_config["query"]
            parser = Parser(lang)
            with open(file_path, "r", encoding="utf-8") as f:
                code_bytes = f.read().encode("utf-8")

            tree = parser.parse(code_bytes)

            query = Query(lang, query_str)

            cursor = QueryCursor(query)
            matches_or_captures = cursor.captures(tree.root_node)

            outline_items = []
            # 统一处理捕捉结果 (有些版本返回列表，有些返回字典)
            if hasattr(
                matches_or_captures, "items"
            ):  # 如果是 { "capture_name": [node1, node2] } 格式
                for capture_name, nodes in matches_or_captures.items():
                    for node in nodes:
                        _process_node(
                            node, capture_name, ext, code_bytes, outline_items
                        )
            else:
                # 如果是 [(node, "capture_name"), ...] 格式 (较新版本的默认行为)
                for item in matches_or_captures:
                    if len(item) == 2:
                        node, capture_name = item[0], item[1]
                        _process_node(
                            node, capture_name, ext, code_bytes, outline_items
                        )

            outline_items.sort(key=lambda x: x[0])

            if not outline_items:
                return _tool_ok(
                    file_path=safe_path,
                    parser="tree_sitter",
                    definition_count=0,
                    content="",
                    truncated=False,
                )

            result = f"--- {file_path} 文件大纲 （Tree-sitter 精确解析）---\n"
            result += "\n".join([item[1] for item in outline_items])

            truncated = len(result) > 2000
            return _tool_ok(
                file_path=safe_path,
                parser="tree_sitter",
                definition_count=len(outline_items),
                content=result[:2000] if truncated else result,
                truncated=truncated,
            )
        except PermissionError as exc:
            return _tool_fail(ErrorCode.PERMISSION_DENIED, str(exc))
        except ValueError as exc:
            return _tool_fail(ErrorCode.INVALID_ARGUMENT, str(exc))
        except OSError as exc:
            return _tool_fail(ErrorCode.IO_ERROR, str(exc))

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        outline = []
        pattern = re.compile(
            r"^\s*(?:export\s+|public\s+|private\s+|protected\s+|static\s+|async\s+)*"
            r"(?:class|def|function|interface|struct|enum)\s+[a-zA-Z0-9_]+"
            r"|^\s*(?:const|let|var)\s+[a-zA-Z0-9_]+\s*=\s*(?:async\s*)?(?:\([^)]*\)|[a-zA-Z0-9_]+)\s*=>"
        )

        for i, line in enumerate(lines):
            if pattern.search(line):
                outline.append(f"{i + 1}: {line.strip()}")

        if not outline:
            return _tool_ok(
                file_path=file_path,
                parser="regex",
                definition_count=0,
                content="",
                truncated=False,
            )
        result = f"--- {file_path} 文件大纲 (正则模式) ---\n" + "\n".join(outline)

        truncated = len(result) > 2000

        return _tool_ok(
            file_path=file_path,
            parser="regex",
            definition_count=len(outline),
            content=result[:2000] if truncated else result,
            truncated=truncated,
        )
    except PermissionError as exc:
        return _tool_fail(ErrorCode.PERMISSION_DENIED, str(exc))
    except FileNotFoundError as exc:
        return _tool_fail(ErrorCode.FILE_NOT_FOUND, str(exc))
    except (OSError, UnicodeError) as exc:
        return _tool_fail(ErrorCode.IO_ERROR, str(exc))
    except Exception as exc:
        return _tool_fail(ErrorCode.TOOL_EXECUTION_ERROR, str(exc))


@tool
def search_in_file_fuzzy(
    file_path: str, keywords: list[str], project_dir: Annotated[str, InjectedToolArg]
) -> dict[str, Any]:
    """
    在指定文件夹中搜索多个可能得关键词（传入列表）, 只要命中任意一个关键词就会返回该行及其上下文。
    这能大幅提高搜索命中率。例如 keywords=['login', 'auth', signin']
    """
    valid_keywords = [kw for kw in keywords if kw.strip()]
    if not valid_keywords:
        return _tool_fail(ErrorCode.INVALID_ARGUMENT, "keywords至少需要一个非空关键词")

    try:
        safe_path = _resolve_tool_path(file_path, project_dir)

        with safe_path.open("r", encoding="utf-8") as f:
            lines = f.readlines()

        results = []
        for i, line in enumerate(lines):
            if any(kw.lower() in line.lower() for kw in keywords):
                start = max(0, i - 1)
                end = min(len(lines), i + 2)
                context = "".join(f"{j + 1}: {lines[j]}" for j in range(start, end))

                hit_words = [kw for kw in keywords if kw.lower() in line.lower()]
                results.append(f"--- 匹配到 {hit_words} (附近行) ---\n{context}")

        final_result = "\n".join(results)
        truncated = len(final_result) > 2000

        return _tool_ok(
            file_path=str(safe_path),
            keywords=valid_keywords,
            match_count=len(results),
            content=final_result[:2000] if truncated else final_result,
        )
    except PermissionError as e:
        return _tool_fail(ErrorCode.PERMISSION_DENIED, str(e))
    except FileNotFoundError as e:
        return _tool_fail(ErrorCode.FILE_NOT_FOUND, str(e))
    except (OSError, UnicodeError) as e:
        return _tool_fail(ErrorCode.IO_ERROR, str(e))
    except ValueError as e:
        return _tool_fail(ErrorCode.INVALID_ARGUMENT, str(e))


@tool
def run_terminal_command(
    command: str,
    project_dir: Annotated[str, InjectedToolArg],
) -> dict[str, Any]:
    """在受限 Docker 沙盒内执行命令，返回结构化结果。"""
    if not command.strip():
        return _tool_fail(
            ErrorCode.INVALID_ARGUMENT,
            "终端命令不能为空",
        )

    try:
        project_root = resolve_project_root(project_dir)

        if not hasattr(os, "getuid") or not hasattr(os, "getgid"):
            return _tool_fail(
                ErrorCode.TOOL_UNAVAILABLE,
                "当前仅支持 macOS/Linux 宿主机",
            )

        uid, gid = os.getuid(), os.getgid()

        if uid == 0:
            return _tool_fail(
                ErrorCode.PERMISSION_DENIED,
                "请使用非 root 用户启动 Agent",
            )

    except (OSError, ValueError) as exc:
        return _tool_fail(ErrorCode.INVALID_ARGUMENT, str(exc))

    container_name = f"agent-sandbox-{uuid.uuid4().hex[:12]}"

    # 拼装 Docker 沙盒命令
    # --rm: 执行完毕后立刻销毁容器, 不留垃圾
    # --name: 给容器生成唯一名称
    # --pull=never: 禁止执行时自动拉取镜像
    # --network=none: 禁用外部网络连接
    # --user UID:GID: 以非 root 身份运行
    # --cap-drop=ALL: 移除 Linux Capabilities
    # --security-opt=no-new-privileges: 阻止执行过程中获取新权限
    # --read-only: 容器根文件系统只读
    # --tmpfs: 提供容量受限的临时空间
    # --memory=512m: 限制容器内存
    # --memory-swap=512m: 内存与 Swap 总量限制为 512 MB
    # --cpus=1.0: 限制容器 CPU 使用量
    # --pids-limit=64: 限制进程数量
    # -v: 将宿主机的project_dir映射到容器内部的/workspace
    # -w: 将容器的默认工作目录设置为 /workspace
    # python:3.12-slim 包含了基础的python环境和常见的linux命令，非常适合作为沙盒底座
    docker_cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--pull=never",
        "--network=none",
        "--user",
        f"{uid}:{gid}",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=64m,mode=1777",
        "--memory=512m",
        "--memory-swap=512m",
        "--cpus=1.0",
        "--pids-limit=64",
        "-e",
        "HOME=/tmp",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        f"{project_root}:/workspace:rw",
        "-w",
        "/workspace",
        "python:3.12-slim",
        "sh",
        "-c",
        command,
    ]

    try:
        result = subprocess.run(
            docker_cmd,
            capture_output=True,
            text=True,
            timeout=60,
        )

        stdout = result.stdout or ""
        stderr = result.stderr or ""

        output_data = {
            "exit_code": result.returncode,
            "stdout": stdout[:1000],
            "stderr": stderr[:1000],
            "stdout_truncated": len(stdout) > 1000,
            "stderr_truncated": len(stderr) > 1000,
        }

        if result.returncode == 0:
            return _tool_ok(**output_data)

        return _tool_fail(
            ErrorCode.COMMAND_FAILED,
            f"终端命令执行失败，退出码：{result.returncode}",
            data=output_data,
        )

    except subprocess.TimeoutExpired:
        cleanup_confirmed = False

        try:
            cleanup = subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=10,
            )

            cleanup_confirmed = cleanup.returncode == 0 or "No such container" in (
                cleanup.stderr or ""
            )
        except (OSError, subprocess.TimeoutExpired):
            pass

        return _tool_fail(
            ErrorCode.TIMEOUT,
            "终端命令执行超过 60 秒",
            data={
                "container_name": container_name,
                "cleanup_confirmed": cleanup_confirmed,
            },
        )

    except FileNotFoundError:
        return _tool_fail(
            ErrorCode.TOOL_UNAVAILABLE,
            "未找到 Docker CLI，请检查 Docker 是否安装",
        )

    except OSError as exc:
        return _tool_fail(
            ErrorCode.IO_ERROR,
            str(exc),
        )

    except Exception as exc:
        return _tool_fail(
            ErrorCode.TOOL_EXECUTION_ERROR,
            str(exc),
        )


@tool
def search_workspace(
    search_dir: str,
    keyword: str,
    project_dir: Annotated[str, InjectedToolArg],
    include_ignored: bool = False,
) -> dict[str, Any]:
    """在授权项目目录内进行全局文本搜索。"""
    if not keyword:
        return _tool_fail(
            ErrorCode.INVALID_ARGUMENT,
            "搜索关键词不能为空",
        )

    try:
        safe_dir = _resolve_tool_path(search_dir, project_dir)

        if not safe_dir.is_dir():
            return _tool_fail(
                ErrorCode.INVALID_ARGUMENT,
                f"搜索目录不存在或不是目录：{safe_dir}",
            )

        cmd = ["rg", "-n", "-C", "1"]

        if include_ignored:
            cmd.extend(
                [
                    "--no-ignore",
                    "--hidden",
                    "-g",
                    "!node_modules/**",
                    "-g",
                    "!.git/**",
                    "-g",
                    "!.venv/**",
                ]
            )

        cmd.extend(["--", keyword, str(safe_dir)])

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=15,
            )
            engine = "rg"

        except FileNotFoundError:
            grep_cmd = [
                "grep",
                "-rnC",
                "1",
                "--exclude-dir=.git",
                "--exclude-dir=node_modules",
                "--exclude-dir=dist",
                "--exclude-dir=.venv",
                "--",
                keyword,
                str(safe_dir),
            ]

            try:
                result = subprocess.run(
                    grep_cmd,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                engine = "grep"
            except FileNotFoundError:
                return _tool_fail(
                    ErrorCode.TOOL_UNAVAILABLE,
                    "未安装 rg 或 grep，无法执行全局搜索",
                )

        if result.returncode == 1:
            return _tool_ok(
                search_dir=str(safe_dir),
                keyword=keyword,
                engine=engine,
                match_found=False,
                content="",
                truncated=False,
            )

        if result.returncode != 0:
            return _tool_fail(
                ErrorCode.TOOL_EXECUTION_ERROR,
                f"搜索命令异常，退出码 {result.returncode}：{result.stderr}",
            )

        content = result.stdout
        truncated = len(content) > 2500

        return _tool_ok(
            search_dir=str(safe_dir),
            keyword=keyword,
            engine=engine,
            match_found=bool(content.strip()),
            content=content[:2500] if truncated else content,
            truncated=truncated,
        )

    except PermissionError as exc:
        return _tool_fail(ErrorCode.PERMISSION_DENIED, str(exc))
    except subprocess.TimeoutExpired:
        return _tool_fail(ErrorCode.TIMEOUT, "搜索操作超过 15 秒")
    except (OSError, UnicodeError) as exc:
        return _tool_fail(ErrorCode.IO_ERROR, str(exc))
    except ValueError as exc:
        return _tool_fail(ErrorCode.INVALID_ARGUMENT, str(exc))

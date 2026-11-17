"""项目目录访问边界的安全测试。"""

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from security import resolve_allowed_project_dir, resolve_project_path
from tool_result import ErrorCode
from tools import (
    edit_file,
    get_outline_with_treesitter,
    read_file,
    search_in_file_fuzzy,
    search_workspace,
    write_to_file,
)


def test_resolve_project_path_allows_file_inside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    target = project / "src" / "main.py"
    target.parent.mkdir()
    target.write_text("print('hello')", encoding="utf-8")

    resolved = resolve_project_path(project, "src/main.py")

    assert resolved == target.resolve()


def test_resolve_project_path_blocks_parent_directory_traversal(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(PermissionError, match="超出授权项目目录"):
        resolve_project_path(project, "../secret.txt")


def test_resolve_project_path_blocks_absolute_path_outside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(PermissionError, match="超出授权项目目录"):
        resolve_project_path(project, outside)


def test_resolve_project_path_blocks_symlink_to_outside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    link = project / "external"

    try:
        link.symlink_to(outside, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("当前系统或权限不支持创建符号链接")

    with pytest.raises(PermissionError, match="超出授权项目目录"):
        resolve_project_path(project, "external/secret.txt")


def test_resolve_allowed_project_dir_accepts_nested_directory(tmp_path):
    workspace = tmp_path / "workspace"
    project = workspace / "project-a"
    project.mkdir(parents=True)

    resolved = resolve_allowed_project_dir(project, workspace)

    assert resolved == project.resolve()


def test_resolve_allowed_project_dir_blocks_directory_outside_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(PermissionError, match="不在服务端授权工作区内"):
        resolve_allowed_project_dir(outside, workspace)


def test_resolve_allowed_project_dir_blocks_symlink_escape(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = workspace / "external"

    try:
        link.symlink_to(outside, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("当前系统或权限不支持创建符号链接")

    with pytest.raises(PermissionError, match="不在服务端授权工作区内"):
        resolve_allowed_project_dir(link, workspace)


def test_read_file_tool_rejects_path_outside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    result = read_file.invoke({"file_path": str(outside), "project_dir": str(project)})

    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.PERMISSION_DENIED


def test_write_to_file_tool_rejects_path_outside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "secret.txt"

    result = write_to_file.invoke(
        {
            "file_path": str(outside),
            "content": "should not be written",
            "project_dir": str(project),
        }
    )

    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.PERMISSION_DENIED
    assert not outside.exists()


def test_search_workspace_tool_rejects_directory_outside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    result = search_workspace.invoke(
        {
            "search_dir": str(outside),
            "keyword": "secret",
            "project_dir": str(project),
        }
    )

    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.PERMISSION_DENIED


def test_edit_file_tool_rejects_path_outside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside.py"
    original = "value = 1\n"
    outside.write_text(original, encoding="utf-8")

    result = edit_file.invoke(
        {
            "file_path": str(outside),
            "seach_block": "value = 1",
            "replace_block": "value = 2",
            "project_dir": str(project),
        }
    )

    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.PERMISSION_DENIED
    assert outside.read_text(encoding="utf-8") == original


def test_search_in_file_tool_rejects_path_outside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    result = search_in_file_fuzzy.invoke(
        {
            "file_path": str(outside),
            "keywords": ["secret"],
            "project_dir": str(project),
        }
    )

    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.PERMISSION_DENIED


def test_get_outline_tool_rejects_path_outside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("def secret():\n    pass\n", encoding="utf-8")

    result = get_outline_with_treesitter.invoke(
        {"file_path": str(outside), "project_dir": str(project)}
    )

    assert result["success"] is False
    assert result["error"]["code"] == ErrorCode.PERMISSION_DENIED


def test_project_dir_is_hidden_from_model_tool_schema():
    schema = convert_to_openai_tool(read_file)

    properties = schema["function"]["parameters"]["properties"]

    assert "project_dir" not in properties
    assert "file_path" in properties

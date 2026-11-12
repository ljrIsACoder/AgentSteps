"""项目目录访问边界。所有路径校验都以真实路径为准。"""

from pathlib import Path


def resolve_project_root(project_dir: str | Path | None) -> Path:
    """解析并验证 Agent 当前获准操作的项目根目录"""
    if not project_dir:
        raise ValueError("缺少 project_dir，无法确定授权项目目录")

    try:
        root = Path(project_dir).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("配置的项目目录不存在或无法解析") from exc

    if not root.is_dir():
        raise NotADirectoryError("配置的项目路径不是目录")

    return root


def resolve_project_path(
    project_dir: str | Path | None, target_path: str | Path
) -> Path:
    """将目标路径解析为真实路径，并确保它位于项目根目录内。"""
    root = resolve_project_root(project_dir)
    candidate = Path(target_path).expanduser()

    if not candidate.is_absolute():
        candidate = root / candidate

    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("目标路径无法解析") from exc

    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PermissionError("目标路径超出授权项目目录") from exc

    return resolved


def resolve_allowed_project_dir(
    requested_dir: str | Path, allowed_root: str | Path
) -> Path:
    """验证客户端请求的项目目录是否位于服务端配置的工作区根目录内。"""
    root = resolve_project_root(allowed_root)
    candidate = Path(requested_dir).expanduser()

    if not candidate.is_absolute():
        candidate = root / candidate

    try:
        project_dir = candidate.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("请求的项目目录不存在或无法解析") from exc

    if not project_dir.resolve():
        raise NotADirectoryError("请求的项目路径不是目录")

    try:
        project_dir.relative_to(root)
    except ValueError as exc:
        raise PermissionError("请求的项目目录不在服务端授权工作区内") from exc

    return project_dir

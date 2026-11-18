from enum import StrEnum

from tool_result import ErrorCode


class RecoveryAction(StrEnum):
    REVISE_ARGUMENTS = "revise_arguments"
    INVESTIGATE = "investigate"
    ALTERNATIVE = "alternative"
    STOP = "stop"


_RECOVERY_RULES: dict[ErrorCode, tuple[RecoveryAction, str]] = {
    ErrorCode.INVALID_ARGUMENT: (
        RecoveryAction.REVISE_ARGUMENTS,
        "检查工具schema，修复参数后再尝试",
    ),
    ErrorCode.FILE_NOT_FOUND: (
        RecoveryAction.REVISE_ARGUMENTS,
        "先搜索项目文件，确认目标路径后再执行",
    ),
    ErrorCode.TEXT_NOT_FOUND: (
        RecoveryAction.REVISE_ARGUMENTS,
        "重新读取目标文件，获取精确原文后再编辑",
    ),
    ErrorCode.AMBIGUOUS_MATCH: (
        RecoveryAction.REVISE_ARGUMENTS,
        "扩大源文件匹配范围，确保替换位置唯一",
    ),
    ErrorCode.PERMISSION_DENIED: (
        RecoveryAction.STOP,
        "停止对该路径的操作，不得尝试绕过授权目录",
    ),
    ErrorCode.TOOL_NOT_FOUND: (
        RecoveryAction.ALTERNATIVE,
        "仅从已注册工具中重新选择可用工具",
    ),
    ErrorCode.TOOL_UNAVAILABLE: (
        RecoveryAction.ALTERNATIVE,
        "检查依赖，或选择已有的替代工具",
    ),
    ErrorCode.COMMAND_FAILED: (
        RecoveryAction.INVESTIGATE,
        "检查退出码和stderr，定位原因后调整命令",
    ),
    ErrorCode.TIMEOUT: (
        RecoveryAction.INVESTIGATE,
        "缩小执行范围，检查是否死循环；不要原样重复超时命令",
    ),
    ErrorCode.IO_ERROR: (
        RecoveryAction.INVESTIGATE,
        "检查文件系统或运行环境，必要时向用户说明",
    ),
    ErrorCode.TOOL_EXECUTION_ERROR: (
        RecoveryAction.INVESTIGATE,
        "检查异常原因，避免无依据地重复相同调用",
    ),
    ErrorCode.REPEATED_FAILED_CALL: (
        RecoveryAction.STOP,
        "相同工具与参数刚刚失败，必须改变方案或报告阻塞原因",
    ),
}


def get_recovery_advice(code: ErrorCode) -> dict[str, str | bool]:
    """根据工具错误代码生成模型可读的回复建议"""
    action, hint = _RECOVERY_RULES[code]

    return {"action": action.value, "hint": hint, "auto_retry": False}

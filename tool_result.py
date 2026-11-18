from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import BaseModel, model_validator


class ErrorCode(StrEnum):
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    FILE_NOT_FOUND = "FILE_NOT_FOUND"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    IO_ERROR = "IO_ERROR"
    TOOL_NOT_FOUND = "TOOL_NOT_FOUND"
    TOOL_EXECUTION_ERROR = "TOOL_EXECUTION_ERROR"
    TEXT_NOT_FOUND = "TEXT_NOT_FOUND"
    AMBIGUOUS_MATCH = "AMBIGUOUS_MATCH"
    TIMEOUT = "TIMEOUT"
    COMMAND_FAILED = "COMMAND_FAILED"
    TOOL_UNAVAILABLE = "TOOL_UNABAILABLE"
    REPEATED_FAILED_CALL = "REPEATED_FAILED_CALL"


class ToolError(BaseModel):
    code: ErrorCode
    message: str
    retryable: bool = False


class ToolResult(BaseModel):
    version: Literal["v1"] = "v1"
    success: bool
    data: dict[str, Any] | None = None
    error: ToolError | None = None

    @model_validator(mode="after")
    def validate_consistency(self) -> Self:
        if self.success and self.error is not None:
            raise ValueError("成功结果不能包含 error")
        if not self.success and self.error is None:
            raise ValueError("失败结果必须包含 error")

        return self

    @classmethod
    def ok(cls, data: dict[str, Any]) -> Self:
        return cls(success=True, data=data)

    @classmethod
    def fail(
        cls,
        code: ErrorCode,
        message: str,
        retryable: bool = False,
        *,
        data: dict[str, Any] | None = None,
    ) -> Self:
        return cls(
            success=False,
            data=data,
            error=ToolError(code=code, message=message, retryable=retryable),
        )

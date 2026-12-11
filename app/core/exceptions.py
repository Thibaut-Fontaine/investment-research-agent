from typing import Any


class AppError(Exception):
    """Base application error with an HTTP status and stable error code."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, *, details: Any = None, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        self.details = details
        if status_code is not None:
            self.status_code = status_code


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class PermissionDeniedError(AppError):
    status_code = 403
    code = "permission_denied"


class AuthenticationError(AppError):
    status_code = 401
    code = "authentication_required"


class ValidationAppError(AppError):
    status_code = 422
    code = "validation_error"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class IngestionError(AppError):
    status_code = 422
    code = "ingestion_failed"


class LLMError(AppError):
    status_code = 502
    code = "llm_error"


class InsufficientEvidenceError(AppError):
    status_code = 200
    code = "insufficient_evidence"

class AppError(Exception):
    """Base application error."""

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        self.message = message
        self.detail = detail
        super().__init__(message)


class NotFoundError(AppError):
    """Resource not found."""


class ValidationError(AppError):
    """Input validation failed."""


class ExternalServiceError(AppError):
    """External API call failed."""

    def __init__(
        self,
        message: str,
        *,
        service: str,
        detail: str | None = None,
    ) -> None:
        self.service = service
        super().__init__(message, detail=detail)

"""
errors.py: the one error type services raise.

Services don't know about HTTP. They raise ServiceError(status, message); main.py turns it into
the JSON response {"detail": message} with that status code.
"""


class ServiceError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message

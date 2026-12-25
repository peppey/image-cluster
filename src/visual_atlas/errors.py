"""Fehlerklassen mit nutzerverständlichen (deutschen) Meldungen."""


class AtlasError(Exception):
    status = 400
    code = "error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class StorageError(AtlasError):
    code = "storage"


class NotConfiguredError(AtlasError):
    status = 409
    code = "not_configured"


class ConflictError(AtlasError):
    status = 409
    code = "conflict"


class NotFoundError(AtlasError):
    status = 404
    code = "not_found"

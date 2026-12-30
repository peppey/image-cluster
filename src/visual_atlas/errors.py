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


class FaceImageError(ValueError):
    """Erwartbarer, wiederholbarer Fehler genau einer Bilddatei."""

    MESSAGES = {
        "unavailable": "Bild nicht verfügbar oder ohne Inhalts-Hash",
        "unreadable": "Bilddatei kann nicht gelesen werden",
        "changed": "Bildinhalt stimmt nicht mit dem Sync-Hash überein",
        "too_large": "Bild überschreitet die Größenbegrenzung",
        "invalid_image": "Bildformat kann nicht verarbeitet werden",
    }

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(self.MESSAGES[reason])

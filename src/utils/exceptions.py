"""Custom exceptions for the Student Performance Prediction System."""


class SPPSException(Exception):
    """Base exception for the application."""

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class DataLoadError(SPPSException):
    """Raised when dataset loading fails."""


class ModelNotFoundError(SPPSException):
    """Raised when the trained model artifact is missing."""


class ModelTrainingError(SPPSException):
    """Raised when model training fails."""


class PredictionError(SPPSException):
    """Raised when inference fails."""

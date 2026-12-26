"""Provider interface for optional local AI. No cloud calls or bundled weights."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from llaa.domain import Landmark, SourceImage


class LandmarkSuggestionProvider(ABC):
    provider_id: str

    @abstractmethod
    def suggest(self, image: SourceImage) -> list[Landmark]:
        """Return unapproved suggestions in source-image pixel coordinates."""

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Return model/version/license/weight-hash metadata for audit records."""


class LocalModelPlaceholder(LandmarkSuggestionProvider):
    provider_id = "local-model-not-configured"

    def __init__(self, weights_path: Path | None = None):
        self.weights_path = weights_path

    def suggest(self, image: SourceImage) -> list[Landmark]:
        raise RuntimeError("No approved local model is configured. Manual landmarking remains available.")

    def describe(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "weights_path": str(self.weights_path) if self.weights_path else "",
            "status": "not_configured",
            "policy": "suggestions_only; no automatic approval",
        }

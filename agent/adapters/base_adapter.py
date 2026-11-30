"""
Abstract Base Adapter for JIVA Analysis Modules.
Guarantees a clean, standardized interface separating execution from UI.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from agent.schemas import ValidatedInput, ModuleOutput, InputModality


class BaseModuleAdapter(ABC):
    """Abstract base class that all JIVA module adapters must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Module identifier (e.g., 'voc', 'audio', 'xray', 'video')."""
        pass

    @property
    @abstractmethod
    def supported_modality(self) -> InputModality:
        """The input modality handled by this adapter."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """
        Verifies whether required models, weights, or system dependencies are present.
        Returns False rather than raising an unhandled exception.
        """
        pass

    @abstractmethod
    def execute(self, validated_input: ValidatedInput, context: Optional[Dict[str, Any]] = None) -> ModuleOutput:
        """
        Executes actual analysis on the provided input.
        Must catch internal errors and return ModuleOutput with appropriate ModuleStatus.
        Never throws unhandled exceptions to the orchestrator.
        """
        pass

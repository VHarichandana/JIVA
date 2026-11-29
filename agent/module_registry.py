"""
JIVA Module Registry.
Maintains a decoupled registry of supported analysis adapters.
Allows dynamic registration, availability validation, and mock injection for testing.
"""

from typing import Dict, List, Optional
from agent.schemas import InputModality
from agent.adapters.base_adapter import BaseModuleAdapter
from agent.adapters.voc_adapter import VocAdapter
from agent.adapters.audio_adapter import AudioAdapter
from agent.adapters.xray_adapter import XrayAdapter
from agent.adapters.video_adapter import VideoAdapter
from agent.exceptions import ModuleNotRegisteredError


class ModuleRegistry:
    """Central registry mapping module names to their analysis adapters."""

    def __init__(self, register_defaults: bool = True):
        self._adapters: Dict[str, BaseModuleAdapter] = {}
        if register_defaults:
            self._register_default_adapters()

    def _register_default_adapters(self) -> None:
        """Registers default JIVA analysis adapters."""
        self.register(VocAdapter())
        self.register(AudioAdapter())
        self.register(XrayAdapter())
        self.register(VideoAdapter())

    def register(self, adapter: BaseModuleAdapter) -> None:
        """Registers or replaces an adapter."""
        self._adapters[adapter.name] = adapter

    def unregister(self, module_name: str) -> None:
        """Removes a module adapter from registry."""
        self._adapters.pop(module_name, None)

    def get(self, module_name: str) -> BaseModuleAdapter:
        """Retrieves an adapter by name. Raises ModuleNotRegisteredError if missing."""
        if module_name not in self._adapters:
            raise ModuleNotRegisteredError(
                f"Module '{module_name}' is not registered. Available: {list(self._adapters.keys())}"
            )
        return self._adapters[module_name]

    def get_for_modality(self, modality: InputModality) -> Optional[BaseModuleAdapter]:
        """Finds the adapter registered for a specific input modality."""
        for adapter in self._adapters.values():
            if adapter.supported_modality == modality:
                return adapter
        return None

    def list_all_modules(self) -> List[str]:
        """Returns list of all registered module names."""
        return list(self._adapters.keys())

    def list_available_modules(self) -> List[str]:
        """Returns list of registered module names whose models/dependencies are available."""
        available = []
        for name, adapter in self._adapters.items():
            try:
                if adapter.is_available():
                    available.append(name)
            except Exception:
                continue
        return available

    def is_module_available(self, module_name: str) -> bool:
        """Checks if a specific module is available for execution."""
        if module_name not in self._adapters:
            return False
        try:
            return self._adapters[module_name].is_available()
        except Exception:
            return False


# Global default registry instance
default_registry = ModuleRegistry(register_defaults=True)

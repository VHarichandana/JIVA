"""
JIVA Agent Exceptions Hierarchy.
Provides clear, domain-specific exceptions for input validation, routing,
module execution, aggregation, and report generation.
"""

class JivaAgentError(Exception):
    """Base exception for all JIVA Agent errors."""
    def __init__(self, message: str, details: dict = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InputValidationError(JivaAgentError):
    """Raised when an uploaded input fails type, format, or schema validation."""
    pass


class UnsupportedModalityError(JivaAgentError):
    """Raised when an input cannot be mapped to any supported JIVA modality."""
    pass


class RoutingError(JivaAgentError):
    """Raised when routing logic fails or an execution plan cannot be constructed."""
    pass


class ModuleNotRegisteredError(JivaAgentError):
    """Raised when attempting to execute a module that is not present in the registry."""
    pass


class ModuleUnavailableError(JivaAgentError):
    """Raised when a registered module's prerequisites or models are unavailable."""
    pass


class ModuleExecutionError(JivaAgentError):
    """Raised when an individual analysis module fails during execution."""
    def __init__(self, module_name: str, message: str, original_exception: Exception = None):
        super().__init__(f"Module '{module_name}' execution failed: {message}")
        self.module_name = module_name
        self.original_exception = original_exception


class AggregationError(JivaAgentError):
    """Raised when aggregation of module outputs fails."""
    pass


class SummaryGenerationError(JivaAgentError):
    """Raised when summary generation fails."""
    pass


class ReportGenerationError(JivaAgentError):
    """Raised when exporting consolidated reports in any format fails."""
    pass

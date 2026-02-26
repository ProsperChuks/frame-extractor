"""Data schemas for frame_extractor capability."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CapabilityMetadata:
    """Metadata describing the capability."""
    name: str
    version: int
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]

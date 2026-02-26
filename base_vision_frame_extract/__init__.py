"""Frame Extractor Capabilities Package."""

from .capability import FrameExtractorCapability

__all__ = ["FrameExtractorCapability"]

# Expose execute function at module level for the loader
async def execute(inputs):
    """Module-level execute entrypoint."""
    capability = FrameExtractorCapability()
    return await capability.execute(inputs)

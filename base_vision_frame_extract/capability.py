"""
Extract Frames Capability.

This capability extracts frames from video files with deterministic sampling
and saves them locally with manifest references for downstream capabilities.
"""

import hashlib
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import cv2

from .schemas import CapabilityMetadata

logger = logging.getLogger(__name__)


class FrameExtractorCapability:
    """
    Extracts frames from a video file at deterministic intervals.

    Saves frames locally and provides manifest entries for downstream
    capabilities to load them.

    Input schema:
        {
            "media_uri": str,       # Path to MP4 file or S3 URI
            "params": {
                "sample_rate": int,  # Extract 1 frame every N frames (default: 1)
                "output_dir": str,   # Directory to save frames (default: /tmp/frames)
                "output_format": str # "jpg" or "png" (default: "jpg")
            }
        }

    Output schema:
        {
            "summary": {
                "total_frames": int,
                "sampled_frames": int,
                "video_duration_sec": float,
                "fps": float,
                "sample_rate": int,
                "output_dir": str
            },
            "records": [
                {
                    "id": str,              # Unique ID linking to manifest
                    "frame_id": str,        # Format: "frame_NNNNNN"
                    "frame_number": int,    # Actual frame number in video
                    "timestamp_ms": int,    # Milliseconds from start
                    "kind": "extract.frame@1",
                    "width": int,
                    "height": int,
                    "content_hash": str     # SHA256 of frame data
                }
            ],
            "manifest": [
                {
                    "id": str,              # Same ID as in records
                    "frame_id": str,        # Same frame_id as in records
                    "uri": str,             # Local file path or file:// URI
                    "kind": "image/jpeg",   # MIME type
                    "size_bytes": int,      # File size
                    "content_hash": str     # SHA256 of saved file
                }
            ]
        }
    """

    def __init__(
        self,
        sample_rate: int = 1,
        output_dir: str | None = None,
        output_format: str = "jpg",
    ):
        """
        Initialize the frame extractor.

        Args:
            sample_rate: Extract 1 frame every N frames (default: 1 = all frames)
            output_dir: Directory to save frames (default: /tmp/frames/<run_id>)
            output_format: Output format - "jpg" or "png" (default: "jpg")
        """
        self._default_sample_rate = sample_rate
        self._default_output_dir = output_dir
        self._default_output_format = output_format

    def metadata(self) -> CapabilityMetadata:
        """Return capability metadata for registry."""
        return CapabilityMetadata(
            name="base.vision.frame.extract",
            version=1,
            description="Extracts frames from video at specified intervals and saves to local storage.",
            input_schema={
                "type": "object",
                "properties": {
                    "media_uri": {
                        "type": "string",
                        "description": "URI of the video file (local path or s3://)",
                    },
                    "params": {
                        "type": "object",
                        "properties": {
                            "sample_rate": {
                                "type": "integer",
                                "default": 1,
                                "description": "Extract 1 frame every N frames",
                            },
                            "output_dir": {
                                "type": "string",
                                "description": "Directory to save extracted frames",
                            },
                            "output_format": {
                                "type": "string",
                                "enum": ["jpg", "png"],
                                "default": "jpg",
                            },
                            "jpeg_quality": {
                                "type": "integer",
                                "default": 95,
                                "description": "JPEG quality (1-100)",
                            },
                        },
                    },
                },
                "required": ["media_uri"],
            },
            output_schema={
                "type": "object",
                "properties": {
                    "summary": {"type": "object"},
                    "records": {"type": "array"},
                    "manifest": {"type": "array"},
                },
            },
        )

    async def execute(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """
        Execute frame extraction.

        Args:
            inputs: Dictionary with media_uri and optional params

        Returns:
            Dictionary with summary, records, and manifest
        """
        capability_start = time.time()

        try:
            # Parse inputs
            media_uri = inputs.get("media_uri", "")
            params = inputs.get("params", {})

            sample_rate = params.get("sample_rate", self._default_sample_rate)
            output_dir = params.get("output_dir", self._default_output_dir)
            output_format = params.get("output_format", self._default_output_format)
            jpeg_quality = params.get("jpeg_quality", 95)

            # Ensure sample_rate is int
            if isinstance(sample_rate, str):
                sample_rate = int(sample_rate)

            if not media_uri:
                raise ValueError("media_uri is required")

            logger.info(
                f"Extracting frames from {media_uri} "
                f"(sample_rate={sample_rate}, format={output_format})"
            )

            # Resolve media path
            media_path = await self._resolve_media_path(media_uri)
            if not media_path.exists():
                raise FileNotFoundError(f"Video file not found: {media_path}")

            # Setup output directory
            run_id = uuid.uuid4().hex[:8]
            if output_dir:
                output_path = Path(output_dir)
            else:
                output_path = Path("/tmp/frames") / run_id

            output_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Saving frames to: {output_path}")

            # Open video
            cap = cv2.VideoCapture(str(media_path))
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {media_path}")

            try:
                # Get video properties
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                logger.info(
                    f"Video: {total_frames} frames, {fps:.2f} FPS, {width}x{height}"
                )

                records = []
                manifest = []
                frame_number = 0

                # Timing accumulators
                total_read_time = 0.0
                total_write_time = 0.0
                total_hash_time = 0.0
                frames_processed = 0

                # Determine file extension and encoding params
                if output_format == "png":
                    ext = ".png"
                    encode_params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
                    mime_type = "image/png"
                else:
                    ext = ".jpg"
                    encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
                    mime_type = "image/jpeg"

                while True:
                    # Read frame
                    t_read_start = time.time()
                    ret, frame = cap.read()
                    total_read_time += time.time() - t_read_start

                    if not ret:
                        break

                    if frame_number % sample_rate == 0:
                        frames_processed += 1

                        # Generate IDs
                        frame_id = f"frame_{frame_number:06d}"
                        
                        # Compute content hash of raw frame data
                        t_hash_start = time.time()
                        frame_bytes = frame.tobytes()
                        content_hash = hashlib.sha256(frame_bytes).hexdigest()
                        total_hash_time += time.time() - t_hash_start

                        # Use hash prefix for unique ID (links record to manifest)
                        record_id = f"{frame_id}_{content_hash[:12]}"

                        # Save frame to disk
                        t_write_start = time.time()
                        frame_filename = f"{frame_id}{ext}"
                        frame_path = output_path / frame_filename

                        success = cv2.imwrite(
                            str(frame_path), 
                            frame, 
                            encode_params
                        )
                        total_write_time += time.time() - t_write_start

                        if not success:
                            logger.warning(f"Failed to save frame: {frame_path}")
                            frame_number += 1
                            continue

                        # Get saved file info
                        file_size = frame_path.stat().st_size

                        # Compute hash of saved file (may differ from raw due to encoding)
                        with open(frame_path, "rb") as f:
                            file_hash = hashlib.sha256(f.read()).hexdigest()

                        # Calculate timestamp
                        timestamp_ms = int((frame_number / fps) * 1000) if fps > 0 else 0

                        # Build record
                        records.append({
                            "id": record_id,
                            "frame_id": frame_id,
                            "frame_number": frame_number,
                            "timestamp_ms": timestamp_ms,
                            "kind": "extract.frame@1",
                            "width": width,
                            "height": height,
                            "content_hash": content_hash,
                        })

                        # Build manifest entry (links to record via same ID)
                        manifest.append({
                            "id": record_id,
                            "frame_id": frame_id,
                            "uri": str(frame_path.absolute()),
                            "kind": mime_type,
                            "size_bytes": file_size,
                            "content_hash": file_hash,
                        })

                        # Log progress periodically
                        if frames_processed % 100 == 0:
                            elapsed = time.time() - capability_start
                            rate = frames_processed / elapsed if elapsed > 0 else 0
                            logger.info(
                                f"Progress: {frames_processed} frames extracted "
                                f"({rate:.1f} fps)"
                            )

                    frame_number += 1

            finally:
                cap.release()

            # Calculate duration
            duration_sec = total_frames / fps if fps > 0 else 0.0
            capability_total = time.time() - capability_start

            # Log timing summary
            logger.info(
                f"Frame extraction complete: {frames_processed} frames in "
                f"{capability_total:.1f}s ({frames_processed/capability_total:.1f} fps)"
            )
            logger.debug(
                f"Timing breakdown - read: {total_read_time*1000:.0f}ms, "
                f"write: {total_write_time*1000:.0f}ms, "
                f"hash: {total_hash_time*1000:.0f}ms"
            )

            # Build summary
            summary = {
                "total_frames": total_frames,
                "sampled_frames": len(records),
                "video_duration_sec": round(duration_sec, 2),
                "fps": round(fps, 2),
                "width": width,
                "height": height,
                "sample_rate": sample_rate,
                "output_dir": str(output_path),
                "output_format": output_format,
                "profiling": {
                    "video_read_ms": round(total_read_time * 1000, 1),
                    "frame_write_ms": round(total_write_time * 1000, 1),
                    "sha256_hash_ms": round(total_hash_time * 1000, 1),
                    "total_ms": round(capability_total * 1000, 1),
                },
            }

            return {
                "summary": summary,
                "records": records,
                "manifest": manifest,
            }

        except Exception as exc:
            logger.exception(f"Frame extraction failed: {exc}")
            raise

    async def _resolve_media_path(self, media_uri: str) -> Path:
        """
        Resolve media URI to local file path.

        Supports:
        - Local file paths
        - file:// URIs
        - s3:// URIs (placeholder - needs implementation)

        Args:
            media_uri: URI or path to media file

        Returns:
            Path to local media file
        """
        if media_uri.startswith("file://"):
            return Path(media_uri[7:])

        if media_uri.startswith("s3://"):
            # TODO: Implement S3 download
            # For now, log warning and try to treat as local path hint
            logger.warning(
                f"S3 download not implemented. URI: {media_uri}"
            )
            # Extract bucket and key for potential local mapping
            # s3://bucket/path/to/file.mp4 -> /tmp/s3_cache/bucket/path/to/file.mp4
            s3_path = media_uri[5:]  # Remove "s3://"
            local_cache = Path("/tmp/s3_cache") / s3_path
            if local_cache.exists():
                return local_cache
            raise NotImplementedError(
                f"S3 download not implemented. Please provide local path. URI: {media_uri}"
            )

        return Path(media_uri)

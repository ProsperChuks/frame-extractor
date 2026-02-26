"""Tests for frame_extractor capability."""

import pytest
from unittest.mock import MagicMock, patch, AsyncMock
from pathlib import Path
import numpy as np
import tempfile
import shutil

from src.frame_extractor import FrameExtractorCapability
from src.schemas import CapabilityMetadata


class TestFrameExtractorCapability:
    """Tests for FrameExtractorCapability class."""

    @pytest.fixture
    def capability(self):
        return FrameExtractorCapability()

    @pytest.fixture
    def temp_output_dir(self, tmp_path):
        """Create a temporary output directory."""
        output_dir = tmp_path / "frames"
        output_dir.mkdir()
        return output_dir

    @pytest.fixture
    def sample_video(self, tmp_path):
        """Create a simple test video."""
        import cv2
        
        video_path = tmp_path / "test_video.mp4"
        
        # Create a simple video with 30 frames
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))
        
        for i in range(30):
            # Create frame with incrementing color to ensure uniqueness
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:, :, 0] = i * 8  # Blue channel varies
            frame[:, :, 1] = 128    # Green constant
            frame[:, :, 2] = 255 - i * 8  # Red varies inversely
            writer.write(frame)
        
        writer.release()
        return video_path

    def test_init_defaults(self):
        cap = FrameExtractorCapability()
        assert cap._default_sample_rate == 1
        assert cap._default_output_format == "jpg"

    def test_init_custom(self):
        cap = FrameExtractorCapability(
            sample_rate=10,
            output_dir="/custom/path",
            output_format="png"
        )
        assert cap._default_sample_rate == 10
        assert cap._default_output_dir == "/custom/path"
        assert cap._default_output_format == "png"

    def test_metadata(self, capability):
        meta = capability.metadata()
        
        assert isinstance(meta, CapabilityMetadata)
        assert meta.name == "base.vision.frame.extract"
        assert meta.version == 1
        assert "media_uri" in meta.input_schema["properties"]
        assert "summary" in meta.output_schema["properties"]
        assert "records" in meta.output_schema["properties"]
        assert "manifest" in meta.output_schema["properties"]

    @pytest.mark.asyncio
    async def test_execute_missing_media_uri(self, capability):
        with pytest.raises(ValueError, match="media_uri is required"):
            await capability.execute({})

    @pytest.mark.asyncio
    async def test_execute_file_not_found(self, capability):
        with pytest.raises(FileNotFoundError):
            await capability.execute({
                "media_uri": "/nonexistent/video.mp4"
            })

    @pytest.mark.asyncio
    async def test_execute_basic(self, capability, sample_video, temp_output_dir):
        """Test basic frame extraction."""
        result = await capability.execute({
            "media_uri": str(sample_video),
            "params": {
                "output_dir": str(temp_output_dir),
                "sample_rate": 1,
            }
        })

        assert "summary" in result
        assert "records" in result
        assert "manifest" in result

        # Check summary
        assert result["summary"]["total_frames"] == 30
        assert result["summary"]["sampled_frames"] == 30
        assert result["summary"]["fps"] == 30.0

        # Check records
        assert len(result["records"]) == 30
        first_record = result["records"][0]
        assert "id" in first_record
        assert "frame_id" in first_record
        assert "frame_number" in first_record
        assert "timestamp_ms" in first_record
        assert "width" in first_record
        assert "height" in first_record
        assert "content_hash" in first_record
        assert first_record["frame_number"] == 0
        assert first_record["frame_id"] == "frame_000000"

        # Check manifest
        assert len(result["manifest"]) == 30
        first_manifest = result["manifest"][0]
        assert "id" in first_manifest
        assert "frame_id" in first_manifest
        assert "uri" in first_manifest
        assert "kind" in first_manifest
        assert "size_bytes" in first_manifest
        assert first_manifest["kind"] == "image/jpeg"

        # Verify record ID matches manifest ID
        assert first_record["id"] == first_manifest["id"]
        assert first_record["frame_id"] == first_manifest["frame_id"]

    @pytest.mark.asyncio
    async def test_execute_with_sample_rate(self, capability, sample_video, temp_output_dir):
        """Test frame extraction with sample_rate > 1."""
        result = await capability.execute({
            "media_uri": str(sample_video),
            "params": {
                "output_dir": str(temp_output_dir),
                "sample_rate": 5,  # Every 5th frame
            }
        })

        # 30 frames with sample_rate=5 -> frames 0, 5, 10, 15, 20, 25 = 6 frames
        assert result["summary"]["sampled_frames"] == 6
        assert len(result["records"]) == 6
        assert len(result["manifest"]) == 6

        # Verify frame numbers
        frame_numbers = [r["frame_number"] for r in result["records"]]
        assert frame_numbers == [0, 5, 10, 15, 20, 25]

    @pytest.mark.asyncio
    async def test_execute_png_format(self, capability, sample_video, temp_output_dir):
        """Test frame extraction with PNG format."""
        result = await capability.execute({
            "media_uri": str(sample_video),
            "params": {
                "output_dir": str(temp_output_dir),
                "output_format": "png",
                "sample_rate": 10,
            }
        })

        # Check manifest has correct MIME type
        for manifest_entry in result["manifest"]:
            assert manifest_entry["kind"] == "image/png"
            assert manifest_entry["uri"].endswith(".png")

    @pytest.mark.asyncio
    async def test_execute_files_created(self, capability, sample_video, temp_output_dir):
        """Test that frame files are actually created on disk."""
        result = await capability.execute({
            "media_uri": str(sample_video),
            "params": {
                "output_dir": str(temp_output_dir),
                "sample_rate": 10,
            }
        })

        # Verify files exist
        for manifest_entry in result["manifest"]:
            file_path = Path(manifest_entry["uri"])
            assert file_path.exists(), f"File not found: {file_path}"
            assert file_path.stat().st_size > 0

    @pytest.mark.asyncio
    async def test_execute_timestamp_calculation(self, capability, sample_video, temp_output_dir):
        """Test that timestamps are calculated correctly."""
        result = await capability.execute({
            "media_uri": str(sample_video),
            "params": {
                "output_dir": str(temp_output_dir),
                "sample_rate": 1,
            }
        })

        # At 30 FPS, frame 30 should be at 1000ms
        fps = result["summary"]["fps"]
        
        for record in result["records"]:
            expected_ms = int((record["frame_number"] / fps) * 1000)
            assert record["timestamp_ms"] == expected_ms

    @pytest.mark.asyncio
    async def test_execute_unique_content_hashes(self, capability, sample_video, temp_output_dir):
        """Test that different frames have different content hashes."""
        result = await capability.execute({
            "media_uri": str(sample_video),
            "params": {
                "output_dir": str(temp_output_dir),
                "sample_rate": 1,
            }
        })

        # All content hashes should be unique (our test video has unique frames)
        hashes = [r["content_hash"] for r in result["records"]]
        assert len(set(hashes)) == len(hashes), "Content hashes should be unique"

    @pytest.mark.asyncio
    async def test_execute_record_manifest_linking(self, capability, sample_video, temp_output_dir):
        """Test that records and manifest entries are properly linked."""
        result = await capability.execute({
            "media_uri": str(sample_video),
            "params": {
                "output_dir": str(temp_output_dir),
                "sample_rate": 5,
            }
        })

        # Build lookup from manifest
        manifest_by_id = {m["id"]: m for m in result["manifest"]}

        # Verify each record has a matching manifest entry
        for record in result["records"]:
            assert record["id"] in manifest_by_id, \
                f"Record {record['id']} not found in manifest"
            
            manifest_entry = manifest_by_id[record["id"]]
            assert record["frame_id"] == manifest_entry["frame_id"]

    @pytest.mark.asyncio
    async def test_execute_profiling_data(self, capability, sample_video, temp_output_dir):
        """Test that profiling data is included in summary."""
        result = await capability.execute({
            "media_uri": str(sample_video),
            "params": {
                "output_dir": str(temp_output_dir),
            }
        })

        assert "profiling" in result["summary"]
        profiling = result["summary"]["profiling"]
        
        assert "video_read_ms" in profiling
        assert "frame_write_ms" in profiling
        assert "sha256_hash_ms" in profiling
        assert "total_ms" in profiling

    @pytest.mark.asyncio
    async def test_execute_file_uri(self, capability, sample_video, temp_output_dir):
        """Test with file:// URI."""
        result = await capability.execute({
            "media_uri": f"file://{sample_video}",
            "params": {
                "output_dir": str(temp_output_dir),
                "sample_rate": 10,
            }
        })

        assert result["summary"]["sampled_frames"] == 6

    @pytest.mark.asyncio
    async def test_execute_s3_uri_not_implemented(self, capability):
        """Test that S3 URIs raise NotImplementedError."""
        with pytest.raises(NotImplementedError, match="S3 download not implemented"):
            await capability.execute({
                "media_uri": "s3://bucket/path/to/video.mp4",
            })


class TestRecordManifestIntegration:
    """Integration tests for record-manifest linking with downstream capabilities."""

    @pytest.fixture
    def sample_video(self, tmp_path):
        """Create a simple test video."""
        import cv2
        
        video_path = tmp_path / "test_video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))
        
        for i in range(30):
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:, :] = [i * 8, 128, 255 - i * 8]
            writer.write(frame)
        
        writer.release()
        return video_path

    @pytest.mark.asyncio
    async def test_output_format_for_downstream(self, sample_video, tmp_path):
        """Test that output format is compatible with detect_pothole capability."""
        capability = FrameExtractorCapability()
        output_dir = tmp_path / "frames"

        result = await capability.execute({
            "media_uri": str(sample_video),
            "params": {
                "output_dir": str(output_dir),
                "sample_rate": 5,
            }
        })

        # Verify structure matches what detect_pothole expects
        assert "summary" in result
        assert "records" in result
        assert "manifest" in result

        # Verify records have required fields for detect_pothole
        for record in result["records"]:
            assert "id" in record  # For linking to manifest
            assert "frame_id" in record  # For output records
            assert "frame_number" in record
            assert "timestamp_ms" in record

        # Verify manifest can be used to build lookup
        manifest_lookup = {}
        for entry in result["manifest"]:
            entry_id = entry.get("id") or entry.get("frame_id")
            manifest_lookup[entry_id] = entry

        # Verify all records can find their manifest entry
        for record in result["records"]:
            assert record["id"] in manifest_lookup

        # Verify URIs point to real files
        for entry in result["manifest"]:
            uri = entry["uri"]
            # Handle both raw paths and file:// URIs
            if uri.startswith("file://"):
                path = Path(uri[7:])
            else:
                path = Path(uri)
            assert path.exists(), f"Frame file not found: {path}"

    @pytest.mark.asyncio
    async def test_manifest_lookup_by_frame_id(self, sample_video, tmp_path):
        """Test building manifest lookup by frame_id for downstream use."""
        capability = FrameExtractorCapability()
        output_dir = tmp_path / "frames"

        result = await capability.execute({
            "media_uri": str(sample_video),
            "params": {
                "output_dir": str(output_dir),
                "sample_rate": 10,
            }
        })

        # Build lookup by frame_id (alternative to id)
        manifest_by_frame_id = {m["frame_id"]: m for m in result["manifest"]}

        # Should be able to find manifest entry for any record
        for record in result["records"]:
            assert record["frame_id"] in manifest_by_frame_id
            manifest_entry = manifest_by_frame_id[record["frame_id"]]
            assert Path(manifest_entry["uri"]).exists()

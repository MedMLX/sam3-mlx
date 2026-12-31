"""Video frame stores: ordering, decoding, bounded caching and input checks."""

import sys
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from sam3_mlx import Sam3MlxUnsupportedError
from sam3_mlx.mlx_runtime import to_numpy
from sam3_mlx.model.bounded_cache import BoundedLRUCache
from sam3_mlx.model.io_utils import (
    LazyImageFolderFrames,
    LazyVideoFileFrames,
    VideoFrames,
    load_video_frames,
    sort_frame_paths,
)
from tests._images import chest_frame as _real_frame


def _bounded_cache_state(
    value: object,
) -> tuple[BoundedLRUCache[object, object], int]:
    cache: object = getattr(value, "_cache", None)
    if not isinstance(cache, BoundedLRUCache):
        raise AssertionError("lazy frame cache must use BoundedLRUCache")
    typed_cache = cast(BoundedLRUCache[object, object], cache)
    return typed_cache, typed_cache.maxsize


def test_single_image_path_loads_as_one_frame_video(tmp_path: Path) -> None:
    """A single image becomes one RGB frame at its source size."""
    image_path = tmp_path / "frame.png"
    _real_frame((4, 3)).convert("L").save(image_path)

    frames = load_video_frames(image_path)

    assert isinstance(frames, VideoFrames)
    assert len(frames) == 1
    assert (frames.orig_height, frames.orig_width) == (3, 4)
    assert frames[0].mode == "RGB" and frames[0].size == (4, 3)


def test_image_folder_frames_follow_official_numeric_sort(tmp_path: Path) -> None:
    """Order numbered filenames numerically rather than lexicographically."""
    for name, offset in (("10.jpg", 10), ("2.jpg", 20), ("1.jpg", 30)):
        _real_frame((8, 6), offset).save(tmp_path / name)

    frames = load_video_frames(tmp_path)

    assert isinstance(frames, LazyImageFolderFrames)
    assert [path.name for path in frames.frame_paths] == ["1.jpg", "2.jpg", "10.jpg"]
    assert len(frames) == 3
    assert (frames.orig_height, frames.orig_width) == (6, 8)


def test_image_folder_skips_dot_files_and_reads_tif(tmp_path: Path) -> None:
    """macOS ``._*`` sidecars and other dot-files are not frames; ``.tif`` files are."""
    original = [_real_frame((8, 6), offset) for offset in (0, 100)]
    original[0].save(tmp_path / "0000.tif")
    original[1].save(tmp_path / "0001.png")
    (tmp_path / "._0000.tif").write_bytes(b"\x00\x05\x16\x07 AppleDouble sidecar")
    (tmp_path / ".DS_Store.png").write_bytes(b"not an image")
    (tmp_path / "notes.txt").write_text("not a frame")

    frames = load_video_frames(tmp_path)

    assert isinstance(frames, LazyImageFolderFrames)
    assert [path.name for path in frames.frame_paths] == ["0000.tif", "0001.png"]
    assert frames[0].getpixel((0, 0)) == original[0].getpixel((0, 0))
    assert frames[1].getpixel((0, 0)) == original[1].getpixel((0, 0))


def test_folder_without_images_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "._0000.jpg").write_bytes(b"sidecar")
    with pytest.raises(ValueError, match="no images"):
        load_video_frames(tmp_path)


@pytest.mark.parametrize("source", ["folder", "pil"])
def test_video_frames_reject_mixed_frame_dimensions(tmp_path: Path, source: str) -> None:
    """A folder or image sequence cannot form one video if frame sizes differ."""
    images = [_real_frame((8, 6)), _real_frame((4, 3), 100)]
    with pytest.raises(ValueError, match="dimensions"):
        if source == "folder":
            for index, image in enumerate(images, start=1):
                image.save(tmp_path / f"{index}.jpg")
            load_video_frames(tmp_path)[1]
        else:
            load_video_frames(images)


@pytest.mark.parametrize("mode", ["I;16", "I", "F"])
@pytest.mark.parametrize("source", ["folder", "pil"])
def test_high_bit_depth_frames_are_rejected(tmp_path: Path, source: str, mode: str) -> None:
    """High-bit-depth frames are refused instead of being clipped to 8 bits."""
    image = _real_frame((4, 3)).convert("L").convert(mode)
    with pytest.raises(ValueError, match="high-bit-depth"):
        if source == "folder":
            image.save(tmp_path / "0.tif")
            load_video_frames(tmp_path)
        else:
            load_video_frames([image])


def test_folder_rejects_16_bit_rgb_when_a_later_frame_is_read(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    frame = _real_frame((6, 4))
    frame.save(tmp_path / "1.png")
    assert cv2.imwrite(str(tmp_path / "2.png"), np.asarray(frame, dtype=np.uint16) * 257)
    frames = load_video_frames(tmp_path)
    try:
        assert frames[0].size == (6, 4)
        with pytest.raises(ValueError, match="8-bit"):
            frames[1]
    finally:
        frames.close()


@pytest.mark.parametrize("prefix", ["", "frame_"])
def test_equivalent_frame_numbers_have_deterministic_order(prefix: str) -> None:
    paths = [Path(prefix + name) for name in ("01.png", "1.jpg", "1.png", "2.png", "11.png")]
    assert sort_frame_paths(paths[::-1]) == paths
    assert sort_frame_paths(paths) == paths


def test_pil_sequence_stores_rgb_copies() -> None:
    """PIL frames are converted to RGB copies, detached from the caller's images."""
    source = _real_frame((2, 1)).convert("L")
    original = source.getpixel((0, 0))
    frames = load_video_frames([source])
    source.putpixel((0, 0), 99)
    assert frames[0].mode == "RGB"
    assert frames[0].getpixel((0, 0)) == (original, original, original)
    with pytest.raises(TypeError):
        load_video_frames(cast(list[Image.Image], [source, "frame.png"]))


def test_missing_resource_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_video_frames(tmp_path / "not-a-video.mp4")


def test_selected_frame_image_folder_uses_bounded_lazy_host_cache(
    tmp_path: Path,
) -> None:
    """Load selected folder frames on demand with a bounded host cache."""
    for index in range(12):
        _real_frame((6, 4), index * 10).save(tmp_path / f"{index:02d}.png")

    frames = load_video_frames(tmp_path)
    assert isinstance(frames, LazyImageFolderFrames)
    assert len(frames) == 12
    assert (frames.orig_height, frames.orig_width) == (4, 6)

    # Access more frames than the default cache size; cache stays bounded.
    for index in range(12):
        frame = frames[index]
        assert frame.size == (6, 4)
        assert frame.getpixel((0, 0)) == _real_frame((6, 4), index * 10).getpixel((0, 0))
    cache, cache_size = _bounded_cache_state(frames)
    assert cache_size < 12
    assert cache.get(0) is None

    frames.close()
    with pytest.raises(RuntimeError, match="closed"):
        frames[0]


def test_video_file_without_opencv_raises_optional_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A video file needs the OpenCV extra; the error names the reason."""
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"not decoded")
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(Sam3MlxUnsupportedError) as error:
        load_video_frames(path)
    assert error.value.reason == "optional-dependency"


class _FakeCapture(Protocol):
    seeks: list[int]
    position: int
    released: bool


def _install_indexed_fake_cv2(
    monkeypatch: pytest.MonkeyPatch,
    decoded: list[NDArray[np.uint8]],
    *,
    reject_seek_at: int | None = None,
    fail_read_once_at: int | None = None,
    reported_length: float | None = None,
) -> list[_FakeCapture]:
    captures: list[_FakeCapture] = []

    class _Capture:
        def __init__(self, path: str) -> None:
            self.path = path
            self.position = 0
            self.released = False
            self.seeks: list[int] = []
            self.failed_read = False
            captures.append(self)

        def isOpened(self) -> bool:
            return True

        def get(self, field: int) -> float:
            assert field == 1
            return float(len(decoded)) if reported_length is None else reported_length

        def set(self, field: int, value: float) -> bool:
            assert field == 4
            self.seeks.append(int(value))
            if int(value) == reject_seek_at:
                return False
            self.position = int(value)
            return True

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            if self.position == fail_read_once_at and not self.failed_read:
                self.failed_read = True
                self.position += 1
                return False, None
            if self.position >= len(decoded):
                return False, None
            frame = decoded[self.position]
            self.position += 1
            return True, frame

        def release(self) -> None:
            self.released = True

    def _cvt_color(frame: NDArray[np.uint8], code: int) -> NDArray[np.uint8]:
        assert code == 5
        return frame

    class _FakeCv2(ModuleType):
        VideoCapture = _Capture
        CAP_PROP_FRAME_COUNT = 1
        CAP_PROP_POS_FRAMES = 4
        COLOR_BGR2RGB = 5
        cvtColor = staticmethod(_cvt_color)

    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2("cv2"))
    return captures


def test_indexed_video_continues_forward_and_seeks_after_jumps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cache hits preserve decoder position; nonsequential requests seek explicitly."""
    decoded = [np.asarray(_real_frame((4, 3), index * 10)) for index in range(12)]
    captures = _install_indexed_fake_cv2(monkeypatch, decoded)
    frames = LazyVideoFileFrames(tmp_path / "video.mp4", cache_size=2)
    try:
        for index in (0, 1, 2, 3, 2, 4, 9, 10, 2, 3, 4):
            np.testing.assert_array_equal(to_numpy(frames[index]), decoded[index])
        # Cache hits must not move the decoder, and a jump must reset its position.
        assert captures[0].seeks == [0, 9, 2]
        _, maximum = _bounded_cache_state(frames)
        assert maximum == 2
    finally:
        frames.close()


def test_indexed_video_reseeks_after_a_failed_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed frame read must not make the next retry consume the following frame."""
    decoded = [np.full((3, 4, 3), index, dtype=np.uint8) for index in range(3)]
    captures = _install_indexed_fake_cv2(monkeypatch, decoded, fail_read_once_at=1)
    frames = LazyVideoFileFrames(tmp_path / "video.mp4")
    try:
        np.testing.assert_array_equal(to_numpy(frames[1]), decoded[1])
        np.testing.assert_array_equal(to_numpy(frames[2]), decoded[2])
        assert captures[0].seeks == [0, 1]
    finally:
        frames.close()


def test_indexed_video_matches_sequential_compressed_video_oracle(
    tmp_path: Path,
) -> None:
    """Compare indexed reads and jumps with sequential OpenCV decoding of a generated MP4."""
    cv2 = pytest.importorskip("cv2")

    path = tmp_path / "forward.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("OpenCV build has no MPEG-4 video writer")
    try:
        for index in range(24):
            pixels = np.asarray(_real_frame((64, 48), index * 10))
            writer.write(cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()

    capture = cv2.VideoCapture(str(path))
    expected: list[NDArray[np.uint8]] = []
    try:
        while True:
            success, bgr = capture.read()
            if not success:
                break
            expected.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    assert len(expected) == 24

    frames = load_video_frames(path)
    assert isinstance(frames, LazyVideoFileFrames)
    try:
        assert (frames.orig_height, frames.orig_width) == (48, 64)
        for index in (*range(24), 0, 12, 13, 23, 3, 4):
            np.testing.assert_array_equal(np.asarray(frames[index]), expected[index])
    finally:
        frames.close()


@pytest.mark.parametrize("failure", ["seek", "dimensions"])
def test_indexed_video_rejects_invalid_reads_without_caching_the_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Failed seeks or inconsistent dimensions never populate the frame cache."""
    decoded = [np.full((3, 4, 3), index, dtype=np.uint8) for index in range(3)]
    if failure == "dimensions":
        decoded[2] = np.zeros((6, 8, 3), dtype=np.uint8)
    captures = _install_indexed_fake_cv2(
        monkeypatch, decoded, reject_seek_at=2 if failure == "seek" else None
    )
    frames = LazyVideoFileFrames(tmp_path / "video.mp4")
    try:
        with pytest.raises(RuntimeError if failure == "seek" else ValueError):
            frames[2]
        cache, _ = _bounded_cache_state(frames)
        assert cache.get(2) is None
        if failure == "seek":
            assert captures[0].position == 1
    finally:
        frames.close()


@pytest.mark.parametrize("length", [float("nan"), float("inf"), 0.0])
def test_bad_frame_count_releases_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, length: float,
) -> None:
    captures = _install_indexed_fake_cv2(monkeypatch, [], reported_length=length)
    with pytest.raises(ValueError, match="frames"):
        LazyVideoFileFrames(tmp_path / "video.mp4")
    assert captures[0].released is True


def test_invalid_frame_cache_does_not_leak_a_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    captures = _install_indexed_fake_cv2(monkeypatch, [np.asarray(_real_frame((4, 3)))])
    with pytest.raises(ValueError, match="positive integer"):
        LazyVideoFileFrames(tmp_path / "video.mp4", cache_size=0)
    assert all(capture.released for capture in captures)


def test_indexed_video_initialization_releases_capture_on_invalid_first_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Release the capture when the initial seek fails."""
    captures = _install_indexed_fake_cv2(
        monkeypatch, [np.asarray(_real_frame((4, 3)))], reject_seek_at=0
    )
    with pytest.raises(RuntimeError):
        LazyVideoFileFrames(tmp_path / "video.mp4")
    assert captures[0].released is True


def test_indexed_video_takes_its_size_from_the_first_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The decoded first frame, not container metadata, fixes the frame size."""
    _install_indexed_fake_cv2(monkeypatch, [np.asarray(_real_frame((4, 3)))])
    frames = LazyVideoFileFrames(tmp_path / "video.mp4")
    try:
        assert (frames.orig_height, frames.orig_width) == (3, 4)
    finally:
        frames.close()


def test_grouped_frame_names_sort_by_each_number() -> None:
    paths = [Path(f"{group}_{frame}.png") for group in (1, 2) for frame in (1, 2, 10)]
    assert sort_frame_paths(paths[::-1]) == paths


def test_single_frame_uses_exif_orientation_and_rejects_stacks(tmp_path: Path) -> None:
    pixels = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    image = Image.fromarray(pixels)
    stack = tmp_path / "stack.tif"
    image.save(stack, save_all=True, append_images=[image])
    with pytest.raises(ValueError, match="single"):
        load_video_frames(stack)
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "frame.png"
    image.save(path, exif=exif)
    frame = load_video_frames(path)[0]
    np.testing.assert_array_equal(np.asarray(frame), np.rot90(pixels, -1))


def test_overreported_count_preserves_backward_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sam3_mlx import build_sam3_predictor
    from tests.api._stubs import FakeImageProcessor, StubImageModel

    path = tmp_path / "video.mp4"
    path.touch()
    frames = [np.full((480, 640, 3), i, dtype=np.uint8) for i in range(5)]
    _install_indexed_fake_cv2(monkeypatch, frames, reported_length=8)
    monkeypatch.setattr("sam3_mlx.model.sam3_video_inference.Sam3Processor", FakeImageProcessor)
    predictor = build_sam3_predictor(image_model=StubImageModel(), resolution=14)
    session = predictor.start_session(str(path))["session_id"]
    try:
        predictor.add_prompt(session, frame_idx=2, text="object")
        for _ in range(2):
            assert [f["frame_index"] for f in predictor.propagate_in_video(session)] == [
                2, 3, 4, 1, 0,
            ]
    finally:
        predictor.close_session(session, run_gc_collect=False)

"""Tests for how the camera form reads a YouTube live stream."""

from __future__ import annotations

import pytest

from api.schemas import CameraForm, youtube_video_id

VIDEO_ID = "xqdukYhcGEU"


@pytest.mark.parametrize(
    "typed",
    [
        VIDEO_ID,
        f"  {VIDEO_ID} ",
        f"https://www.youtube.com/watch?v={VIDEO_ID}",
        f"https://www.youtube.com/watch?app=desktop&v={VIDEO_ID}&t=5s",
        f"https://m.youtube.com/watch?v={VIDEO_ID}",
        f"youtube.com/live/{VIDEO_ID}?feature=share",
        f"https://www.youtube.com/embed/{VIDEO_ID}",
        f"https://youtu.be/{VIDEO_ID}?si=abc",
    ],
)
def test_video_id_is_read_from_a_link_or_taken_bare(typed: str) -> None:
    assert youtube_video_id(typed) == VIDEO_ID


@pytest.mark.parametrize(
    "typed",
    [
        f"https://example.com/watch?v={VIDEO_ID}",
        f"https://youtube.com.evil.example/watch?v={VIDEO_ID}",
        "https://www.youtube.com/@EarthCam/live",
        f"https://www.youtube.com/watch?v={VIDEO_ID}x",
    ],
)
def test_other_links_are_left_for_the_form_to_refuse(typed: str) -> None:
    assert youtube_video_id(typed) == typed
    with pytest.raises(ValueError, match="video_id"):
        CameraForm.from_form({"id": "street", "adapter": "youtube", "video_id": typed})


def test_form_stores_the_bare_id_and_the_rendition_limit() -> None:
    form = CameraForm.from_form(
        {
            "id": "street",
            "adapter": "youtube",
            "video_id": f"https://youtu.be/{VIDEO_ID}",
            "max_height": "720",
        }
    )
    assert (form.adapter, form.video_id, form.max_height) == ("youtube", VIDEO_ID, 720)
    columns = form.to_columns()
    assert columns["video_id"] == VIDEO_ID
    assert columns["max_height"] == 720


def test_form_needs_a_video_for_youtube_and_keeps_refusing_links_elsewhere() -> None:
    with pytest.raises(ValueError, match="video_id: required"):
        CameraForm.from_form({"id": "street", "adapter": "youtube"})
    with pytest.raises(ValueError, match="environment variable"):
        CameraForm.from_form(
            {"id": "street", "adapter": "youtube", "video_id": VIDEO_ID, "host": "rtsp://u:p@h/"}
        )
    with pytest.raises(ValueError, match="max_height"):
        CameraForm.from_form(
            {"id": "street", "adapter": "youtube", "video_id": VIDEO_ID, "max_height": "90"}
        )


def test_a_youtube_form_starts_with_faces_off() -> None:
    assert CameraForm.blank(adapter="youtube")["analytics_face"] == ""
    assert CameraForm.blank(adapter="dahua")["analytics_face"] == "1"
    assert CameraForm.blank()["analytics_face"] == "1"


def test_a_youtube_form_keeps_faces_the_operator_ticked() -> None:
    assert CameraForm.blank(adapter="youtube", analytics_face="1")["analytics_face"] == "1"

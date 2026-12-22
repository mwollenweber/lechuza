"""Tests for how the camera form reads a stream's link, and what it asks about the place."""

from __future__ import annotations

import pytest

from api.schemas import CameraDetailsForm, CameraForm, earthcam_camera, youtube_video_id

VIDEO_ID = "xqdukYhcGEU"
# What every camera form must say about where the camera is.
WHERE = {"location": "Bourbon at St Peter", "address": "701 Bourbon St, New Orleans, LA"}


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
            **WHERE,
        }
    )
    assert (form.adapter, form.video_id, form.max_height) == ("youtube", VIDEO_ID, 720)
    columns = form.to_columns()
    assert columns["video_id"] == VIDEO_ID
    assert columns["max_height"] == 720


def test_form_needs_a_video_for_youtube_and_keeps_refusing_links_elsewhere() -> None:
    with pytest.raises(ValueError, match="video_id: required"):
        CameraForm.from_form({"id": "street", "adapter": "youtube"})
    with pytest.raises(ValueError, match="does not belong in this field"):
        CameraForm.from_form(
            {"id": "street", "adapter": "youtube", "video_id": VIDEO_ID, "host": "rtsp://u:p@h/"}
        )
    with pytest.raises(ValueError, match="max_height"):
        CameraForm.from_form(
            {
                "id": "street",
                "adapter": "youtube",
                "video_id": VIDEO_ID,
                "max_height": "90",
                **WHERE,
            }
        )


def test_a_youtube_form_starts_with_faces_off() -> None:
    assert CameraForm.blank(adapter="youtube")["analytics_face"] == ""
    assert CameraForm.blank(adapter="dahua")["analytics_face"] == "1"
    assert CameraForm.blank()["analytics_face"] == "1"


def test_a_youtube_form_keeps_faces_the_operator_ticked() -> None:
    assert CameraForm.blank(adapter="youtube", analytics_face="1")["analytics_face"] == "1"


EARTHCAM_LINK = "https://www.earthcam.com/usa/louisiana/neworleans/bourbonstreet/?cam=bourbonstreet"


@pytest.mark.parametrize(
    "typed",
    [
        EARTHCAM_LINK,
        f"  {EARTHCAM_LINK}  ",
        "earthcam.com/usa/louisiana/neworleans/bourbonstreet?cam=bourbonstreet",
        "https://www.earthcam.com/usa/louisiana/neworleans/bourbonstreet/?x=1&cam=bourbonstreet#v",
    ],
)
def test_earthcam_page_and_cam_are_read_from_its_link(typed: str) -> None:
    assert earthcam_camera(typed) == ("usa/louisiana/neworleans/bourbonstreet", "bourbonstreet")


@pytest.mark.parametrize(
    "typed",
    [
        "https://www.earthcam.com/usa/louisiana/neworleans/bourbonstreet/",
        "https://earthcam.com.evil.example/usa/x/?cam=bourbonstreet",
        "https://example.com/usa/louisiana/?cam=bourbonstreet",
        "https://www.earthcam.com/../etc/?cam=x",
    ],
)
def test_other_earthcam_links_are_refused(typed: str) -> None:
    assert earthcam_camera(typed) is None
    with pytest.raises(ValueError, match="earthcam_link"):
        CameraForm.from_form({"id": "nola-bourbon", "adapter": "earthcam", "earthcam_link": typed})


def test_an_earthcam_form_stores_page_and_cam() -> None:
    form = CameraForm.from_form(
        {"id": "nola-bourbon", "adapter": "earthcam", "earthcam_link": EARTHCAM_LINK, **WHERE}
    )
    columns = form.to_columns()
    assert (columns["adapter"], columns["page"], columns["cam"]) == (
        "earthcam",
        "usa/louisiana/neworleans/bourbonstreet",
        "bourbonstreet",
    )
    assert "earthcam_link" not in columns
    with pytest.raises(ValueError, match="earthcam_link: required"):
        CameraForm.from_form({"id": "nola-bourbon", "adapter": "earthcam"})


def test_an_earthcam_form_starts_with_faces_off_and_police_on() -> None:
    blank = CameraForm.blank(adapter="earthcam")
    assert blank["analytics_face"] == ""
    assert blank["analytics_police"] == "1"


def test_an_unticked_police_box_turns_police_off() -> None:
    base = {"id": "nola-bourbon", "adapter": "earthcam", "earthcam_link": EARTHCAM_LINK, **WHERE}
    assert CameraForm.from_form(base).analytics_police is False
    assert CameraForm.from_form({**base, "analytics_police": "1"}).analytics_police is True


def test_the_police_badge_shows_what_the_edge_runs() -> None:
    from api.models import Camera  # noqa: PLC0415  # pylint: disable=import-outside-toplevel
    from edge.config import camera_from_registry  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    def ui(**fields: object) -> Camera:
        cam = Camera(
            id="c",
            adapter="earthcam",
            page="usa/x",
            cam="x",
            name="X",
            location="x",
            retention_days=30,
            analytics_alpr=False,
            analytics_face=False,
            source="ui",
            analytics_police=True,
            main_stream="always",
            settings={},
        )
        for key, value in fields.items():
            setattr(cam, key, value)
        return cam

    cases = [
        (ui(), True),
        (ui(analytics_police=False), False),
        (ui(main_stream="on_demand"), False),
        (ui(main_stream="on_demand", settings={"police": {"stream": "sub"}}), True),
        (ui(settings={"detection": {"enabled": False}}), False),
    ]
    for cam, runs in cases:
        assert cam.police_runs is runs, cam.edge_config()
        # The badge agrees with the edge's own reading of the same row.
        assert camera_from_registry(cam.edge_config()).analytics.police is runs
    # An edge camera's heartbeat already reports what runs.
    assert ui(source="edge", main_stream="on_demand").police_runs is True


def test_an_unticked_box_stays_unticked_when_the_form_is_shown_again() -> None:
    # A browser sends nothing for an unticked box. Filled from the defaults, police
    # came back ticked on the page that reports an error and was saved so next time.
    raw = {"id": "nola-bourbon", "adapter": "dahua", "analytics_alpr": "1"}
    assert CameraForm.flags(raw) == {
        "analytics_alpr": "1",
        "analytics_face": "",
        "analytics_police": "",
        "face_cluster_unknowns": "",
    }
    shown = CameraForm.blank(**{**raw, **CameraForm.flags(raw)})
    assert (shown["analytics_alpr"], shown["analytics_face"], shown["analytics_police"]) == (
        "1",
        "",
        "",
    )


@pytest.mark.parametrize(
    ("missing", "message"), [("location", "location: required"), ("address", "address: required")]
)
def test_a_camera_form_needs_a_location_and_a_street_address(missing: str, message: str) -> None:
    form = {"id": "gate", "adapter": "dahua", "host": "192.168.1.52", **WHERE}
    assert CameraForm.from_form(form).address == WHERE["address"]
    with pytest.raises(ValueError, match=message):
        CameraForm.from_form({**form, missing: "   "})
    with pytest.raises(ValueError, match=message):
        CameraDetailsForm.from_form({"name": "Gate", **WHERE, missing: ""})
    # How to reach the camera is asked first, as on the form.
    with pytest.raises(ValueError, match="host: required"):
        CameraForm.from_form({"id": "gate", "adapter": "dahua"})


def test_a_typed_address_is_stored_without_stray_spacing() -> None:
    form = CameraForm.from_form(
        {"id": "gate", "host": "192.168.1.52", **WHERE, "address": "  701  Bourbon St "}
    )
    assert form.address == "701 Bourbon St"
    details = CameraDetailsForm.from_form({**WHERE, "lat": "", "lon": "", "owner_id": ""})
    assert (details.lat, details.lon, details.owner_id) == (None, None, None)

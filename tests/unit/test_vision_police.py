"""Tests for police vehicle evidence: marking matches, light measurement, verdicts, tracking."""

from __future__ import annotations

from itertools import pairwise

import cv2
import numpy as np
from numpy.typing import NDArray

from edge.config import DEFAULT_MARKINGS
from vision.alpr import Box
from vision.objects import ObjectDetection
from vision.police import (
    ANY_BLUE_HUE,
    ANY_BLUE_SATURATION,
    FLASH_WINDOW,
    LAMP_BLUE_HUE,
    LAMP_SATURATION,
    LIGHTS_ONLY_SCORE,
    MAX_READS_KEPT,
    MAX_SAMPLES_KEPT,
    MAX_SHOTS,
    SHOT_GAP_S,
    STEADY_LIGHTS_SCORE,
    LightSample,
    Marking,
    Observation,
    Shot,
    TrackedVehicle,
    VehicleTracker,
    find_markings,
    fold,
    judge,
    light_sample,
    reads_inside,
    summarize_appearance,
    summarize_lights,
)
from vision.text import TextRead

MARKINGS = ("NOPD", "POLICE", "SHERIFF", "OPSO")


def _read(text: str, confidence: float = 0.9) -> TextRead:
    return TextRead(text=text, confidence=confidence, box=Box(0, 0, 10, 10))


def test_fold_turns_look_alike_digits_into_letters_and_punctuation_into_spaces() -> None:
    assert fold("n0pd") == "NOPD"
    assert fold("SHERIFF'S OFFICE") == "SHERIFF S OFFICE"
    assert fold("P0L1CE-2") == "POLICE Z"
    assert fold("  ") == ""


def test_state_police_markings_match_as_phrases() -> None:
    markings = ("LSP", "STATE POLICE", "STATE TROOPER")
    found = find_markings(
        [
            _read("LOUISIANA STATE P0LICE", 0.8),
            _read("State Troopers"),  # the last word may run on, as a one-word marking may
            _read("LSP 1234"),
            _read("STATE FARM POLICE"),  # not next to each other
            _read("POLICE STATE"),  # not in order
            _read("STATE"),
            _read("LSPX"),  # LSP is short: a whole word only
        ],
        markings,
    )
    assert [(m.marking, m.text) for m in found] == [
        ("STATE POLICE", "LOUISIANA STATE P0LICE"),
        ("STATE TROOPER", "State Troopers"),
        ("LSP", "LSP 1234"),
    ]
    # The words must be on one line: a phrase split over two reads is not read as one.
    assert not find_markings([_read("STATE"), _read("POLICE")], ["STATE POLICE"])


def test_default_markings_name_the_louisiana_state_police() -> None:
    found = find_markings([_read("LOUISIANA STATE POLICE"), _read("LSP")], DEFAULT_MARKINGS)
    assert {m.marking for m in found} == {"POLICE", "STATE POLICE", "LSP"}
    assert {m.marking for m in find_markings([_read("STATE TROOPER")], DEFAULT_MARKINGS)} == {
        "STATE TROOPER"
    }


def test_markings_match_whole_words_and_long_prefixes_only() -> None:
    found = find_markings(
        [
            _read("N0PD", 0.8),
            _read("New Orleans Police Department"),
            _read("SHERIFF'S", 0.7),
            _read("OPSO 1234"),
            _read("POLICY"),  # one letter off is not a match
            _read("NOPE"),
            _read("OPS"),  # a prefix of a short marking is not one
        ],
        MARKINGS,
    )
    assert [(m.marking, m.text) for m in found] == [
        ("NOPD", "N0PD"),
        ("POLICE", "New Orleans Police Department"),
        ("SHERIFF", "SHERIFF'S"),
        ("OPSO", "OPSO 1234"),
    ]
    assert found[0].confidence == 0.8
    assert not find_markings([_read("TAXI")], MARKINGS)
    assert not find_markings([_read("POLICE")], ["", "  "])


def _crop(blue_rows: int = 0, *, pale: bool = False) -> NDArray[np.uint8]:
    """A grey 200x400 vehicle crop with ``blue_rows`` rows of bright blue along the top."""
    image = np.full((200, 400, 3), 90, dtype=np.uint8)
    if blue_rows:
        image[:blue_rows, 100:300] = (255, 200, 150) if pale else (255, 40, 0)  # BGR
    return image


def test_light_sample_counts_saturated_blue_in_the_roof_band_only() -> None:
    dark = light_sample(_crop())
    assert dark.blue == 0.0
    assert dark.red == 0.0
    lit = light_sample(_crop(blue_rows=8), band=0.4)
    # 8 rows of 200 px in a band of 80 rows by 400 px.
    assert abs(lit.blue - (8 * 200) / (80 * 400)) < 1e-6
    assert lit.red == 0.0
    # The same blue below the band is a paint job, not a light bar.
    low = np.full((200, 400, 3), 90, dtype=np.uint8)
    low[150:, :] = (255, 40, 0)
    assert light_sample(low, band=0.4).blue == 0.0
    # Pale blue (a sky reflection) is not saturated enough.
    assert light_sample(_crop(blue_rows=8, pale=True)).blue == 0.0
    assert light_sample(np.zeros((0, 0, 3), dtype=np.uint8)) == LightSample(0.0, 0.0)


def test_light_sample_takes_the_largest_solid_patch_not_scattered_pixels() -> None:
    # Bluish pixels scattered over the band (compression noise, a windscreen, the
    # traffic behind a distant car) add up to as much as a lamp without being one.
    speckled = _crop()
    speckled[2:80:4, 2:400:4] = (255, 40, 0)  # 2000 single pixels, none touching another
    assert abs(light_sample(speckled).blue - 1 / (80 * 400)) < 1e-9
    # Two lamps: the larger one is the measure, not their sum.
    lamps = _crop()
    lamps[4:14, 60:100] = (255, 40, 0)
    lamps[4:14, 300:320] = (255, 40, 0)
    assert abs(light_sample(lamps).blue - (10 * 40) / (80 * 400)) < 1e-9
    # Blue that is saturated but no brighter than paint in daylight is not a lamp.
    paint = _crop()
    paint[:8, 100:300] = (185, 30, 0)
    assert light_sample(paint).blue == 0.0
    assert light_sample(paint, min_value=170).blue > 0.0


def _hsv(hue: int, saturation: int, value: int) -> tuple[int, int, int]:
    """The BGR pixel for an OpenCV HSV colour (hue 0 to 179)."""
    pixel = np.array([[[hue, saturation, value]]], dtype=np.uint8)
    blue, green, red = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(blue), int(green), int(red)


# Bright bluish pixels on the vehicles wrongly called police on 2026-12-07: the sky
# mirrored in a windscreen, in side glass and on a silver roof. Median, 99th
# percentile, the hue at the 99.9th percentile (docs/DECISIONS.md), and the most
# saturated. scripts/blue_pixels.py measures the same on a directory of crops.
MIRRORED_SKY = ((99, 137, 240), (105, 182, 250), (107, 149, 255), (104, 211, 230))


def test_light_sample_does_not_take_the_mirrored_sky_for_a_lamp() -> None:
    for colour in MIRRORED_SKY:
        glass = _crop()
        glass[10:60, 40:360] = _hsv(*colour)  # a windscreen full of sky: a fifth of the band
        assert light_sample(glass).blue == 0.0, colour
    # The looser test this replaced (any blue from hue 95, saturation 110) took the
    # usual ones for a lamp, and their flicker for a strobe.
    for colour in MIRRORED_SKY[:2]:
        glass = _crop()
        glass[10:60, 40:360] = _hsv(*colour)
        assert light_sample(glass, min_blue_hue=95, min_saturation=110).blue > 0.4, colour
    # A blue LED is deep and near pure, in daylight and blooming at night alike.
    for colour in ((112, 230, 255), (116, 255, 255), (120, 200, 220), (122, 160, 255)):
        lamp = _crop()
        lamp[4:14, 150:250] = _hsv(*colour)
        assert abs(light_sample(lamp).blue - (10 * 100) / (80 * 400)) < 1e-9, colour
    # Violet, the colour of a Lyft sign, and blue too washed out, are not it either.
    for colour in (
        (123, 255, 255),
        (130, 255, 255),
        (140, 255, 255),
        (116, LAMP_SATURATION - 1, 255),
    ):
        other = _crop()
        other[4:14, 150:250] = _hsv(*colour)
        assert light_sample(other).blue == 0.0, colour
    assert LAMP_BLUE_HUE == (108, 122)
    assert LAMP_SATURATION == 150


def test_light_sample_holds_each_colour_limit_at_its_edge() -> None:
    def blue(colour: tuple[int, int, int], **limits: int) -> float:
        image = _crop()
        image[4:14, 150:250] = _hsv(*colour)
        return light_sample(image, **limits).blue

    low, high = LAMP_BLUE_HUE
    # One step outside each limit is not a lamp, however pure and bright the colour.
    outside = (
        (low - 1, 255, 255),
        (high + 1, 255, 255),
        (116, LAMP_SATURATION - 1, 255),
        (116, 255, 199),
    )
    for colour in outside:
        assert blue(colour) == 0.0, colour
    for colour in ((low, 255, 255), (high, 255, 255), (116, LAMP_SATURATION, 255), (116, 255, 200)):
        assert blue(colour) > 0.0, colour
    # The limits a caller passes are held the same way.
    assert blue((100, 255, 255), min_blue_hue=100) > 0.0
    assert blue((99, 255, 255), min_blue_hue=100) == 0.0
    assert blue((121, 255, 255), max_blue_hue=120) == 0.0
    assert blue((116, 120, 255), min_saturation=120) > 0.0


def test_light_sample_also_measures_blue_of_any_shade_as_evidence() -> None:
    # What the lamp test turns away is still measured, with the test it replaced.
    for colour in MIRRORED_SKY:
        glass = _crop()
        glass[10:60, 40:360] = _hsv(*colour)
        sample = light_sample(glass)
        assert sample.blue == 0.0, colour
        assert abs(sample.any_blue - (50 * 320) / (80 * 400)) < 1e-9, colour
    # A lamp overexposed to cyan (hue 105, still saturated) is the other thing it holds.
    washed = _crop()
    washed[4:14, 150:250] = _hsv(105, 175, 255)
    assert light_sample(washed).blue == 0.0
    assert light_sample(washed).any_blue > 0.004
    # A lamp counts in both; limits wider than the old test widen the evidence with them.
    lamp = light_sample(_crop(blue_rows=8))
    assert lamp.any_blue == lamp.blue > 0.0
    faint = _crop()
    faint[4:14, 150:250] = _hsv(92, 100, 255)
    assert light_sample(faint).any_blue == 0.0
    wide = light_sample(faint, min_blue_hue=90, min_saturation=100)
    assert wide.any_blue == wide.blue > 0.0
    assert ANY_BLUE_HUE == (95, 135)
    assert ANY_BLUE_SATURATION == 110


def test_sky_flickering_on_a_roof_is_not_a_strobe_but_a_lamp_is() -> None:
    def roof(colour: tuple[int, int, int] | None) -> NDArray[np.uint8]:
        image = _crop()
        if colour is not None:
            image[4:54, 120:280] = _hsv(*colour)  # a quarter of the band: a light bar
        return image

    # Leaves moving over a parked car: the mirrored sky comes and goes every frame,
    # in each of the colours measured in turn.
    shades = [MIRRORED_SKY[(i // 2) % len(MIRRORED_SKY)] for i in range(12)]
    assert set(shades) == set(MIRRORED_SKY)
    dappled = [light_sample(roof(shades[i] if i % 2 else None)) for i in range(12)]
    summary = summarize_lights(dappled)
    assert not summary.lit
    assert summary.swings == 0
    assert not summary.flashing
    assert not judge([], summary).police
    # The record shows the colour limits are what turned it away.
    assert summary.any_blue_flashing
    assert summary.any_blue_peak > 0.004
    assert summary.to_dict()["any_blue_flashing"] is True
    assert summary.to_dict()["any_blue_peak"] == round(summary.any_blue_peak, 4)
    # A light bar doing the same is flashing blue, and police.
    strobe = [light_sample(roof((116, 240, 255) if i % 2 else None)) for i in range(12)]
    assert summarize_lights(strobe).flashing
    assert summarize_lights(strobe).any_blue_flashing
    assert judge([], summarize_lights(strobe)).reason == "lights"
    # Too few samples to flash is too few for the evidence too, and it never decides.
    assert not summarize_lights(dappled[:3]).any_blue_flashing
    assert not judge([], summarize_lights(dappled)).lights.flashing


def test_light_sample_counts_red_too() -> None:
    image = np.full((100, 100, 3), 20, dtype=np.uint8)
    image[:10, :] = (0, 0, 255)
    sample = light_sample(image, band=0.5)
    assert sample.red > 0.1
    assert sample.blue == 0.0


def test_lights_are_flashing_only_when_blue_swings_over_enough_samples() -> None:
    strobe = [LightSample(0.02, 0.0), LightSample(0.0, 0.0)] * 3
    summary = summarize_lights(strobe, min_fraction=0.004, flash_ratio=0.6, min_samples=4)
    assert summary.lit
    assert summary.flashing
    assert summary.blue_peak == 0.02
    assert summary.samples == 6
    steady = summarize_lights([LightSample(0.02, 0.0)] * 6, min_fraction=0.004)
    assert steady.lit
    assert not steady.flashing
    few = summarize_lights(strobe[:2], min_fraction=0.004, min_samples=4)
    assert few.lit
    assert not few.flashing
    faint = summarize_lights([LightSample(0.001, 0.0), LightSample(0.0, 0.0)] * 3)
    assert not faint.lit
    assert not faint.flashing
    empty = summarize_lights([])
    assert empty.samples == 0
    assert not empty.lit


def test_blue_that_changes_once_is_not_a_strobe() -> None:
    # A blue car driving out of shade into sun, or entering the frame: off, then on.
    shade_to_sun = [LightSample(b, 0.0) for b in (0.0, 0.0, 0.001, 0.02, 0.021, 0.019)]
    summary = summarize_lights(shade_to_sun, min_fraction=0.004, flash_ratio=0.6, min_samples=4)
    assert summary.lit
    assert summary.swings == 1
    assert not summary.flashing
    # Through a patch of sun and back into shade: two changes, still short of three.
    patch = [LightSample(b, 0.0) for b in (0.0, 0.02, 0.02, 0.0, 0.0)]
    assert summarize_lights(patch).swings == 2
    assert not summarize_lights(patch).flashing
    # In-between values are neither on nor off and do not count as a change.
    blurred = [LightSample(b, 0.0) for b in (0.02, 0.012, 0.02, 0.011, 0.02)]
    assert summarize_lights(blurred).swings == 0
    strobe = [LightSample(0.02, 0.0), LightSample(0.0, 0.0)] * 2
    assert summarize_lights(strobe).swings == 3
    assert summarize_lights(strobe).flashing
    assert not summarize_lights(strobe, min_swings=4).flashing
    assert summarize_lights(strobe).to_dict()["swings"] == 3
    assert summarize_lights(strobe).to_dict()["burst"] == 3


def test_a_frame_without_a_light_sample_is_a_gap_in_the_window() -> None:
    on, off = LightSample(0.3, 0.0), LightSample(0.0, 0.0)
    assert summarize_lights([on, off, None, on, off]).flashing
    spread = [on, *[None] * 10, off, *[None] * 10, on, *[None] * 10, off]
    summary = summarize_lights(spread)
    assert (summary.samples, summary.swings, summary.flashing) == (4, 3, False)
    assert summarize_lights([None] * 6).samples == 0


def test_changes_spread_over_a_long_pass_are_not_a_strobe() -> None:
    # A car followed up the street for a minute: its roof band turns blue for a
    # frame three times, far apart. Six changes in all, never three close together.
    on, off = LightSample(0.02, 0.0), LightSample(0.0, 0.0)
    long_pass = ([off] * 20 + [on]) * 3 + [off] * 20
    summary = summarize_lights(long_pass)
    assert summary.lit
    assert summary.swings == 6
    assert summary.burst == 2
    assert not summary.flashing
    # The same pass with a real strobe somewhere in it is one.
    strobing = [*long_pass, on, off, on, off]
    assert summarize_lights(strobing).burst >= 3
    assert summarize_lights(strobing).flashing
    # The window is what separates them.
    assert FLASH_WINDOW < 20
    assert summarize_lights(long_pass, window=len(long_pass)).flashing
    spaced = [on, off, off, off, off, on, off, off, off, off, on]  # changes 1, 5, 6, 10
    assert not summarize_lights(spaced, window=5).flashing
    assert summarize_lights(spaced, window=6).flashing
    # A strobe changing every frame fits a window as long as the changes it needs.
    quick = [on, off, on, off]
    assert summarize_lights(quick, min_swings=3, window=3).flashing
    assert not summarize_lights(quick, min_swings=3, window=2).flashing


def test_reads_inside_keeps_lines_centred_on_the_vehicle() -> None:
    vehicle = Box(40, 20, 440, 220)  # in the padded crop, before it was shrunk
    on_door = TextRead("NOPD", 0.9, Box(100, 50, 140, 70))  # centre (120, 60) / 0.5 = (240, 120)
    beside = TextRead("NOPD", 0.9, Box(0, 0, 16, 10))  # centre (16, 10): in the padding
    straddling = TextRead("POLICE", 0.9, Box(10, 60, 40, 80))  # centre (50, 140): on the edge
    assert reads_inside([on_door, beside, straddling], vehicle, scale=0.5) == [
        on_door,
        straddling,
    ]
    assert not reads_inside([], vehicle)


def test_a_fade_or_a_single_dip_is_not_a_strobe() -> None:
    # A blue car driving into shade: the blue share falls once and stays down.
    fade = [LightSample(b, 0.0) for b in (0.02, 0.018, 0.012, 0.006, 0.005, 0.005)]
    assert summarize_lights(fade, min_fraction=0.004, flash_ratio=0.6).lit
    assert not summarize_lights(fade, min_fraction=0.004, flash_ratio=0.6).flashing
    # A crop that grows as the car comes closer: the share rises once.
    assert not summarize_lights(fade[::-1], min_fraction=0.004, flash_ratio=0.6).flashing
    # One occluded frame in a steady run: dark once, then back.
    dip = [LightSample(b, 0.0) for b in (0.02, 0.02, 0.0, 0.02, 0.02, 0.02)]
    assert not summarize_lights(dip, min_fraction=0.004, flash_ratio=0.6).flashing
    # Two strobe cycles are enough, and noise between the levels does not break them.
    strobe = [LightSample(b, 0.0) for b in (0.02, 0.0, 0.012, 0.019, 0.001, 0.02)]
    assert summarize_lights(strobe, min_fraction=0.004, flash_ratio=0.6).flashing


def test_verdict_prefers_lettering_then_flashing_lights() -> None:
    flashing = summarize_lights([LightSample(0.3, 0.0), LightSample(0.0, 0.0)] * 3)
    steady = summarize_lights([LightSample(0.02, 0.0)] * 6)
    nothing = summarize_lights([LightSample(0.0, 0.0)] * 6)
    marks = find_markings([_read("NOPD", 0.7), _read("POLICE", 0.95), _read("NOPD", 0.8)], MARKINGS)

    lettered = judge(marks, nothing)
    assert lettered.police
    assert lettered.reason == "markings"
    assert lettered.score == 0.95
    assert lettered.markings == ("NOPD", "POLICE")

    lights = judge([], flashing)
    assert lights.police
    assert lights.reason == "lights"
    assert not lights.markings
    assert lights.to_dict()["lights"]["flashing"] is True

    paint = judge([], steady)
    assert not paint.police
    assert 0 < paint.score < lights.score
    assert judge([], nothing).score == 0.0

    # Lettering read in too few frames does not decide; flashing lights still can.
    once = judge(marks, nothing, marked_frames=1, min_marked_frames=2)
    assert not once.police
    assert not once.markings
    assert judge(marks, flashing, marked_frames=1, min_marked_frames=2).reason == "lights"
    assert judge(marks, nothing, marked_frames=2, min_marked_frames=2).reason == "markings"


def test_a_small_flashing_blue_with_no_red_is_a_ride_hail_sign_not_a_light_bar() -> None:
    # The lit Uber or Lyft sign on a dashboard: a dot that flickers and is walked in
    # front of. The peaks are those of sightings labeled "not police" in December 2026.
    for peak in (0.0087, 0.0211, 0.0428):
        sign = summarize_lights([LightSample(peak, 0.004), LightSample(0.0, 0.004)] * 4)
        assert sign.flashing
        assert sign.beacon
        assert sign.to_dict()["beacon"] is True
        verdict = judge([], sign)
        assert not verdict.police
        assert verdict.reason == "none"
        assert verdict.score == STEADY_LIGHTS_SCORE

    # A light bar and its glow over the roof: large, whatever else is lit.
    light_bar = summarize_lights([LightSample(0.2448, 0.0), LightSample(0.0, 0.0)] * 4)
    assert light_bar.flashing
    assert not light_bar.beacon
    assert judge([], light_bar).reason == "lights"

    # A marked unit seen small or from the side: little blue, but red beside it.
    marked = summarize_lights([LightSample(0.036, 0.0), LightSample(0.0, 0.27)] * 4)
    assert marked.flashing
    assert not marked.beacon
    assert judge([], marked).reason == "lights"
    # A brake light or neon in the glass is not that red.
    assert summarize_lights([LightSample(0.036, 0.0), LightSample(0.0, 0.024)] * 4).beacon
    # Nor is red that stays lit: a red car in the sun behind a flickering sign.
    red_car = summarize_lights([LightSample(0.036, 0.3), LightSample(0.0, 0.3)] * 4)
    assert red_car.flashing
    assert red_car.beacon
    assert red_car.red_swings == 0
    assert not red_car.red_flashing
    assert red_car.to_dict()["red_swings"] == 0
    assert red_car.to_dict()["red_flashing"] is False
    assert not judge([], red_car).police
    assert marked.red_swings == 7
    assert marked.red_flashing

    # Steady blue is not a beacon: the word is for a strobe turned away.
    assert not summarize_lights([LightSample(0.02, 0.0)] * 8).beacon
    # A vehicle that reads UBER or LYFT is a ride-hail car however large its blue.
    for text in ("Uber", "lyft", "UBER"):
        signs = find_markings([_read(text, 0.9)], ("UBER", "LYFT"))
        named = judge([], light_bar, signs=signs)
        assert not named.police, text
        assert named.reason == "none"
    assert not find_markings([_read("UBERTY", 0.9), _read("TUBER", 0.9)], ("UBER", "LYFT"))
    assert judge(find_markings([_read("POLICE", 0.9)], MARKINGS), light_bar, signs=signs).police
    # The words are held to lettering's standard: one frame of two needed is a misread,
    # or a ride-hail car passing in front of a unit.
    held = {"marked_frames": 0, "min_marked_frames": 2}
    assert judge([], light_bar, signs=signs, sign_frames=1, **held).police
    assert not judge([], light_bar, signs=signs, sign_frames=2, **held).police
    # Lettering decides whatever the lights are.
    marks = find_markings([_read("POLICE", 0.9)], MARKINGS)
    assert judge(
        marks, summarize_lights([LightSample(0.02, 0.0), LightSample(0.0, 0.0)] * 4)
    ).police


def test_the_light_bar_limits_are_set_by_the_caller() -> None:
    sign = [LightSample(0.03, 0.01), LightSample(0.0, 0.0)] * 4
    assert summarize_lights(sign).beacon
    assert not summarize_lights(sign, min_bar_fraction=0.0).beacon  # every strobe counts
    assert not summarize_lights(sign, min_bar_fraction=0.03).beacon
    assert not summarize_lights(sign, min_red_fraction=0.01).beacon
    assert summarize_lights(sign, min_bar_fraction=0.5, min_red_fraction=0.5).beacon


def _vehicle(x: int, label: str = "car", confidence: float = 0.9) -> ObjectDetection:
    return ObjectDetection(
        category="vehicle", label=label, confidence=confidence, box=Box(x, 300, x + 400, 500)
    )


def _observe(x: int, *, marking: bool = False, blue: float = 0.0) -> Observation:
    reads = [_read("NOPD")] if marking else [_read("4WD")]
    return Observation(
        detection=_vehicle(x),
        crop=np.random.default_rng(x).integers(0, 256, size=(200, 400, 3), dtype=np.uint8),
        reads=reads,
        markings=find_markings(reads, MARKINGS),
        light=LightSample(blue, 0.0),
    )


def test_red_that_is_lit_but_dimmed_now_and_then_is_paint_not_a_light_bar() -> None:
    # Red that comes on once, out of shade, or is dimmed once or twice by a pedestrian
    # or a pole passing in front: two changes, or four spread out, are not a strobe.
    # Only red that passes blue's own test counts beside a small flashing blue.
    shade = [LightSample(0.036, 0.0), LightSample(0.0, 0.0)] * 2
    sun = [LightSample(0.036, 0.3), LightSample(0.0, 0.3)] * 2
    passing = [LightSample(0.0, 0.0)]
    assert summarize_lights(shade + sun).red_swings == 1
    assert summarize_lights(shade + sun).beacon
    for dimmed in (sun + passing + sun, sun + shade + sun, sun + passing + sun * 4 + passing + sun):
        lights = summarize_lights(dimmed)
        assert lights.flashing
        assert lights.red_swings in (2, 4)
        assert not lights.red_flashing
        assert lights.beacon
        assert not judge([], lights).police


def test_a_sign_read_after_the_reads_are_full_still_counts() -> None:
    # A long pass past a lot of text: the reads kept stop growing at MAX_READS_KEPT,
    # but UBER read after that is kept with the signs, so its veto still applies.
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    track = TrackedVehicle(track_id=1, started_at=0.0, ended_at=0.0)
    seq = 0
    for seq in range(1, MAX_READS_KEPT + 1):
        reads = [_read(f"LINE {seq}")]
        seen = Observation(_vehicle(100), frame[:200, :400], reads, [], light=None)
        track.record(seen, frame, float(seq), seq)
    assert len(track.reads) == MAX_READS_KEPT
    for later in (seq + 1, seq + 2):
        reads = [_read("UBER", 0.8 if later % 2 else 0.9)]
        seen = Observation(
            _vehicle(100),
            frame[:200, :400],
            reads,
            [],
            light=None,
            signs=find_markings(reads, ("UBER",)),
        )
        track.record(seen, frame, float(later), later)
    assert not find_markings(track.reads, ("UBER",))
    assert track.sign_frames == 2
    assert [(s.marking, s.confidence) for s in track.signs] == [("UBER", 0.9)]
    light_bar = summarize_lights([LightSample(0.2448, 0.0), LightSample(0.0, 0.0)] * 4)
    verdict = judge(
        [],
        light_bar,
        marked_frames=0,
        min_marked_frames=2,
        signs=track.signs,
        sign_frames=track.sign_frames,
    )
    assert not verdict.police


def test_tracker_groups_a_pass_and_keeps_the_lettered_frame() -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    confirmed: list[int] = []
    tracker = VehicleTracker(
        max_missed_frames=2, min_hits=2, on_track_confirmed=lambda t: confirmed.append(t.hits)
    )
    ended = []
    xs = [100, 300, 500, 700]
    for seq, x in enumerate(xs, start=1):
        obs = _observe(x, marking=(seq == 3), blue=0.02 if seq % 2 else 0.0)
        ended += tracker.update([obs], frame, captured_at=10.0 + seq, seq=seq)
        assert tracker.active == 1
    assert confirmed == [2]
    for seq in range(5, 9):
        ended += tracker.update([], frame, captured_at=10.0 + seq, seq=seq)
    assert len(ended) == 1
    track = ended[0]
    assert track.hits == 4
    assert track.marked_frames == 1
    assert track.started_at == 11.0
    assert track.ended_at == 14.0
    assert track.label == "car"
    assert [m.marking for m in track.markings] == ["NOPD"]
    assert sorted(r.text for r in track.reads) == ["4WD", "NOPD"]  # distinct lines only
    assert [s.blue for s in track.lights] == [0.02, 0.0, 0.02, 0.0]
    assert track.best.seq == 3  # the frame the lettering was read in
    assert track.first_box == Box(100, 300, 500, 500)
    assert track.last_box == Box(700, 300, 1100, 500)
    assert tracker.active == 0


def test_tracker_drops_single_frame_detections_and_flushes_the_rest() -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    tracker = VehicleTracker(max_missed_frames=3, min_hits=2)
    tracker.update([_observe(100)], frame, captured_at=1.0, seq=1)
    tracker.update([_observe(140)], frame, captured_at=1.2, seq=2)
    tracker.update([_observe(2000)], frame, captured_at=1.4, seq=3)  # a second car, seen once
    ended = tracker.flush()
    assert [t.hits for t in ended] == [2]
    assert tracker.active == 0


def test_a_new_vehicle_never_joins_the_track_of_one_that_just_left() -> None:
    # Norfair frees an ended object and creates new ones in the same update;
    # the tracker holds each object so a new vehicle cannot reuse a freed id.
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    tracker = VehicleTracker(max_missed_frames=1, min_hits=2)
    ended = []
    seq = 0
    for round_ in range(30):
        x = 100 if round_ % 2 == 0 else 1800  # each vehicle far from the last
        for _ in range(3):
            seq += 1
            ended += tracker.update([_observe(x)], frame, captured_at=float(seq), seq=seq)
        # Two empty frames: the next vehicle arrives in the very update that
        # frees the last one's object, which is when an id can be reused.
        for _ in range(2):
            seq += 1
            ended += tracker.update([], frame, captured_at=float(seq), seq=seq)
    ended += tracker.flush()
    assert len(ended) == 30
    assert all(t.hits == 3 for t in ended)
    assert all(t.first_box == t.last_box for t in ended)  # one vehicle each, never two


def test_a_vehicle_arriving_as_another_leaves_gets_a_track_of_its_own() -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    tracker = VehicleTracker(max_missed_frames=1, min_hits=2)
    ended = []
    ended += tracker.update([_observe(100, marking=True)], frame, captured_at=1.0, seq=1)
    ended += tracker.update([_observe(120, marking=True)], frame, captured_at=2.0, seq=2)
    # The first car is gone; a second appears far away on the frames it dies on.
    for seq in range(3, 7):
        ended += tracker.update([_observe(2000)], frame, captured_at=float(seq), seq=seq)
    ended += tracker.flush()
    assert [(t.started_at, t.hits) for t in ended] == [(1.0, 2), (3.0, 4)]
    assert [m.marking for m in ended[0].markings] == ["NOPD"]
    assert ended[0].marked_frames == 2
    assert not ended[1].markings  # nothing read on the first car carries over


def test_a_vehicle_too_small_to_measure_adds_no_light_sample() -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    tracker = VehicleTracker(max_missed_frames=1, min_hits=2)
    for seq in (1, 2, 3):
        obs = _observe(100 + 20 * seq, blue=0.02)
        if seq == 2:
            obs = Observation(obs.detection, obs.crop, obs.reads, obs.markings, light=None)
        tracker.update([obs], frame, captured_at=float(seq), seq=seq)
    (track,) = tracker.flush()
    assert track.hits == 3
    assert [s.blue for s in track.lights] == [0.02, 0.02]


def test_a_long_pass_keeps_one_marking_per_word_and_the_latest_samples() -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    tracker = VehicleTracker(max_missed_frames=1, min_hits=2)
    for seq in range(1, MAX_SAMPLES_KEPT + 31):
        obs = _observe(100, marking=True, blue=0.02 if seq % 2 else 0.0)
        best = seq == 50
        obs = Observation(
            obs.detection,
            obs.crop,
            obs.reads,
            [Marking("NOPD", "NOPD", 0.99 if best else 0.9)],
            obs.light,
            appearance=float(seq),
        )
        tracker.update([obs], frame, captured_at=float(seq), seq=seq)
    (track,) = tracker.flush()
    assert track.hits == MAX_SAMPLES_KEPT + 30
    assert track.marked_frames == MAX_SAMPLES_KEPT + 30
    assert [(m.marking, m.confidence) for m in track.markings] == [("NOPD", 0.99)]
    assert len(track.lights) == MAX_SAMPLES_KEPT
    assert list(track.appearance) == [float(s) for s in range(31, MAX_SAMPLES_KEPT + 31)]
    assert judge(track.markings, summarize_lights(track.lights), marked_frames=2).score == 0.99


def test_appearance_is_judged_by_the_median_over_enough_crops() -> None:
    looks = summarize_appearance([0.95, 0.2, 0.97], threshold=0.9, min_samples=2)
    assert looks.matched
    assert looks.score == 0.95
    assert looks.peak == 0.97
    assert looks.samples == 3
    assert summarize_appearance([0.95, 0.2, 0.3], threshold=0.9).score == 0.3
    assert not summarize_appearance([0.95, 0.2, 0.3], threshold=0.9).matched
    one = summarize_appearance([0.99], threshold=0.9, min_samples=2)
    assert one.peak == 0.99
    assert not one.matched  # a single frame never decides
    assert summarize_appearance([0.99], threshold=0.9, min_samples=1).matched
    none = summarize_appearance([])
    assert none.samples == 0
    assert not none.matched
    assert none.to_dict() == {"score": 0.0, "peak": 0.0, "samples": 0, "matched": False}


def test_looks_alone_never_make_a_police_vehicle() -> None:
    nothing = summarize_lights([LightSample(0.0, 0.0)] * 6)
    flashing = summarize_lights([LightSample(0.3, 0.0), LightSample(0.0, 0.0)] * 3)
    steady = summarize_lights([LightSample(0.02, 0.0)] * 6)
    lookalike = summarize_appearance([0.96, 0.94], threshold=0.9)
    civilian = summarize_appearance([0.3, 0.5], threshold=0.9)
    marks = find_markings([_read("NOPD", 0.7)], MARKINGS)

    # However much it looks like a unit: no word read, no flashing blue, not police.
    looks = judge([], nothing, lookalike)
    assert not looks.police
    assert looks.reason == "none"
    assert looks.score == 0.0
    assert looks.appearance is lookalike
    assert not looks.markings
    assert looks.to_dict()["appearance"] == lookalike.to_dict()
    # Nor do looks plus steady blue, or plus a word read in too few frames.
    assert not judge([], steady, lookalike).police
    assert not judge(marks, nothing, lookalike, marked_frames=1, min_marked_frames=2).police

    # Lettering and flashing lights decide, with the looks recorded beside them.
    assert judge(marks, nothing, lookalike).reason == "markings"
    assert judge(marks, nothing, lookalike).score == 0.7
    lights = judge([], flashing, lookalike)
    assert lights.reason == "lights"
    assert lights.score == LIGHTS_ONLY_SCORE
    assert lights.appearance is lookalike  # recorded as evidence whatever decided

    # Below the threshold it is the same: steady blue keeps its score, no verdict.
    plain = judge([], steady, civilian)
    assert not plain.police
    assert plain.reason == "none"
    assert plain.score == 0.3
    assert plain.appearance is civilian
    # Without the signal the record says so.
    assert judge([], nothing).appearance is None
    assert judge([], nothing).to_dict()["appearance"] is None


def _shot(x: int, detail: int, *, marking: bool = False, confidence: float = 0.9) -> Observation:
    """A vehicle at ``x`` whose crop has finer texture the smaller ``detail`` is."""
    cells = np.random.default_rng(1).integers(0, 256, size=(200 // detail, 400 // detail, 1))
    pixels = np.kron(cells, np.ones((detail, detail, 3))).astype(np.uint8)
    reads = [_read("NOPD")] if marking else []
    return Observation(
        detection=_vehicle(x, confidence=confidence),
        crop=pixels,
        reads=reads,
        markings=find_markings(reads, MARKINGS),
        light=None,
    )


def _pass(shots: list[tuple[float, Observation]]) -> TrackedVehicle:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    tracker = VehicleTracker(max_missed_frames=2, min_hits=2)
    for seq, (at, obs) in enumerate(shots, start=1):
        tracker.update([obs], frame, captured_at=at, seq=seq)
    (track,) = tracker.flush()
    return track


def test_the_best_picture_is_the_sharpest_view_and_the_others_are_other_moments() -> None:
    # Frames 0.25 s apart, most of them smeared; sharp ones at 0.75 s, 1.0 s and 2.25 s.
    detail = {3: 2, 4: 4, 9: 5}
    track = _pass(
        [(seq * 0.25, _shot(300 + 40 * seq, detail.get(seq, 40))) for seq in range(1, 13)]
    )
    assert track.best.seq == 3
    others = track.alternates
    # The next sharpest frame is a quarter second from the best: the same view, so not
    # kept. The pictures kept are at least a second apart, best first.
    assert others[0].seq == 9
    assert 4 not in [s.seq for s in others]
    assert 1 <= len(others) <= MAX_SHOTS - 1
    assert [s.quality for s in others] == sorted((s.quality for s in others), reverse=True)
    times = sorted([track.best.captured_at, *(s.captured_at for s in others)])
    assert all(later - earlier >= SHOT_GAP_S for earlier, later in pairwise(times))


def test_a_long_pass_keeps_only_its_best_pictures() -> None:
    # The same view twenty times, the detector surer of each than of the one before.
    track = _pass([(float(seq), _shot(300, 5, confidence=seq / 20)) for seq in range(1, 21)])
    assert track.best.seq == 20
    assert [s.seq for s in track.alternates] == [19, 18, 17]


def test_a_vehicle_cut_by_the_frames_edge_is_not_the_picture_to_show() -> None:
    entering = _shot(0, 4)  # its box starts at the frame's left edge
    whole = _shot(600, 5)  # a little less sharp, all of it in view
    track = _pass([(1.0, entering), (2.5, whole)])
    assert track.best.seq == 2
    assert [s.seq for s in track.alternates] == [1]


def test_the_frame_the_lettering_was_read_in_beats_a_somewhat_sharper_one() -> None:
    track = _pass([(1.0, _shot(300, 4)), (2.5, _shot(340, 5, marking=True))])
    assert track.best.seq == 2


def test_only_the_subject_inside_a_padded_crop_is_ranked() -> None:
    def padded(x: int, *, sharp: bool) -> Observation:
        seen = _shot(x, 4 if sharp else 40)
        busy = np.random.default_rng(2).integers(0, 256, size=(280, 480, 3), dtype=np.uint8)
        image = np.full((280, 480, 3), 90, dtype=np.uint8) if sharp else busy
        image[40:240, 40:440] = seen.crop
        return Observation(seen.detection, image, [], [], light=None, subject=Box(40, 40, 440, 240))

    # A smeared vehicle in front of a busy background, then a sharp one in front of a wall.
    track = _pass([(1.0, padded(300, sharp=False)), (2.5, padded(340, sharp=True))])
    assert track.best.seq == 2


def test_two_shots_of_the_same_frame_compare_by_identity() -> None:
    detection = ObjectDetection("vehicle", "car", 0.9, Box(0, 0, 4, 4))
    pixels = np.zeros((4, 4, 3), dtype=np.uint8)
    one = Shot(detection, 7, 1.0, pixels, 2.0)
    other = Shot(detection, 7, 1.0, pixels.copy(), 2.0)
    # The generated equality reached the crop and raised on the array's truth value.
    assert one != other
    assert one in [one]
    assert other not in [one]

"""Tests for the police appearance signal: head, preprocessing, pinning, fetching, real model."""

# pylint: disable=redefined-outer-name

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from numpy.typing import NDArray

from edge import cli
from edge.config import DahuaCameraConfig
from edge.models import fetch_model, needed_models
from vision.appearance import (
    DEFAULT_MODEL,
    EMBEDDING_DIM,
    MODELS,
    ClipAppearance,
    ClipImageEmbedder,
    LinearHead,
    ModelFileError,
    ModelSpec,
    bundled_head_path,
    extract_image_branch,
    prepare,
    sha256_of,
    verify_model_file,
)

SPEC = MODELS[DEFAULT_MODEL]


def _unit(seed: int) -> NDArray[np.float32]:
    vector = np.random.default_rng(seed).standard_normal(EMBEDDING_DIM).astype(np.float32)
    return vector / np.linalg.norm(vector)


def test_linear_head_round_trips_and_scores_like_a_sigmoid(tmp_path: Path) -> None:
    weight = _unit(1)
    head = LinearHead(weight=weight, bias=-1.0, scale=100.0, meta={"model": "m", "kind": "trained"})
    assert head.probability(weight) == pytest.approx(1 / (1 + np.exp(-(100.0 - 1.0))))
    assert head.probability(-weight) < 1e-20  # the logit is clamped at -60
    assert head.probability(np.zeros(EMBEDDING_DIM, np.float32)) == pytest.approx(1 / (1 + np.e))
    # Huge logits do not overflow.
    assert LinearHead(weight * 1e6, 0.0, 1e6, {}).probability(weight) == 1.0
    path = tmp_path / "head.npz"
    head.save(path)
    loaded = LinearHead.load(path)
    assert np.array_equal(loaded.weight, weight)
    assert loaded.bias == -1.0
    assert loaded.scale == 100.0
    assert loaded.model == "m"
    assert loaded.kind == "trained"
    bad = tmp_path / "bad.npz"
    np.savez(bad, weight=np.zeros(3, np.float32), bias=0.0, scale=1.0, meta=json.dumps({}))
    with pytest.raises(ValueError, match="shape"):
        LinearHead.load(bad)


def test_bundled_zero_shot_head_matches_the_default_model() -> None:
    head = LinearHead.load(bundled_head_path(DEFAULT_MODEL))
    assert head.model == DEFAULT_MODEL
    assert head.kind == "zero-shot"
    assert head.scale == 100.0
    assert head.bias == 0.0
    assert head.weight.shape == (EMBEDDING_DIM,)
    assert "a photo of a police car" in head.meta["police_prompts"]  # type: ignore[operator]
    assert "a photo of a private car" in head.meta["other_prompts"]  # type: ignore[operator]
    with pytest.raises(FileNotFoundError):
        LinearHead.load(bundled_head_path("no-such-model"))


def test_prepare_keeps_the_full_height_and_normalises() -> None:
    wide = np.zeros((100, 300, 3), dtype=np.uint8)
    wide[:10, :] = (255, 0, 0)  # a blue roof line (BGR)
    wide[:, :20] = (0, 0, 255)  # a red nose that the centre crop trims away
    tensor = prepare(wide, SPEC)
    assert tensor.shape == (1, 3, SPEC.input_size, SPEC.input_size)
    assert tensor.dtype == np.float32
    # Top rows are blue: the blue channel (index 2 in RGB) sits far above the mean, red below.
    assert tensor[0, 2, 0, 100] > 1.5
    assert tensor[0, 0, 0, 100] < -1.0
    # Nothing red survives the trim.
    assert tensor[0, 0].max() < 1.0
    tall = prepare(np.full((300, 100, 3), 128, np.uint8), SPEC)
    assert tall.shape == tensor.shape
    plain = ModelSpec(**{**SPEC.__dict__, "normalize": False})
    unnormalised = prepare(np.full((50, 50, 3), 255, np.uint8), plain)
    assert unnormalised.min() == unnormalised.max() == 1.0


def test_verify_model_file_names_what_is_wrong(tmp_path: Path) -> None:
    missing = tmp_path / SPEC.file
    with pytest.raises(ModelFileError, match=r"missing.*edge fetch-models"):
        verify_model_file(SPEC, missing)
    missing.write_bytes(b"not a model")
    with pytest.raises(ModelFileError, match="bytes, expected"):
        verify_model_file(SPEC, missing)
    missing.write_bytes(b"x" * SPEC.size)
    with pytest.raises(ModelFileError, match="hashes to"):
        verify_model_file(SPEC, missing)
    with pytest.raises(ModelFileError):
        ClipImageEmbedder(SPEC, missing)
    with pytest.raises(ValueError, match="image-only"):
        extract_image_branch(ModelSpec(**{**SPEC.__dict__, "extract": None}), missing, missing)


class _Embedder:
    spec = SPEC

    def __init__(self) -> None:
        self.model_versions = {"appearance_encoder": SPEC.name}

    def embed(self, image: NDArray[np.uint8]) -> NDArray[np.float32]:  # pylint: disable=unused-argument
        return _unit(2)


def test_clip_appearance_refuses_a_head_for_another_encoder() -> None:
    head = LinearHead(
        _unit(2), 0.0, 100.0, {"model": "other-model", "kind": "zero-shot", "id": "x"}
    )
    with pytest.raises(ValueError, match="computed for 'other-model'"):
        ClipAppearance(_Embedder(), head)  # type: ignore[arg-type]
    fitting = LinearHead(_unit(2), 0.0, 100.0, {"model": SPEC.name, "kind": "zero-shot", "id": "x"})
    backend = ClipAppearance(_Embedder(), fitting)  # type: ignore[arg-type]
    assert backend.score(np.zeros((10, 10, 3), np.uint8)) == 1.0
    assert backend.score(np.zeros((0, 0, 3), np.uint8)) == 0.0
    assert backend.model_versions["appearance_head"] == "zero-shot:x"


# --- fetching -------------------------------------------------------------------------------


def _tiny_combined_graph() -> bytes:
    """A CLIP-shaped graph small enough to serve from a test: text and image branches."""
    from onnx import TensorProto, helper  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    pixels = helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, ["n", 3, 4, 4])
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["n", 7])
    mask = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["n", 7])
    image_out = helper.make_tensor_value_info("image_embeds", TensorProto.FLOAT, ["n", 48])
    text_out = helper.make_tensor_value_info("text_embeds", TensorProto.FLOAT, ["n", 7])
    image_branch = helper.make_node("Flatten", ["pixel_values"], ["image_embeds"], axis=1)
    masked = helper.make_node("Mul", ["input_ids", "attention_mask"], ["masked"])
    text_branch = helper.make_node("Cast", ["masked"], ["text_embeds"], to=TensorProto.FLOAT)
    graph = helper.make_graph(
        [image_branch, masked, text_branch], "tiny-clip", [pixels, ids, mask], [image_out, text_out]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return bytes(model.SerializeToString())


@pytest.fixture
def tiny_spec(tmp_path: Path) -> tuple[ModelSpec, bytes]:
    source = _tiny_combined_graph()
    src_path = tmp_path / "source.onnx"
    src_path.write_bytes(source)
    draft = ModelSpec(
        **{
            **SPEC.__dict__,
            "name": "tiny-test",
            "file": "tiny-test-image.onnx",
            "url": "https://models.example/tiny.onnx",
            "source_sha256": sha256_of(src_path),
            "source_size": len(source),
        }
    )
    extracted = tmp_path / "extracted.onnx"
    extract_image_branch(draft, src_path, extracted)
    spec = ModelSpec(
        **{**draft.__dict__, "sha256": sha256_of(extracted), "size": extracted.stat().st_size}
    )
    return spec, source


def _serving(payload: bytes, hits: list[str]) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        hits.append(str(request.url))
        return httpx.Response(200, content=payload)

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_fetch_model_downloads_verifies_extracts_and_is_idempotent(
    tmp_path: Path, tiny_spec: tuple[ModelSpec, bytes]
) -> None:
    spec, payload = tiny_spec
    target = tmp_path / "models" / spec.file
    hits: list[str] = []
    with _serving(payload, hits) as client:
        assert fetch_model(spec, target, client=client) is True
        verify_model_file(spec, target)  # the image branch, hashed as pinned
        assert target.stat().st_size == spec.size < len(payload)
        assert not list(target.parent.glob("tmp*"))  # scratch cleaned up
        assert fetch_model(spec, target, client=client) is False  # present and intact: no fetch
        assert hits == [spec.url]
        target.write_bytes(b"tampered")
        assert fetch_model(spec, target, client=client) is True
        assert len(hits) == 2
        verify_model_file(spec, target)
    # Something else at the URL is refused and nothing is left behind.
    other = tmp_path / "other" / spec.file
    with _serving(payload + b"!", []) as client, pytest.raises(ModelFileError, match="larger"):
        fetch_model(spec, other, client=client)
    assert not other.exists()
    with (
        _serving(payload[:-1], []) as client,
        pytest.raises(ModelFileError, match="not kept"),
    ):
        fetch_model(spec, other, client=client)
    assert not other.exists()
    # An image-only pin is kept as downloaded.
    plain = ModelSpec(
        **{
            **spec.__dict__,
            "extract": None,
            "sha256": spec.source_sha256,
            "size": spec.source_size,
        }
    )
    with _serving(payload, []) as client:
        assert fetch_model(plain, tmp_path / "plain.onnx", client=client)
    assert (tmp_path / "plain.onnx").read_bytes() == payload


def test_needed_models_and_the_fetch_models_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def camera(cid: str, *, police: bool, looks: bool, models_dir: str = "models") -> object:
        return DahuaCameraConfig(
            id=cid,
            adapter="dahua",
            host="h",
            analytics={"alpr": False, "face": False, "police": police},  # type: ignore[arg-type]
            police={"appearance": {"enabled": looks, "models_dir": models_dir}},  # type: ignore[arg-type]
        )

    cameras = [
        camera("a", police=True, looks=True),
        camera("b", police=True, looks=True),  # same file as a
        camera("c", police=True, looks=False),
        camera("d", police=False, looks=True),  # police analytics off: not needed
        camera("e", police=True, looks=True, models_dir="/elsewhere"),
    ]
    needed = needed_models(cameras)  # type: ignore[arg-type]
    assert sorted(needed) == [Path("/elsewhere") / SPEC.file, Path("models") / SPEC.file]
    assert set(needed.values()) == {SPEC}

    config = tmp_path / "edge.yaml"
    config.write_text(
        f"agent: {{data_dir: '{tmp_path / 'data'}'}}\napi: null\ncameras:\n"
        "  - {id: c, adapter: dahua, host: h, analytics: {police: true}}\n"
    )
    assert cli.main(["fetch-models", "--config", str(config)]) == 0
    assert "nothing to fetch" in capsys.readouterr().err

    config.write_text(
        f"agent: {{data_dir: '{tmp_path / 'data'}'}}\napi: null\ncameras:\n"
        "  - {id: c, adapter: dahua, host: h, analytics: {police: true},\n"
        f"     police: {{appearance: {{enabled: true, models_dir: '{tmp_path / 'm'}'}}}}}}\n"
    )
    calls: list[Path] = []

    def fake_fetch(spec: ModelSpec, path: Path, *, client: object = None) -> bool:  # pylint: disable=unused-argument
        calls.append(path)
        return True

    monkeypatch.setattr(cli, "fetch_model", fake_fetch)
    assert cli.main(["fetch-models", "--config", str(config)]) == 0
    assert calls == [tmp_path / "m" / SPEC.file]
    assert "fetched" in capsys.readouterr().err

    def failing(spec: ModelSpec, path: Path, *, client: object = None) -> bool:  # pylint: disable=unused-argument
        msg = "download is 3 bytes"
        raise ModelFileError(msg)

    monkeypatch.setattr(cli, "fetch_model", failing)
    assert cli.main(["fetch-models", "--config", str(config)]) == 1
    assert "download is 3 bytes" in capsys.readouterr().err
    assert cli.main(["fetch-models", "--config", str(tmp_path / "none.yaml")]) == 2


# --- the real encoder -----------------------------------------------------------------------


def _rendered_vehicle(*, police: bool) -> NDArray[np.uint8]:
    """A side-on SUV silhouette; the police one gets a light bar, lettering and a push bar."""
    image = np.full((240, 480, 3), (120, 140, 150), np.uint8)
    image[150:, :] = (70, 70, 70)
    body = (20, 20, 20)
    cv2.rectangle(image, (40, 90), (440, 200), body, -1)
    cv2.rectangle(image, (110, 50), (370, 95), body, -1)
    cv2.rectangle(image, (125, 58), (235, 92), (90, 70, 40), -1)
    cv2.rectangle(image, (250, 58), (355, 92), (90, 70, 40), -1)
    cv2.circle(image, (120, 200), 28, (10, 10, 10), -1)
    cv2.circle(image, (360, 200), 28, (10, 10, 10), -1)
    if police:
        cv2.rectangle(image, (150, 36), (240, 50), (255, 60, 0), -1)
        cv2.rectangle(image, (240, 36), (330, 50), (0, 0, 255), -1)
        cv2.putText(
            image,
            "POLICE",
            (150, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (255, 255, 255),
            4,
            cv2.LINE_AA,
        )
        cv2.rectangle(image, (430, 120), (460, 200), (30, 30, 30), -1)
    return image


@pytest.fixture(scope="module")
def encoder() -> ClipImageEmbedder:
    """The pinned encoder from ``models/`` (or ``LECHUZA_MODELS_DIR``), else from the cache."""
    path = Path(os.environ.get("LECHUZA_MODELS_DIR", "models")) / SPEC.file
    if not path.is_file():
        path = Path.home() / ".cache" / "lechuza" / "models" / SPEC.file
        try:
            fetch_model(SPEC, path)
        except (httpx.HTTPError, OSError, ModelFileError) as exc:  # pragma: no cover - offline
            pytest.skip(f"appearance encoder not available: {exc}")
    return ClipImageEmbedder(SPEC, path, threads=2)


def test_real_encoder_tells_a_rendered_police_suv_from_a_plain_one(
    encoder: ClipImageEmbedder,
) -> None:
    backend = ClipAppearance(encoder, LinearHead.load(bundled_head_path(DEFAULT_MODEL)))
    marked = backend.score(_rendered_vehicle(police=True))
    plain = backend.score(_rendered_vehicle(police=False))
    assert 0.0 <= plain < 0.5 < marked <= 1.0
    assert marked - plain > 0.5
    embedding = encoder.embed(_rendered_vehicle(police=True))
    assert embedding.shape == (EMBEDDING_DIM,)
    assert embedding.dtype == np.float32
    assert np.linalg.norm(embedding) == pytest.approx(1.0, abs=1e-4)
    assert np.array_equal(embedding, encoder.embed(_rendered_vehicle(police=True)))
    assert backend.model_versions["appearance_encoder"] == DEFAULT_MODEL
    assert backend.model_versions["onnxruntime"] != "unknown"
    assert backend.score(np.zeros((0, 0, 3), np.uint8)) == 0.0

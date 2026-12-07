"""ONNX Runtime session options: capped threads, no spinning."""

from __future__ import annotations

from edge.config import AlprConfig, DetectionConfig, FaceConfig
from vision.onnx import session_options


def test_capped_sessions_use_few_threads_and_do_not_spin() -> None:
    options = session_options(3)
    assert options.intra_op_num_threads == 3
    assert options.inter_op_num_threads == 1
    assert options.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert options.get_session_config_entry("session.inter_op.allow_spinning") == "0"


def test_zero_keeps_onnx_runtime_defaults() -> None:
    assert session_options(0) is None


def test_every_model_defaults_to_two_threads() -> None:
    assert AlprConfig().onnx_threads == 2
    assert DetectionConfig().onnx_threads == 2
    assert FaceConfig().onnx_threads == 2

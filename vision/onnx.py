"""ONNX Runtime session options shared by the detectors.

Each camera runs three models (objects, plates, faces), and by default every
ONNX Runtime session starts one intra-op thread per core and spins those
threads while idle. Several sessions on one host then oversubscribe the CPU:
on a 12-core VM the edge sat at 1195% CPU while object detection took 254 ms,
against 72 ms when it ran on 2 cores. Capping each session's threads and
letting idle threads sleep removes the contention.
"""

from __future__ import annotations

from typing import Any


def session_options(threads: int) -> Any:  # noqa: ANN401 - onnxruntime.SessionOptions, imported lazily
    """Options for one CPU session: ``threads`` intra-op threads, sequential, no spinning.

    ``threads`` of 0 or less returns ``None``, which keeps ONNX Runtime's
    defaults (one thread per core, spinning).
    """
    if threads <= 0:
        return None
    # Imported here so vision/ loads where onnxruntime is not installed (the API image).
    import onnxruntime as ort  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options

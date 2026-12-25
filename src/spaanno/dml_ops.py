"""Small strict DirectML graphs. No provider substitution or silent CPU nodes."""
from __future__ import annotations
from threading import RLock
import numpy as np

# An ORT-DML session may not accept concurrent Run calls. Different modules
# acquire the same lock when they share a session.
LOCK = RLock()


def session(blob, *, profile=None):
    import onnxruntime as ort
    if 'DmlExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('DirectML execution provider unavailable')
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    if profile:
        opts.profile_file_prefix = str(profile)
        opts.enable_profiling = True
    s = ort.InferenceSession(blob, sess_options=opts, providers=['DmlExecutionProvider'])
    s.disable_fallback()
    if s.get_providers()[0] != 'DmlExecutionProvider':
        raise RuntimeError('DirectML assignment failed')
    return s


def to_device(value):
    import onnxruntime as ort
    x = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(value), 'dml', 0)
    if x.device_name().lower() != 'dml':
        raise RuntimeError('Expected DirectML device memory')
    return x


def empty(shape):
    import onnxruntime as ort
    return ort.OrtValue.ortvalue_from_shape_and_type(list(shape), np.float32, 'dml', 0)

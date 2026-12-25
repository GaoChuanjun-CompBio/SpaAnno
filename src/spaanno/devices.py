"""Run-scoped device policy, precision guard and execution receipts.

Device probes perform work, not just driver enumeration. Explicit choices never
silently change devices. An automatic retry starts from the original inputs.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import gc
import os
import sys
import time
import warnings

OPTIONS = ('auto', 'cuda', 'directml', 'cpu')
_SCOPE = ContextVar('spaanno_execution', default=None)
_VERBOSE = ContextVar('spaanno_cli_events', default=False)


@contextmanager
def cli_events():
    token = _VERBOSE.set(True)
    try:
        yield
    finally:
        _VERBOSE.reset(token)


class DeviceError(RuntimeError):
    """Acceleration is unavailable or a device operation failed."""


def current():
    r = _SCOPE.get()
    return r['selected'] if r is not None else 'cpu'


def active():
    return _SCOPE.get() is not None


def receipt():
    r = _SCOPE.get()
    return {} if r is None else r


def note(stage, **detail):
    if active():
        receipt()['stages'].append(dict(stage=stage, **detail))


def _brief(e):
    # ORT exceptions may contain long messages or absolute build paths.
    return f'{type(e).__name__}: {str(e).strip().splitlines()[0][:240] if str(e).strip() else "failed"}'


def _probe_cuda():
    import torch
    if not torch.cuda.is_available():
        raise DeviceError('PyTorch CUDA is not available')
    device = torch.cuda.current_device()
    with torch.no_grad():
        t = torch.ones((16, 16), device='cuda', dtype=torch.float32)
        if (t @ t)[0, 0].item() != 16:
            raise DeviceError('CUDA matrix probe failed')
    return torch.cuda.get_device_name(device)


def _probe_dml():
    if sys.platform != 'win32':
        raise DeviceError('DirectML requires Windows')
    import numpy as np
    import onnxruntime as ort
    from onnx import TensorProto, helper
    from . import dml_ops
    T = lambda n: helper.make_tensor_value_info(n, TensorProto.FLOAT, [16, 16])
    g = helper.make_graph([helper.make_node('MatMul', ['a', 'b'], ['c'])],
                          'spaanno_probe', [T('a'), T('b')], [T('c')])
    blob = helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)], ir_version=9)
    s = dml_ops.session(blob.SerializeToString())
    a = dml_ops.to_device(np.ones((16, 16), np.float32))
    b = dml_ops.empty((16, 16))
    io = s.io_binding()
    io.bind_ortvalue_input('a', a)
    io.bind_ortvalue_input('b', a)
    io.bind_ortvalue_output('c', b)
    s.run_with_iobinding(io)
    if not np.all(b.numpy() == 16):
        raise DeviceError('DirectML matrix probe failed')
    return 'DirectML adapter 0 (onnxruntime ' + ort.__version__ + ')'


@lru_cache(maxsize=12)
def _probe(device, pid):
    if device == 'cuda':
        return _probe_cuda()
    if device == 'directml':
        return _probe_dml()
    return 'Host CPU'


def candidates(request):
    if request == 'auto':
        return ('cuda', 'directml', 'cpu') if sys.platform == 'win32' else ('cuda', 'cpu')
    if request not in (*OPTIONS[1:], 'fast-cpu'):
        raise ValueError(f'Unknown backend {request!r}')
    return (request,)


def inspect_devices():
    """Return real FP32 multiply test results for all available backends."""
    out = {}
    for d in ('cuda', 'directml', 'cpu'):
        try:
            out[d] = dict(usable=True, device=_probe(d, os.getpid()))
        except Exception as e:
            out[d] = dict(usable=False, reason=_brief(e))
    out['auto'] = next(k for k in candidates('auto') if out[k]['usable'])
    return out


@contextmanager
def _precision(device):
    if device != 'cuda':
        yield
        return
    import torch
    prior = torch.get_float32_matmul_precision()
    prior_tf = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prior_tf
        torch.set_float32_matmul_precision(prior)


def _device_failure(e):
    if isinstance(e, DeviceError) or type(e).__module__.startswith('onnxruntime.'):
        return True
    if isinstance(e, MemoryError):
        return True
    if isinstance(e, (RuntimeError, OSError, ArithmeticError, ImportError)):
        return any(s in str(e).lower() for s in
                   ('cuda', 'directml', 'dml_', 'd3d12', 'dxgi', 'onnx', 'cublas', 'cudnn',
                    'hipblas', 'no kernel image', 'privateuseone', 'accelerator warm start',
                    'unable to certify the nonnegative regression'))
    return False


def execute(request, stage, fn):
    """Run fn() and return its result and receipt. Retry only device errors."""
    if active():
        if request not in ('auto', current()):
            raise ValueError('A nested call cannot change the active backend')
        return fn(), receipt()
    skipped = []
    for dev in candidates(request):
        started = time.perf_counter()
        try:
            name = _probe(dev, os.getpid())
        except Exception as e:
            if request != 'auto':
                raise DeviceError(f'Cannot start {dev}: {_brief(e)}') from e
            skipped.append(dict(backend=dev, where='probe', reason=_brief(e)))
            continue
        info = dict(stage=stage, requested=request, selected=dev, device=name,
                    skipped=skipped, stages=[])
        if _VERBOSE.get():
            print(f'[SpaAnno] {stage}: {request} -> {dev} ({name})', file=sys.stderr, flush=True)
            if dev == 'cpu' and skipped:
                for item in skipped:
                    print(f'[SpaAnno] Skipped {item["backend"]}: {item["reason"]}',
                          file=sys.stderr, flush=True)
        tk = _SCOPE.set(info)
        try:
            with _precision(dev):
                value = fn()
            info['elapsed_s'] = round(time.perf_counter() - started, 6)
            return value, info
        except Exception as exc:
            if request != 'auto' or dev not in ('directml', 'cuda') or not _device_failure(exc):
                raise
            skipped.append(dict(backend=dev, where=stage, reason=_brief(exc)))
            warnings.warn(f'{dev} failed during {stage}. Restarting on next backend. '
                          + _brief(exc), RuntimeWarning, stacklevel=2)
        finally:
            _SCOPE.reset(tk)
        gc.collect()
        if dev == 'cuda':
            import torch
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass
    raise DeviceError('No usable execution backend')

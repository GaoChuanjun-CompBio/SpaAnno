"""Export an in-memory DirectML forward pass for portable CPU checkpoints."""
from __future__ import annotations
import io
import inspect
import warnings

import numpy as np
import torch
from . import dml_ops, devices


class Head(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, data):
        return self.net.forward_pseudo(data)['type_logits']


def predict_logits(net, data, batch_size):
    size = min(batch_size, len(data))
    host = np.zeros((size, data.shape[1]), dtype=np.float32)
    buf = io.BytesIO()
    opts = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    with torch.no_grad(), torch.random.fork_rng(devices=[]), warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        torch.onnx.export(Head(net).eval(), torch.from_numpy(host), buf, opset_version=17,
                          input_names=['data'], output_names=['logits'], **opts)
    s = dml_ops.session(buf.getvalue())
    values = []
    for start in range(0,len(data),size):
        rows = data[start:start+size]
        host[:len(rows)] = rows
        values.append(s.run(None, {'data':host})[0][:len(rows)])
    logits = np.concatenate(values)
    if not np.isfinite(logits).all():
        raise devices.DeviceError('Nonfinite logits from DirectML')
    devices.note('annotation.inference', backend='directml', rows=len(data))
    return logits

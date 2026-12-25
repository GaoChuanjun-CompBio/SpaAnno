"""Device work for matched and spatial-donor mixtures."""
from __future__ import annotations

import time
import torch
from torch import nn
from . import devices


class HostMask(nn.Dropout):
    """Draw the same CPU dropout sequence before multiplying on CUDA."""
    def forward(self, tensor):
        if not self.training or self.p == 0:
            return tensor
        mask = torch.ones(tensor.shape, dtype=tensor.dtype, device='cpu')
        return tensor * nn.functional.dropout(mask, self.p, inplace=True).to(tensor.device)


def sync_dropout(model):
    for name, child in model.named_children():
        if type(child) is nn.Dropout:
            setattr(model, name, HostMask(child.p))
        else:
            sync_dropout(child)
    return model


def small(model, X, Y, Q, kind, sample, batch):
    """Train the original small heads using CPU sampling and the original AdamW schedule."""
    start = time.perf_counter()
    dev = devices.current()
    assert dev in ('directml', 'cuda')
    return _fit(model, X, Y, Q, kind, sample, batch, dev, start)


def _fit(model, X, Y, Q, kind, sample, batch, dev, start):
    """Run the PyTorch or DirectML update sequence using the provided stream."""
    matched = kind == 'matched'
    n = 1000 if matched else 600
    lr = .0025 if matched else .0015
    decay = .01 if matched else .001
    save_at = (500, 750, 1000) if matched else (400, 500, 600)
    if dev == 'directml':
        from .dml_step import Engine
        core = Engine(model, kind, X, Y, batch)
    else:
        model = sync_dropout(model).to(dev)
        X, Y, Q = X.to(dev), Y.to(dev), Q.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay, foreach=False)
    if matched:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1000, eta_min=.0002)
    snapshots = []
    for step in range(1, n+1):
        index = sample()
        if dev == 'directml':
            core.update(index, opt.param_groups[0]['lr'], decay)
            # The ONNX graph owns the AdamW state. The no-gradient host call
            # advances only PyTorch's scheduler interface.
            if matched:
                opt.step()
        else:
            idx = torch.as_tensor(index, dtype=torch.int64, device=dev)
            truth = Y.index_select(0, idx)
            logp = model(X.index_select(0, idx)).log_softmax(1)
            err = logp.exp()-truth
            if matched:
                loss = (-(logp*truth).sum(1) + .60*err.abs().sum(1)
                        + 2*err.square().sum(1)).mean()
            else:
                tv = (err.square()+.0005**2).sqrt().sum(1).mean()/2
                ce = -(logp*truth).sum(1).mean()
                loss = tv+.35*ce+.8*err.square().sum(1).mean() if kind == 'balanced' else tv+.12*ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if matched:
            scheduler.step()
        if step in save_at:
            if dev == 'directml':
                core.sync()
            with torch.no_grad():
                model.eval()
                prediction = model(Q).softmax(1).cpu()
                if not torch.isfinite(prediction).all():
                    raise devices.DeviceError(f'Non-finite {dev} {kind} predictions')
                snapshots.append(prediction.numpy())
                model.train()
    devices.note('annotation.'+kind, backend=dev, steps=n, batch=batch, inputs=X.size(1),
                 checkpoints=list(save_at), elapsed_s=round(time.perf_counter()-start, 6))
    return snapshots

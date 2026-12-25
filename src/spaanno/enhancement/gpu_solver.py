"""Exact ridge identities for the recovery stage, with device-specific arithmetic.

In the small-section case the kernel is fixed across gene blocks. Let H be
all rows omitted from training, including any buffer. For the full kernel K
with centering matrix C, define B = C - U diag(e/(e+l)) U' using CKC=U e U'.
The intercept is unpenalized. Enforcing zero residual at H gives
  y_H = -B_HH^-1 B_HI y_I
  l R_I = B_II - B_IH B_HH^-1 B_HI.
Only observed responses ever enter the multiplication. The penalty l is
still fit using the visible rows I for every fold. Dividing each row of R
by its diagonal yields the same leave-one-out operator as the dense solve.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import linalg as la
from .calibration import Solver
from .residual import _Ridge
from .. import dml_ops, devices


@lru_cache(maxsize=10)
def _multiply(spectral, rows=None, inner=None, cols=None):
    from onnx import TensorProto, helper as h
    def tensor(name, shape):
        return h.make_tensor_value_info(name, TensorProto.FLOAT, shape)
    if spectral:
        nodes = [h.make_node('Mul', ['u', 's'], ['tmp']),
                 h.make_node('Gemm', ['tmp', 'u'], ['out'], transB=1)]
        args = [tensor('u', ['n','d']), tensor('s', [1,'d'])]
        shape = ['n','n']
    else:
        # DirectML may reuse a compiled operator unsafely when a MatMul
        # session receives successive matrices with different inner widths.
        # Pin all three dimensions, including partial last folds.
        if min(rows, inner, cols) <= 0:
            raise ValueError('A matrix product must have positive dimensions')
        nodes = [h.make_node('MatMul', ['a', 'b'], ['out'])]
        args = [tensor('a', [rows,inner]), tensor('b', [inner,cols])]
        shape = [rows,cols]
    g = h.make_graph(nodes, 'spaanno_ridge', args, [tensor('out',shape)])
    blob = h.make_model(g, opset_imports=[h.make_opsetid('',17)], ir_version=9)
    return dml_ops.session(blob.SerializeToString())


def _product(a, b):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError('Invalid matrix product dimensions')
    with dml_ops.LOCK:
        session = _multiply(False, a.shape[0], a.shape[1], b.shape[1])
        return session.run(None, dict(a=np.ascontiguousarray(a,'f'),
                                      b=np.ascontiguousarray(b,'f')))[0].astype(float)


def _corrected_solve(gram, rhs, stats, *, return_inverse=False):
    """GPU inverse-times-RHS, with a double residual and conservative fallback."""
    chol = la.cho_factor(gram, check_finite=False)
    inv, info = la.lapack.dpotri(chol[0], lower=chol[1])
    if info:
        raise devices.DeviceError('LAPACK triangular inverse failed in DirectML refinement')
    # Reflect the trusted upper triangle, without another dense identity RHS.
    for pos in range(1, len(inv)):
        inv[pos, :pos] = inv[:pos, pos]
    sol = _product(inv, rhs)
    residual = rhs - gram @ sol
    sol += _product(inv, residual)
    stats['dml_products'] += 2
    denom = max(float(np.max(np.abs(rhs))), 1.e-20)
    if not np.isfinite(sol).all() or np.max(np.abs(rhs-gram@sol)) > 1.e-9*denom:
        stats['refinements_cpu'] += 1
        sol = la.cho_solve(chol, rhs, check_finite=False)
    return (sol, inv) if return_inverse else sol


class _Spectrum:
    def __init__(self, k):
        # Precompute in double precision. The GPU reconstructs only the
        # penalty-dependent change, not the large nearly-identity matrix.
        self.k = k
        n = len(k)
        center = k.mean(0)
        centered = k-center
        centered -= centered.mean(1,keepdims=True)
        self.energy = max(np.trace(centered)/n, 1.e-12)
        self.ev, self.u = la.eigh(centered, overwrite_a=True, check_finite=False, driver='evd')
        self.ev = np.maximum(self.ev, 0.)
        self.u_dev = self._upload(self.u)
        self.base = {}

    def _upload(self, u):
        return dml_ops.to_device(np.ascontiguousarray(u, 'f'))

    def at(self, penalty, ix):
        n = len(self.k)
        m = len(ix)
        # Accumulate the energy from exactly the visible training submatrix.
        sub = self.k[np.ix_(ix, ix)]
        sub -= sub.mean(0)
        sub -= sub.mean(1, keepdims=True)
        lam = penalty*max(np.trace(sub)/m, 1.e-12)
        if penalty not in self.base:
            reg = penalty*self.energy
            s = self.ev/(self.ev+reg)
            anchor = -((self.u*s)@self.u.T)
            anchor -= 1./n
            anchor.flat[::n+1] += 1.
            # Separate the linear term in FP64, leaving an exact rational
            # remainder for FP32. It scales with the *square* of the change
            # in regularization. In particular, we do not truncate a series.
            slope = (self.u * (s/(self.ev+reg))) @ self.u.T
            self.base[penalty] = anchor, slope, s, reg
        anchor, slope, s0, reg = self.base[penalty]
        change = lam - reg
        delta = -s0*(change/(self.ev+reg))*(change/(self.ev+lam))
        update = self._update(delta[None, :].astype('f'))
        fixed = slope*change
        fixed += anchor
        fixed += update
        return fixed, lam

    def _update(self, delta):
        with dml_ops.LOCK:
            sess = _multiply(True)
            binding = sess.io_binding()
            binding.bind_ortvalue_input('u', self.u_dev)
            binding.bind_cpu_input('s', delta)
            binding.bind_output('out')
            sess.run_with_iobinding(binding)
            return binding.copy_outputs_to_cpu()[0]


def _partition(spec, reg, train, test):
    full, lam = spec.at(reg, train)
    h = np.setdiff1d(np.arange(len(full)), train, assume_unique=True)
    # train may be unsorted; setdiff1d on an arange preserves ascending h.
    left = full[np.ix_(h, train)]
    weights = la.solve(full[np.ix_(h,h)], -left, assume_a='pos', check_finite=False)
    obj = Solver.__new__(Solver)
    obj.n, obj.explicit = len(train), None
    obj.coefficients = weights[np.searchsorted(h,test)] - 1./obj.n
    res = full[np.ix_(train, train)]
    res += left.T@weights
    res /= np.maximum(res.diagonal()[:,None], lam*1.e-12)
    obj.press = res
    return obj


class _OnCuda(Solver):
    def apply(self, y):
        import torch
        with torch.no_grad():
            y = torch.as_tensor(y, device=self._coeff.device, dtype=torch.float64)
            mean = y.mean(0)
            if self.direct:
                a, b = self._coeff @ y + mean, self._press @ y
            else:
                slopes = self._coeff @ (y - mean)
                a = self._test @ slopes + mean
                b = (y - mean - self._q @ slopes)/self._denom
            return a.cpu().numpy(), b.cpu().numpy()


def _torch_ridge(design, reg, i, j, small, device):
    import torch
    op = _OnCuda.__new__(_OnCuda)
    op.n, op.explicit, op.press = len(i), None, None
    op.direct = small or len(i) <= design.shape[1]
    with torch.no_grad():
        def dev(a):
            return torch.as_tensor(a, dtype=torch.float64, device=device)
        if small:
            gram = dev(design[np.ix_(i,i)])
            mean = gram.mean(0)
            cross = dev(design[np.ix_(j,i)]) - mean
            gram -= mean
            gram -= gram.mean(1,keepdim=True)
            mass = gram.diagonal().mean()
        else:
            q = dev(design[i])
            mean = q.mean(0)
            q -= mean
            query = dev(design[j])-mean
            mass = (q*q).sum()/len(i)
            if op.direct:
                gram = q@q.T
                cross = query@q.T
            else:
                gram = q.T@q
        gram.diagonal().add_(reg*mass.clamp_min(1.e-12))
        chol = torch.linalg.cholesky(gram)
        if op.direct:
            inv = torch.cholesky_solve(torch.eye(len(i),device=device,dtype=torch.float64), chol)
            inv -= inv.mean(1,keepdim=True)
            op._coeff = cross@inv
            op._press = inv / inv.diagonal()[:,None].clamp_min(1.e-12)
            op.press = op._press.cpu().numpy()
        else:
            op._coeff = torch.cholesky_solve(q.T, chol)
            op._q, op._test = q,query
            op._denom = (1.-1./len(i)-(q*op._coeff.T).sum(1,keepdim=True)).clamp_min(1.e-12)
            fit = _Ridge.__new__(_Ridge)
            fit.q = q.cpu().numpy()
            fit.coef = op._coeff.cpu().numpy()
            fit.denom = op._denom.cpu().numpy()
            op.explicit = fit
    return op


def _mixed(design, reg, i, j, small, stats):
    op = Solver.__new__(Solver)
    n = op.n = len(i)
    op.explicit = op.press = None
    if small:
        gram = design[np.ix_(i,i)]
        mu = gram.mean(0)
        cross = design[np.ix_(j,i)]-mu
        gram -= mu
        gram -= gram.mean(1,keepdims=True)
        mass = np.trace(gram)/n
    else:
        q = design[i]
        mu = q.mean(0)
        q -= mu
        test = design[j]-mu
        mass = np.sum(q**2)/n
        if q.shape[1] < n:
            gram = q.T@q
            gram.flat[::len(gram)+1] += reg*max(mass,1.e-12)
            fit = _Ridge.__new__(_Ridge)
            fit.n, fit.direct, fit.q, fit.test = n, False, q, test
            fit.coef = _corrected_solve(gram, q.T, stats)
            lev = 1./n + np.einsum('ij,ji->i', q, fit.coef)
            fit.denom = np.maximum(1.-lev[:,None],1.e-12)
            op.explicit = fit
            return op
        gram = q@q.T
        cross = test@q.T
    gram.flat[::n+1] += reg*max(mass,1.e-12)
    # Evaluate the actual test-to-train coefficients on the accelerator.
    # Centering the solved columns removes the unpenalized intercept.
    solved, inv = _corrected_solve(gram, cross.T, stats, return_inverse=True)
    op.coefficients = solved.T - solved.mean(0)[:,None]
    inv -= inv.mean(1,keepdims=True)
    op.press = inv / np.maximum(np.diag(inv)[:,None],1.e-12)
    return op


class Bank:
    """Per-section cache. Stores only fit features, not responses or masks."""
    def __init__(self, device, expected_folds=None, *, repeat_masks=False):
        self.device = device
        self.cache = {}
        self.expected_folds = expected_folds
        self.few_folds = expected_folds is not None and expected_folds <= 6
        self.stats = dict(dml_spectral=0,dml_mixed=0,dml_products=0,cuda=0,refinements_cpu=0)
        # Within a section, larger query panels are processed by gene batch.
        # Retain only the response-independent operators if masks will recur.
        self._by_mask = {}
        self._remaining = 0
        if repeat_masks:
            self._remaining = 192 << 20
            if device == 'cuda':
                import torch
                self._remaining = min(self._remaining, torch.cuda.mem_get_info()[0] // 16)
            self.stats.update(reused_operators=0, cached_bytes=0)

    def make(self, design, penalty, train, test, small):
        if not self._by_mask and not self._remaining:
            return self._solve(design, penalty, train, test, small)
        # Include both index orders. No responses, fold predictions, or
        # calibration decisions are cached. The plan owns immutable features.
        key = (id(design), float(penalty), bool(small), np.asarray(train, 'i8').tobytes(),
               np.asarray(test, 'i8').tobytes())
        if key in self._by_mask:
            self.stats['reused_operators'] += 1
            return self._by_mask[key][1]
        op = self._solve(design, penalty, train, test, small)
        if self._remaining:
            arrays = [v for obj in (op, op.explicit) if obj is not None for v in vars(obj).values()
                      if hasattr(v, 'nbytes')]
            cost = sum(int(v.nbytes) for v in arrays) + len(key[-1]) + len(key[-2]) + 512
            if cost <= self._remaining:
                self._by_mask[key] = (design, op)
                self._remaining -= cost
                self.stats['cached_bytes'] += cost
        return op

    def _solve(self, design, penalty, train, test, small):
        if self.device == 'cuda':
            self.stats['cuda'] += 1
            return _torch_ridge(design, penalty, train, test, small, 'cuda')
        # A bounded Gram representation of the original explicit features
        # is equivalent to the feature regression, including landmark terms.
        # Do not expand the feature bank beyond this memory ceiling.
        reuse = (not self.few_folds or (not small and len(design)>1536 and self.expected_folds>=4))
        if (reuse and len(design) <= 2048 and len(train) >= .64*len(design)
                and (small or design.shape[1] >= .4*len(design))):
            key = id(design)
            if key not in self.cache:
                self.cache[key] = _Spectrum(design if small else design@design.T)
            spec = self.cache[key]
            if spec.energy > 1.e-10:
                try:
                    result = _partition(spec, penalty, train, test)
                    self.stats['dml_spectral'] += 1
                    self.stats['dml_products'] += 1
                    return result
                except la.LinAlgError:
                    self.stats['refinements_cpu'] += 1
        self.stats['dml_mixed'] += 1
        return _mixed(design, penalty, train, test, small, self.stats)

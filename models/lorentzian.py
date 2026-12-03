"""Periodic screened-Poisson mediator for nonlocal active Model B."""
from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage
import torch
from torch import nn

from models.lramb_poisson import _lramb_module


@dataclass(frozen=True)
class Physics:
    n: int = 64
    dx: float = 1.
    dt: float = .01
    a: float = -.25
    b: float = .25
    kappa: float = 1.
    lam: float = 0
    mobility: float = 1.
    radius: float = 16.
    D: float = 0.01
    g: float = .01
    ell: float = 8.

    def __post_init__(self):
        if not all(math.isfinite(x) for x in vars(self).values()):
            raise ValueError("All physical parameters must be finite")
        if self.n < 4 or self.n % 2 or self.a >= 0:
            raise ValueError("Use even n >= 4 and a < 0 for a tanh droplet")
        if min(self.dx, self.dt, self.b, self.kappa, self.mobility, self.D, self.ell) <= 0:
            raise ValueError("dx, dt, b, kappa, mobility, D and ell must be positive")
        if not 0 < self.radius < self.n * self.dx / 2:
            raise ValueError("Droplet radius must be between zero and half the box length")


class LorentzianStepper(nn.Module):
    """Use the same active stencil for lambda |grad phi|² and g |grad psi|².

    The auxiliary solve uses the symbol of the solver's nine-point -Laplacian.
    The physical noise uses the existing D8 current divergence. The midpoint
    EP therefore uses the same active-to-noise mobility ratio as local AMB.
    """
    def __init__(self, physics, device="cpu", lramb_root=None):
        super().__init__()
        _lramb_module(lramb_root)
        from lramb.stencils import symbols
        from lramb.torch_stencils import RealSpaceStepper, correlate
        p = physics
        self.base = RealSpaceStepper(p.n, p.dx, p.a, p.b, p.kappa, p.lam,
                                     p.mobility, p.D, p.dt, device=device)
        stiffness = symbols(p.n, p.dx)[0][:, :p.n // 2 + 1]
        multiplier = 1. / (stiffness + p.ell ** -2)
        multiplier[0, 0] = 0.
        self.register_buffer("multiplier", torch.as_tensor(multiplier, device=device))
        self.g, self.dx, self.D = p.g, p.dx, p.D
        self.correlate = correlate

    def mediator(self, phi):
        return torch.fft.irfft2(self.multiplier * torch.fft.rfft2(phi), s=phi.shape[-2:])

    def nonlocal_active(self, phi):
        return self.g * self.base.grad_squared(self.mediator(phi))

    def forward(self, phi, normal):
        new = self.base(phi, normal)
        if self.g:
            extra = self.correlate(self.nonlocal_active(phi), self.base.active_kernel)
            new = new + self.base.dt * self.base.mobility * extra
        return new

    def effective_active(self, phi):
        if not self.g:
            return self.base.effective_active(phi)
        mu = self.base.lam * self.base.grad_squared(phi) + self.nonlocal_active(phi)
        return torch.fft.irfft2(self.base.active_ratio * torch.fft.rfft2(mu), s=phi.shape[-2:])


REGIONS = ("box", "core", "interface")
CONVENTIONS = ("solver", "unprojected")


def largest_periodic_component(mask):
    """4-neighbor connected components, joining labels across the two seams."""
    labels, count = ndimage.label(mask)
    if count < 2:
        return mask.copy()
    parent = np.arange(count + 1)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for edge, opposite in ((labels[0], labels[-1]), (labels[:, 0], labels[:, -1])):
        touching = (edge != 0) & (opposite != 0) & (edge != opposite)
        for a, b in zip(edge[touching], opposite[touching]):
            parent[root(a)] = root(b)
    merged = np.array([root(i) for i in range(count + 1)])[labels]
    largest = 1 + np.bincount(merged.ravel(), minlength=count + 1)[1:].argmax()
    return merged == largest


def droplet_masks(field, dx, smoothing, threshold, interface_width, core_fraction):
    """Masks at the receiving sites, using only the time-symmetric midpoint."""
    phase = ndimage.gaussian_filter(field, smoothing / dx, mode="wrap") > threshold
    droplet = largest_periodic_component(phase)
    n = len(field)
    masks = np.zeros((len(REGIONS), n, n), dtype=bool)
    masks[0] = True
    if not droplet.any() or droplet.all():
        return masks
    tiled = np.tile(droplet, (3, 3))
    center_tile = np.s_[n:2*n, n:2*n]
    inside = ndimage.distance_transform_edt(tiled)[center_tile]
    outside = ndimage.distance_transform_edt(~tiled)[center_tile]
    # Approximate the threshold contour halfway between opposite-phase pixels.
    depth = (np.where(droplet, inside - .5, .5 - outside)) * dx
    cy, cx = np.unravel_index(np.argmax(depth), depth.shape)
    def offsets(c):
        d = np.abs(np.arange(n) - c)
        return np.minimum(d, n - d) * dx
    radius = np.hypot(offsets(cy)[:, None], offsets(cx)[None, :])
    masks[1] = (radius <= core_fraction * depth[cy, cx]) & (depth > interface_width)
    masks[2] = np.abs(depth) <= interface_width
    return masks


class SourceDistanceEP:
    """Periodic Euclidean annuli of the actual discrete gradient Green kernel."""
    def __init__(self, stepper, width):
        self.stepper = stepper
        n = stepper.base.n
        impulse = stepper.multiplier.new_zeros((n, n))
        impulse[0, 0] = 1.
        self.kernel = torch.stack(stepper.base.gradient(stepper.mediator(impulse)))
        coord = np.arange(n)
        offset = np.minimum(coord, n - coord) * stepper.dx
        radius = np.hypot(offset[:, None], offset[None, :])
        shell = np.floor(radius / width).astype(np.int64)
        self.counts = np.bincount(shell.ravel())
        self.edges = np.arange(len(self.counts) + 1) * width
        self.shell = torch.as_tensor(shell.ravel(), device=impulse.device)

    def increments(self, mid, delta, masks):
        """Return signed EP [member, convention, region, shell] and direct EP.

        A_R(x) = sum_{s in R} grad G(s) (phi(x-s) - mean(phi)).
        Correlating w(x) A(x) with the source evaluates all shell inner products
        without retaining a field per shell. For the solver EP, self-adjointness
        moves the mobility correction P onto the *masked increment*:
        <mask*dphi, P(A_R.A)> = <P(mask*dphi), A_R.A>.
        """
        stepper = self.stepper
        source = mid - mid.mean((-2, -1), keepdim=True)
        grad = torch.stack(stepper.base.gradient(stepper.mediator(mid)), dim=1)
        weighted_delta = masks * delta[:, None]
        projected = torch.fft.irfft2(stepper.base.active_ratio * torch.fft.rfft2(weighted_delta),
                                     s=mid.shape[-2:])
        weights = torch.stack((projected, weighted_delta), dim=1)
        weighted_grad = weights.unsqueeze(3) * grad[:, None, None]
        correlation = torch.fft.irfft2(torch.fft.rfft2(weighted_grad) *
                                       torch.fft.rfft2(source).conj()[:, None, None, None],
                                       s=mid.shape[-2:])
        by_offset = (correlation * self.kernel).sum(dim=3).flatten(-2)
        result = mid.new_zeros((*by_offset.shape[:-1], len(self.counts)))
        result.scatter_add_(-1, self.shell.expand_as(by_offset), by_offset)
        factor = -stepper.g * stepper.dx**2 / stepper.D
        # Independent direct calculation: apply the forward correction to |grad psi|².
        square = grad.square().sum(dim=1)
        effective = torch.fft.irfft2(stepper.base.active_ratio * torch.fft.rfft2(square),
                                     s=mid.shape[-2:])
        direct = (torch.stack((effective, square), dim=1)[:, :, None] *
                  weighted_delta[:, None]).sum((-2, -1))
        return factor * result, factor * direct

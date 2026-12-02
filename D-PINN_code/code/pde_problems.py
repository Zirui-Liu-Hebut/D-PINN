"""Physical problems independent of training policy and held-out references.

All coordinates are physical (t, x); the physical domain never comes from the
last point of an evaluation grid. Reference values are accessible only through
load_reference(), which is deliberately separate from training operators.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import math
import numpy as np
from scipy.io import loadmat
import torch


ROOT = Path(__file__).resolve().parent
AC_COMMIT = "f8195caeafb7bace6e42782a1afeba47a0e8212b"
AC_URL = ("https://raw.githubusercontent.com/PredictiveIntelligenceLab/"
          f"CausalPINNs/{AC_COMMIT}/data/AC.mat")
AC_SHA256 = "266e97eedd9ef543d7f6d370fa5f06388761aa7da2b97e476562dcf1d644a175"
BURGERS_SHA256 = "3a7aeab6691f6533699101160c3d15226c027124bc70dd6e49de9a509439e6ac"


def _floating_finite(value, name):
    if not torch.is_tensor(value) or not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point torch tensor")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")


def _values(model, coordinates):
    values = model(coordinates)
    if values.shape not in ((len(coordinates),), (len(coordinates), 1)):
        raise ValueError("model must return one scalar per coordinate")
    return values.reshape(-1)


def _gradient(values, coordinates, create_graph=True):
    # Constant/linear analytic models are useful operator checks. A missing
    # derivative is zero, and the zero remains attached to the coordinate graph.
    if not values.requires_grad:
        return coordinates * 0.0
    derivative = torch.autograd.grad(values.sum(), coordinates,
                                    create_graph=create_graph, retain_graph=True,
                                    allow_unused=True)[0]
    return coordinates * 0.0 if derivative is None else derivative + coordinates * 0.0


@dataclass(frozen=True)
class PDEProblem:
    name: str
    boundary_kind: str
    t_min: float = 0.0
    t_max: float = 1.0
    x_min: float = -1.0
    x_max: float = 1.0
    advection: float = 1.0
    diffusivity: float = 0.01

    def initial(self, x):
        _floating_finite(x, "initial coordinates")
        if self.name == "burgers":
            return -torch.sin(math.pi * x)
        if self.name == "allen_cahn":
            return x.square() * torch.cos(math.pi * x)
        return self.exact(torch.zeros_like(x), x)

    def exact(self, t, x):
        """Analytic solution only for the declared convection-diffusion case."""
        if self.name != "convection_diffusion":
            raise NotImplementedError("This problem uses a numerical reference")
        _floating_finite(t, "exact time")
        _floating_finite(x, "exact space")
        result = torch.zeros_like(t + x)
        for k, amplitude, phase in ((1, 1., 0.), (2, .5, .3), (4, .25, .7)):
            wave = k * math.pi
            result = result + amplitude * torch.exp(-self.diffusivity * wave**2 * t) * torch.sin(
                wave * (x - self.advection * t) + phase)
        return result

    def residual(self, model, points, create_graph=True):
        """Return signed PDE residual and its SAME leaf coordinates for gPINN.

        With create_graph=True the graph supports input and parameter derivatives
        of the residual. Even under an outer no_grad context, input derivatives
        must remain enabled. Empty batches have a well-defined empty output.
        """
        _floating_finite(points, "PDE coordinates")
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("PDE coordinates must have shape (N,2) in (t,x) order")
        with torch.enable_grad():
            coordinates = points.detach().clone().requires_grad_(True)
            if not len(points):
                residual = coordinates[:, 0] * 0.0
            else:
                u = _values(model, coordinates)
                first = _gradient(u, coordinates)
                u_xx = _gradient(first[:, 1], coordinates)[:, 1]
                if self.name == "burgers":
                    residual = first[:, 0] + u * first[:, 1] - (.01 / math.pi) * u_xx
                elif self.name == "allen_cahn":
                    residual = first[:, 0] - 1.e-4 * u_xx + 5. * (u.pow(3) - u)
                else:
                    residual = first[:, 0] + self.advection * first[:, 1] - self.diffusivity * u_xx
            if not create_graph:
                residual = residual.detach()
        return residual, coordinates

    def boundary_squared(self, model, times):
        """Return two nonnegative per-time BC components.

        Dirichlet: bc_left/right are the respective zero-value residuals.
        Periodic: bc_left is the paired value jump, bc_right the derivative jump.
        Allen-Cahn's standard IC is continuous but not C1 at the periodic seam;
        its derivative boundary condition is imposed only at strictly positive t.
        """
        _floating_finite(times, "boundary times")
        if times.ndim != 1:
            raise ValueError("boundary times must be a one-dimensional tensor")
        if bool(((times < self.t_min) | (times > self.t_max)).any()):
            raise ValueError("boundary times lie outside the physical time domain")
        if self.name == "allen_cahn" and bool((times <= self.t_min).any()):
            raise ValueError("Allen-Cahn derivative-periodic BC requires t > 0")
        if not len(times):
            return {"bc_left": times.clone(), "bc_right": times.clone()}
        with torch.enable_grad():
            left = torch.stack((times.detach(), torch.full_like(times, self.x_min)), 1).requires_grad_(True)
            right = torch.stack((times.detach(), torch.full_like(times, self.x_max)), 1).requires_grad_(True)
            ul, ur = _values(model, left), _values(model, right)
            if self.boundary_kind == "dirichlet":
                return {"bc_left": ul.square(), "bc_right": ur.square()}
            ux_l, ux_r = _gradient(ul, left)[:, 1], _gradient(ur, right)[:, 1]
            return {"bc_left": (ul - ur).square(), "bc_right": (ux_l - ux_r).square()}

    def load_reference(self):
        """Load float64, locked, offline evaluation data; never called by loss."""
        metadata = {"problem": self.name, "domain": [self.t_min, self.t_max, self.x_min, self.x_max],
                    "coordinate_order": "t,x", "array_order": "time,space",
                    "units": "nondimensional", "reference_use": "evaluation_only"}
        if self.name == "convection_diffusion":
            t = np.linspace(0., 1., 201, dtype=np.float64)
            x = np.linspace(-1., 1., 512, endpoint=False, dtype=np.float64)
            # Independent NumPy formula, not the training residual implementation.
            tt, xx = np.meshgrid(t, x, indexing="ij")
            u = np.zeros_like(tt)
            for k, a, phase in ((1, 1., 0.), (2, .5, .3), (4, .25, .7)):
                q = k * np.pi
                u += a * np.exp(-self.diffusivity * q*q * tt) * np.sin(q * (xx-self.advection*tt)+phase)
            metadata.update(kind="analytic", source="declared finite Fourier solution",
                            advection=self.advection, diffusivity=self.diffusivity,
                            modes=[1, 2, 4], amplitudes=[1., .5, .25], phases=[0., .3, .7])
        else:
            filename = "burgers.mat" if self.name == "burgers" else "AllenCahn_reference.mat"
            path = ROOT / "data" / filename
            if not path.is_file():
                raise FileNotFoundError(f"Reference missing: {path}. Run prepare_references.py --download first.")
            expected = BURGERS_SHA256 if self.name == "burgers" else AC_SHA256
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            if checksum != expected:
                raise ValueError(f"Reference SHA256 mismatch: {filename}")
            data = loadmat(path)
            t = np.asarray(data.get("t", data.get("tt")), dtype=np.float64).reshape(-1)
            x = np.asarray(data["x"], dtype=np.float64).reshape(-1)
            key = "usol" if self.name == "burgers" else "uu"
            raw = np.asarray(data[key])
            if np.iscomplexobj(raw) and np.max(np.abs(raw.imag)) > 1.e-12:
                raise ValueError("Reference has a material imaginary component")
            u = np.real(raw).astype(np.float64)
            if self.name == "allen_cahn":
                u = u.T  # Pinned author file is explicitly (space,time).
            metadata.update(kind="numerical", filename=filename, sha256=checksum,
                            source=(AC_URL if self.name == "allen_cahn" else "frozen prior Burgers reference"))
            if self.name == "allen_cahn":
                metadata.update(author_commit=AC_COMMIT, author_solver="Fourier 512, ETDRK4 dt=1e-5",
                                compatibility="periodic derivative is imposed for t>0; initial seam is not C1")
        if (len(t) < 2 or len(x) < 2 or u.shape != (len(t), len(x))
                or not np.isfinite(t).all() or not np.isfinite(x).all() or not np.isfinite(u).all()
                or not np.all(np.diff(t) > 0) or not np.all(np.diff(x) > 0)):
            raise ValueError("Invalid reference shape, monotonicity or finite values")
        if not (np.isclose(t[0], self.t_min) and np.isclose(t[-1], self.t_max)
                and np.isclose(x[0], self.x_min) and x[-1] <= self.x_max):
            raise ValueError("Reference does not match the declared physical domain")
        if self.boundary_kind == "periodic" and np.isclose(x[-1], self.x_max):
            raise ValueError("Periodic reference must not duplicate the right endpoint")
        metadata["periodic_endpoint_duplicated"] = False if self.boundary_kind == "periodic" else None
        return t.copy(), x.copy(), u.copy(), metadata


def get_problem(name):
    aliases = {"burgers": "burgers", "allen_cahn": "allen_cahn", "allen-cahn": "allen_cahn",
               "ac": "allen_cahn", "convection_diffusion": "convection_diffusion",
               "advection_diffusion": "convection_diffusion", "convection-diffusion": "convection_diffusion"}
    key = aliases.get(str(name).lower())
    if key is None:
        raise ValueError(f"Unknown problem {name!r}; choose burgers, allen_cahn, convection_diffusion")
    return PDEProblem(key, "dirichlet" if key == "burgers" else "periodic")

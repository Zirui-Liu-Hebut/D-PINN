"""Download locked author data and independently check the Allen-Cahn solution.

This is a classical Fourier/ETDRK4 solver, never a PINN training run. A quick
check verifies only coarse consistency; the full check independently refines
time and space and records measured differences rather than claiming exactness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import numpy as np
from scipy.fft import fft, ifft

from pde_problems import ROOT, AC_URL, AC_SHA256, get_problem


def download_reference():
    target = ROOT / "data" / "AllenCahn_reference.mat"
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != AC_SHA256:
            raise ValueError("Existing Allen-Cahn reference has a different SHA256; not overwriting")
        return target
    request = urllib.request.Request(AC_URL, headers={"User-Agent": "PINN-reference-audit/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read(10_000_001)
    if len(content) > 10_000_000 or hashlib.sha256(content).hexdigest() != AC_SHA256:
        raise ValueError("Downloaded Allen-Cahn reference does not match the source lock")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".download")
    temporary.write_bytes(content)
    temporary.replace(target)
    return target


def _cubic_spectrum(v):
    """Twofold padding gives a dealiased projection of the cubic nonlinearity."""
    n = len(v)
    half = n // 2
    padded = np.zeros(2*n, dtype=np.complex128)
    padded[:half] = 2*v[:half]
    padded[-half+1:] = 2*v[-half+1:]
    # Split the original real Nyquist coefficient across +/- Nyquist modes.
    padded[half] = v[half]
    padded[-half] = v[half]
    full = fft(-5.0 * ifft(padded).real**3)
    result = np.empty(n, dtype=np.complex128)
    result[:half] = full[:half] / 2
    result[-half+1:] = full[-half+1:] / 2
    result[half] = (full[half] + full[-half]) / 2
    return result


def allen_cahn_etdrk4(n=512, dt=1.e-4, output_times=None):
    """Independent float64 periodic spectral solution of u_t=1e-4 u_xx+5u-5u^3.

    Coefficients follow the contour-stabilized Cox-Matthews/Kassam-Trefethen
    ETDRK4 formula. The initial periodic extension is continuous, not C1.
    """
    if not isinstance(n, int) or n < 16 or n % 2:
        raise ValueError("n must be an even integer >=16")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    times = np.asarray(np.linspace(0., 1., 201) if output_times is None else output_times,
                       dtype=np.float64)
    if times.ndim != 1 or len(times) < 2 or times[0] != 0 or not np.all(np.diff(times) > 0):
        raise ValueError("output_times must increase strictly from zero")
    steps = np.rint(times/dt).astype(np.int64)
    if not np.allclose(steps*dt, times, atol=1.e-12, rtol=0):
        raise ValueError("Every output time must be an integer multiple of dt")
    x = np.linspace(-1., 1., n, endpoint=False)
    initial = x*x*np.cos(np.pi*x)
    v = fft(initial)
    wave = 2*np.pi*np.fft.fftfreq(n, d=2/n)
    linear = 5. - 1.e-4*wave**2
    e, e2 = np.exp(dt*linear), np.exp(dt*linear/2)
    roots = np.exp(1j*np.pi*(np.arange(1, 33)-.5)/32)
    z = dt*linear[:, None] + roots[None, :]
    q = dt*np.real(np.mean(np.expm1(z/2)/z, axis=1))
    f1 = dt*np.real(np.mean((-4-z+np.exp(z)*(4-3*z+z*z))/z**3, axis=1))
    f2 = dt*np.real(np.mean((2+z+np.exp(z)*(-2+z))/z**3, axis=1))
    f3 = dt*np.real(np.mean((-4-3*z-z*z+np.exp(z)*(4-z))/z**3, axis=1))
    output = np.empty((len(times), n), dtype=np.float64)
    output[0] = initial
    output_index = 1
    for index in range(1, int(steps[-1])+1):
        nv = _cubic_spectrum(v)
        a = e2*v + q*nv
        na = _cubic_spectrum(a)
        b = e2*v + q*na
        nb = _cubic_spectrum(b)
        c = e2*a + q*(2*nb-nv)
        nc = _cubic_spectrum(c)
        v = e*v + f1*nv + 2*f2*(na+nb) + f3*nc
        if output_index < len(times) and index == steps[output_index]:
            output[output_index] = ifft(v).real
            if not np.isfinite(output[output_index]).all():
                raise FloatingPointError("Independent spectral solver became nonfinite")
            output_index += 1
    return times, x, output


def _difference(a, b):
    difference = a-b
    return {"relative_l2": float(np.linalg.norm(difference)/np.linalg.norm(b)),
            "maximum_absolute": float(np.max(np.abs(difference))),
            "final_relative_l2": float(np.linalg.norm(difference[-1])/np.linalg.norm(b[-1]))}


def verify_reference(level="full"):
    t, x, author, meta = get_problem("allen_cahn").load_reference()
    started = time.perf_counter()
    if level == "full":
        specifications = [(512, 1.e-4), (512, 5.e-5), (1024, 5.e-5)]
    elif level == "quick":
        specifications = [(256, 1.e-3), (512, 5.e-4)]
    else:
        raise ValueError("level must be quick or full")
    results = []
    for n, dt in specifications:
        tick = time.perf_counter()
        _, grid, solution = allen_cahn_etdrk4(n=n, dt=dt, output_times=t)
        results.append((grid, solution))
        print(json.dumps({"reference_level": n, "dt": dt,
                          "elapsed_seconds": time.perf_counter()-tick}), flush=True)
    comparisons = []
    for i in range(1, len(results)):
        previous_grid, previous = results[i-1]
        current_grid, current = results[i]
        ratio = len(current_grid)//len(previous_grid)
        if ratio*len(previous_grid) != len(current_grid) or not np.allclose(current_grid[::ratio], previous_grid):
            raise ValueError("Refinement grids must nest exactly")
        comparisons.append({"from": specifications[i-1], "to": specifications[i],
                            **_difference(previous, current[:, ::ratio])})
    final_grid, final = results[-1]
    ratio = len(final_grid)//len(x)
    if ratio < 1 or ratio*len(x) != len(final_grid) or not np.allclose(final_grid[::ratio], x):
        raise ValueError("Author grid must align with the independent refined grid")
    agreement = _difference(author, final[:, ::ratio])
    initial_error = float(np.max(np.abs(author[0]-x*x*np.cos(np.pi*x))))
    # These thresholds are declared numerical-reference acceptance criteria,
    # not PINN accuracy promises or statistical confidence bounds.
    acceptance = {"author_relative_l2_max": 1.e-4,
                  "temporal_refinement_relative_l2_max": 1.e-7,
                  "spatial_refinement_relative_l2_max": 1.e-4,
                  "initial_max_absolute_max": 1.e-10}
    passed = (level == "full" and initial_error <= acceptance["initial_max_absolute_max"]
              and agreement["relative_l2"] <= acceptance["author_relative_l2_max"]
              and comparisons[0]["relative_l2"] <= acceptance["temporal_refinement_relative_l2_max"]
              and comparisons[1]["relative_l2"] <= acceptance["spatial_refinement_relative_l2_max"])
    result = {"schema_version": 1, "problem": "allen_cahn", "level": level,
              "solver": "independent NumPy/SciPy float64 Fourier + contour ETDRK4; cubic twofold padding",
              "reference": meta, "levels": specifications, "comparisons": comparisons,
              "author_vs_independent": agreement, "initial_max_absolute": initial_error,
              "acceptance": acceptance, "full_reference_check_passed": passed,
              "elapsed_seconds": time.perf_counter()-started,
              "limitation": "Refinement differences estimate numerical consistency, not a rigorous error bound."
                            " The t=0 seam is not C1; no derivative-periodicity check is asserted there."}
    target = ROOT / "data" / f"AllenCahn_verification_{level}.json"
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch the SHA256-locked author reference")
    parser.add_argument("--verify", choices=("quick", "full"), help="Run a classical-solver reference check")
    args = parser.parse_args()
    if args.download:
        print(f"Reference ready: {download_reference()}")
    if args.verify:
        result = verify_reference(args.verify)
        print(json.dumps(result, indent=2))
        if args.verify == "full" and not result["full_reference_check_passed"]:
            raise SystemExit("Full reference acceptance thresholds were not met; inspect the report.")
    if not args.download and not args.verify:
        for name in ("burgers", "allen_cahn", "convection_diffusion"):
            t, x, u, metadata = get_problem(name).load_reference()
            print(json.dumps({"problem": name, "shape": list(u.shape), "metadata": metadata}))


if __name__ == "__main__":
    main()

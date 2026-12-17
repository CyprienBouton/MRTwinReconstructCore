"""Radial reconstruction of Siemens twix data without a Pulseq sequence.

A Siemens radial ``.dat`` stores every spoke with its spoke number (``Lin``
counter) and its shot (``Seg`` counter), but not its angle. The angle is
rebuilt here from a fixed ordering rule:

* **2D radial** (``sKSpace.ucDimension == 2``): spoke ``n`` (``Lin``) is
  rotated by ``n * GOLDEN_ANGLE_2D`` (111.25 degrees) in the readout/phase
  plane.
* **3D radial** (``ucDimension == 4``): spiral phyllotaxis (Piccini et al.,
  MRM 2011, doi:10.1002/mrm.22898). Spoke ``n = 0 .. N - 1`` has the polar
  angle (from the slice axis) and azimuth

      theta_n = pi/2 * sqrt(2 n / N)            for n <= N/2
      theta_n = pi - pi/2 * sqrt(2 (N - n) / N) for n > N/2
      phi_n   = n * PHYLLOTAXIS_GOLDEN_ANGLE

  (137.51 degrees). How the acquired spokes map to ``n`` is set by
  ``spoke_order``. ``"interleaved"`` (default; CBO_BEAT trajectory choice 4,
  ``DoublePhyllotaxis`` with reorder ``InterleavedSI``, see
  ``BEAT_PhyllotaxisRadialTraj3D.h``): the first readout of every shot is a
  superior-inferior self-navigation readout at the pole (``theta = 0``), left
  out of the image; imaging spoke ``j = 1 .. L-1`` of shot ``k = 0 .. S-1`` is
  ``n = (j - 1) * S + k + 1`` with ``N = S (L - 1)`` imaging spokes, so every shot sweeps from the north to the south pole.
  ``"sequential"``: ``n = Lin``, no navigator.

  Checked on a CBO_BEAT 3D radial scan (267 shots x 33 readouts): the first
  readouts of all shots have identical projections (navigator), and
  the projection centroids follow this rule (centroid = direction . centre
  of mass, R^2 = 0.97; azimuth step per shot measured at 137.5 degrees),
  far better than a hemisphere spiral or sequential numbering.

**Inversion recovery.** When the protocol has an inversion pulse
(``sPrepPulses.ucInversion != 1``) the magnetization is negative early in
every shot and positive late. With the interleaved phyllotaxis, early and
late readouts are the north and south halves of the same k-space lines and
cancel in a plain NUFFT. :func:`inversion_signs` therefore measures, for each
position in the shot, the sign of the coil-combined k = 0 signal relative to
the last readout, and the spokes are multiplied by it. One sign per position
is an approximation: tissues whose T1 nulls at another time keep some
cancellation around their own null.

Spoke direction ``(x, y, z)`` = (readout, phase, slice) of the scanner's
logical frame; the angle-0 spoke of a 2D scan lies along the readout.

The samples of a spoke are ``c = col - CenterCol`` readout steps from k = 0,
one step being ``1 / (os * FOV)`` with ``os`` the readout oversampling.
Reconstruction is a density-compensated adjoint NUFFT (cuFINUFFT on a GPU,
FINUFFT on the CPU, see :mod:`.nufft`) with the analytic radial weights
``|c|^(d-1)`` (``d`` = 2 or 3), divided by the number of spokes that
contribute at that radius so that KWIC (which keeps fewer spokes near k = 0)
stays correctly scaled.
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import torch

from . import nufft

#: Golden angle of 2D radial imaging with full-diameter spokes [rad]: pi * (sqrt(5) - 1) / 2.
GOLDEN_ANGLE_2D = np.pi * (np.sqrt(5.0) - 1.0) / 2.0
#: Azimuthal increment of the 3D spiral phyllotaxis [rad]: pi * (3 - sqrt(5)).
PHYLLOTAXIS_GOLDEN_ANGLE = np.pi * (3.0 - np.sqrt(5.0))
#: Accepted values of ``spoke_order``.
SPOKE_ORDERS = ("sequential", "interleaved")

#: Siemens ``sKSpace.ucTrajectory`` value of radial scans.
SIEMENS_RADIAL_TRAJECTORY = 2
#: Siemens ``sKSpace.ucDimension`` values: 2D and 3D encoding.
SIEMENS_DIMENSION_2D = 2
SIEMENS_DIMENSION_3D = 4


@dataclass
class RadialReadouts:
    """Imaging spokes of a radial twix measurement, in acquisition order."""

    data: np.ndarray            #: [n_spokes, ncoils, ncol] complex64
    spoke: np.ndarray           #: Lin counter of each spoke
    shot: np.ndarray            #: Seg counter of each spoke
    center_col: int             #: readout sample at k = 0
    ndim: int                   #: 2 or 3
    base_resolution: int        #: sKSpace.lBaseResolution
    oversampling: float         #: readout oversampling factor
    fov_mm: Tuple[float, float, float]  #: readout, phase, slice (or slab) FOV
    inversion: bool = False     #: protocol has an inversion-recovery preparation


def _header_value(tree, *keys, default=None):
    """Nested ``dict`` lookup that returns ``default`` at the first missing key."""
    for key in keys:
        if not isinstance(tree, dict) or key not in tree:
            return default
        tree = tree[key]
    return tree


def is_radial(twixobj) -> bool:
    """True when the protocol of the measurement is a Siemens radial trajectory."""
    trajectory = _header_value(twixobj.get("hdr", {}), "MeasYaps", "sKSpace", "ucTrajectory")
    return trajectory == SIEMENS_RADIAL_TRAJECTORY


def read_radial(twixobj) -> RadialReadouts:
    """Collect the imaging spokes and the geometry of a radial twix measurement."""
    header = twixobj["hdr"]
    kspace_prot = _header_value(header, "MeasYaps", "sKSpace", default={})
    if kspace_prot.get("ucTrajectory") != SIEMENS_RADIAL_TRAJECTORY:
        raise ValueError(
            "NUFFT/KWIC without a .seq needs a Siemens radial protocol "
            f"(sKSpace.ucTrajectory = {SIEMENS_RADIAL_TRAJECTORY}); this file has "
            f"ucTrajectory = {kspace_prot.get('ucTrajectory')}. Pass the .seq instead."
        )
    dimension = kspace_prot.get("ucDimension", SIEMENS_DIMENSION_2D)
    if dimension not in (SIEMENS_DIMENSION_2D, SIEMENS_DIMENSION_3D):
        raise ValueError(f"Unknown sKSpace.ucDimension = {dimension}.")

    blocks = [mdb for mdb in twixobj["mdb"] if mdb.is_image_scan()]
    if not blocks:
        raise RuntimeError("No imaging readouts found in the twix measurement.")
    for name in ("Sli", "Eco", "Rep", "Phs", "Set", "Ave", "Par"):
        values = {getattr(mdb.mdh.Counter, name) for mdb in blocks}
        if len(values) > 1:
            raise RuntimeError(
                f"Radial reconstruction without a .seq supports one image per file; "
                f"the readouts have {len(values)} different {name} values."
            )
    shapes = {mdb.data.shape for mdb in blocks}
    if len(shapes) != 1:
        raise RuntimeError(f"Radial readouts have different shapes: {sorted(shapes)}.")
    centers = {int(mdb.mdh.CenterCol) for mdb in blocks}
    if len(centers) != 1:
        raise RuntimeError(f"Radial readouts have different k-space centres: {sorted(centers)}.")

    slice_prot = _header_value(header, "MeasYaps", "sSliceArray", "asSlice", default=[{}])[0]
    fov_read = float(slice_prot.get("dReadoutFOV", 0.0))
    fov = (fov_read,
           float(slice_prot.get("dPhaseFOV", fov_read)),
           float(slice_prot.get("dThickness", fov_read)))
    oversampling = float(_header_value(header, "Dicom", "flReadoutOSFactor", default=2.0) or 2.0)
    base_resolution = int(kspace_prot.get("lBaseResolution") or
                          round(blocks[0].data.shape[1] / oversampling))

    return RadialReadouts(
        data=np.stack([mdb.data for mdb in blocks]).astype(np.complex64, copy=False),
        spoke=np.array([mdb.mdh.Counter.Lin for mdb in blocks]),
        shot=np.array([mdb.mdh.Counter.Seg for mdb in blocks]),
        center_col=centers.pop(),
        ndim=2 if dimension == SIEMENS_DIMENSION_2D else 3,
        base_resolution=base_resolution,
        oversampling=oversampling,
        fov_mm=fov,
        inversion=_header_value(header, "MeasYaps", "sPrepPulses", "ucInversion", default=1) != 1,
    )


def position_in_shot(shot: np.ndarray) -> np.ndarray:
    """Zero-based order of every spoke within its shot (acquisition order)."""
    position = np.zeros(len(shot), dtype=np.int64)
    for value in np.unique(shot):
        members = np.flatnonzero(shot == value)
        position[members] = np.arange(len(members))
    return position


def phyllotaxis_index(spoke: np.ndarray, shot: np.ndarray, spoke_order: str):
    """Phyllotaxis index of every spoke (1-based for interleaved imaging spokes).

    Returns:
        ``(n, total, navigator)``: index ``n`` of each spoke, the number of
        imaging spokes ``N`` and a mask of the navigator readouts (first
        readout of each shot in ``"interleaved"`` order, none otherwise).
    """
    if spoke_order == "sequential":
        n = spoke.astype(np.int64)
        return n, len(n), np.zeros(len(n), dtype=bool)
    if spoke_order == "interleaved":
        shot_ids, shot_index = np.unique(shot, return_inverse=True)
        position = position_in_shot(shot)
        navigator = position == 0
        # Imaging spokes count = 1 .. N as in BEAT_PhyllotaxisRadialTraj3D.h.
        n = np.where(navigator, 0, (position - 1) * len(shot_ids) + shot_index + 1)
        return n, max(int((~navigator).sum()), 1), navigator
    raise ValueError(f"spoke_order must be one of {SPOKE_ORDERS}, got {spoke_order!r}.")


def spoke_directions(readouts: RadialReadouts, spoke_order: str = "interleaved") -> np.ndarray:
    """Unit direction ``(x, y, z)`` of every spoke, ``[n_spokes, 3]``."""
    if readouts.ndim == 2:
        angle = readouts.spoke * GOLDEN_ANGLE_2D
        return np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=1)

    n, total, _ = phyllotaxis_index(readouts.spoke, readouts.shot, spoke_order)
    n = n.astype(np.float64)
    theta = np.where(n <= total / 2,
                     np.pi / 2 * np.sqrt(2 * n / total),
                     np.pi - np.pi / 2 * np.sqrt(np.clip(2 * (total - n) / total, 0, None)))
    phi = np.mod(n * PHYLLOTAXIS_GOLDEN_ANGLE, 2 * np.pi)
    return np.stack([np.sin(theta) * np.cos(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(theta)], axis=1)


def inversion_signs(readouts: RadialReadouts, center_halfwidth: int = 6) -> np.ndarray:
    """Sign (+1 / -1) of every spoke's magnetization in an inversion-recovery scan.

    For each position ``j`` in the shot, the k = 0 samples (``center_halfwidth``
    samples either side of ``CenterCol``) of all shots are compared with the
    last readout of the same shot: ``sum_coils,shots c_j conj(c_last)``. A
    phase beyond 90 degrees means the magnetization had the opposite sign.
    """
    center = slice(readouts.center_col - center_halfwidth, readouts.center_col + center_halfwidth + 1)
    k0 = readouts.data[:, :, center].mean(axis=2)                     # [spokes, coils]
    position = position_in_shot(readouts.shot)
    _, shot_index = np.unique(readouts.shot, return_inverse=True)
    last = np.zeros(shot_index.max() + 1, dtype=np.int64)
    np.maximum.at(last, shot_index, np.arange(len(shot_index)))       # last readout of each shot
    product = (k0 * k0[last[shot_index]].conj()).sum(axis=1)          # [spokes]
    per_position = np.zeros(position.max() + 1, dtype=np.complex128)
    np.add.at(per_position, position, product)
    sign = np.where(np.real(per_position) < 0, -1.0, 1.0)
    return sign[position]


def kwic_spoke_mask(readouts: RadialReadouts, shells: int = 10) -> np.ndarray:
    """KWIC selection ``[n_spokes, ncol]``: shell ``s`` keeps the ``s`` spokes
    either side of the middle of each shot (``Seg``), shell 1 being the centre.

    Shell ``s`` covers readout radii ``((s-1) r, s r]`` with ``r = |c|max / shells``
    and k = 0 in shell 1, as in ``mrzero-reconstruct-core``.
    """
    if isinstance(shells, bool) or not isinstance(shells, (int, np.integer)) or shells < 1:
        raise ValueError("KWIC shell count must be a positive integer.")
    position = position_in_shot(readouts.shot)
    _, shot_index = np.unique(readouts.shot, return_inverse=True)
    shot_length = np.bincount(shot_index)[shot_index]
    distance = np.abs(position - (shot_length - 1) // 2)
    radius = np.abs(np.arange(readouts.data.shape[2]) - readouts.center_col)
    shell = np.clip(np.ceil(radius / radius.max() * shells), 1, shells)
    return distance[:, None] <= shell[None, :]


def default_shape(readouts: RadialReadouts) -> Tuple[int, int, int]:
    """Native image matrix: base resolution along every encoded axis."""
    n = readouts.base_resolution
    return (n, n, n) if readouts.ndim == 3 else (n, n, 1)


def radial_reconstruct(readouts: RadialReadouts,
                       shape: Optional[Sequence[int]] = None,
                       fov: Optional[Sequence[float]] = None,
                       spoke_order: str = "interleaved",
                       kwic_shells: Optional[int] = None,
                       device: Optional[str] = None) -> Tuple[torch.Tensor, Tuple[float, ...]]:
    """Density-compensated adjoint NUFFT of radial twix spokes.

    Args:
        readouts: from :func:`read_radial`.
        shape: image matrix (x, y, z); default :func:`default_shape`. A matrix
            smaller than the base resolution drops the outer samples (lower
            resolution, same FOV).
        fov: field of view (x, y, z) in metres; default the readout FOV of the
            header on every axis (radial sampling is isotropic).
        spoke_order: 3D only, see the module docstring.
        kwic_shells: None for plain NUFFT, else the KWIC shell count.
        device: NUFFT device, ``"cuda"`` (cuFINUFFT) or ``"cpu"`` (FINUFFT).
            None uses the GPU when PyTorch sees one and cuFINUFFT is
            installed, else the CPU.

    Returns:
        ``(coil_images, spacing_mm)``: complex ``[nx, ny, nz, ncoils]`` and
        the voxel size along x, y, z.
    """
    shape = tuple(int(n) for n in (default_shape(readouts) if shape is None else shape))
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("NUFFT shape must contain three positive integers.")
    active = [axis for axis, size in enumerate(shape) if size > 1]
    if len(active) != readouts.ndim:
        raise ValueError(
            f"This radial scan is {readouts.ndim}D: the NUFFT shape needs "
            f"{readouts.ndim} axes larger than one, got {shape}."
        )
    fov_header = readouts.fov_mm[0] * 1e-3
    fov = (fov_header,) * 3 if fov is None else tuple(float(f) for f in fov)

    n_spokes, ncoils, ncol = readouts.data.shape
    radius = np.arange(ncol) - readouts.center_col                   # readout steps from k = 0
    directions = spoke_directions(readouts, spoke_order)              # [spokes, 3]
    # omega = 2 pi k FOV / N with k = c / (os * FOV_header).
    scale = np.array([2 * np.pi * fov[a] / (readouts.oversampling * fov_header * shape[a])
                      for a in range(3)])
    omega = directions[:, None, :] * radius[None, :, None] * scale   # [spokes, ncol, 3]

    data = readouts.data
    if readouts.inversion:
        data = data * inversion_signs(readouts).astype(np.float32)[:, None, None]

    keep = np.ones((n_spokes, ncol), dtype=bool)
    if readouts.ndim == 3:   # navigator readouts repeat one direction: not imaging data
        _, _, navigator = phyllotaxis_index(readouts.spoke, readouts.shot, spoke_order)
        keep[navigator] = False
    if kwic_shells is not None:
        keep &= kwic_spoke_mask(readouts, kwic_shells)
    # Keep the samples inside the sphere (ellipsoid) inscribed in the grid band,
    # |omega| < pi. Testing each axis separately would keep the cube corners,
    # reached only by diagonal spokes: their density weight is the largest, so
    # this direction-dependent sampling would dominate the image.
    keep &= np.linalg.norm(omega[..., active], axis=-1) < np.pi
    if not keep.any():
        raise ValueError("No radial sample falls inside the NUFFT grid.")

    # Analytic radial density |c|^(d-1), divided by the spokes kept at that radius.
    spokes_at_radius = np.maximum(keep.sum(axis=0), 1)
    weight = np.maximum(np.abs(radius), 0.5) ** (readouts.ndim - 1) / spokes_at_radius
    weight = np.broadcast_to(weight, keep.shape)[keep].astype(np.float32)

    sizes = tuple(shape[a] for a in active)
    operator = nufft.NufftOperator(omega[keep][:, active].T, sizes, device)
    weight_t = torch.as_tensor(weight, device=operator.device)

    images = torch.empty((*sizes, ncoils), dtype=torch.complex64)
    for coil in range(ncoils):                     # one coil at a time bounds the memory
        samples = torch.as_tensor(data[:, coil, :][keep], device=operator.device)
        images[..., coil] = operator.adjoint(samples * weight_t).cpu()
    images = images.reshape(*shape, ncoils)
    spacing = tuple(f * 1e3 / n for f, n in zip(fov, shape))
    return images, spacing

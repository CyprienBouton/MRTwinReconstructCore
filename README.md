# MRTwin Reconstruct Core

Python reconstruction core for **Siemens twix raw MRI data** (`.dat`). It reads
the raw k-space with [twixtools](https://github.com/pehses/twixtools) and
reconstructs it with a centred FFT, POCS partial Fourier, GRAPPA or
wavelet-regularized compressed sensing. Siemens radial scans (2D golden
angle, 3D spiral phyllotaxis) are reconstructed by NUFFT or KWIC from the `.dat`
alone. Given the Pulseq `.seq` that was played, it also runs the reconstructions of the sister package `mrzero-reconstruct-core`
(NUFFT, KWIC, inversion-recovery "Zero-filled" CS) on the measured data.
Results are returned as SimpleITK images.

The package contains no 3D Slicer code, so it can be used and tested on its own.

| | |
|---|---|
| Distribution name | `mrtwin-reconstruct-core` |
| Import package | `MRTwinReconstructCoreLib` |
| Sister package | `mrzero-reconstruct-core` (MRzero simulated signals, same layout and API) |

> **Naming.** Despite the "MRTwin" name, this package reads Siemens **twix**
> files. It is unrelated to the PyPI package `mrtwin`. The import name is kept
> for compatibility with the Slicer extension `MRTwixReconstruct`.

## Used by

The 3D Slicer extension **MRTwixReconstruct** (`SlicerExtensions/MRTwixReconstruct`,
module `MRTwinReconstruct`). It imports
`MRTwinReconstructCoreLib.MRTwinReconstructLogic` and calls
`runReconstruction(path, method)`. If the package is missing, the extension
installs it from this GitHub repository with `slicer.util.pip_install`.

## Reconstruction methods

| `method` | What it does | Needs |
|---|---|---|
| `"FFT"` | Zero-pads k-space so that the scanner-reported centre is at `n // 2`, then applies a unitary centred inverse FFT. | — |
| `"POCS"` | Completes one-sided partial-Fourier k-space by POCS (smooth-phase constraint) along `pocs_dim`, then FFT. | — |
| `"GRAPPA"` | Calibrates a GRAPPA kernel on the ACS lines (separate `refscan` if present and compatible, otherwise the fully sampled centre of the image data) and fills the missing lines (vendored `ggrappa`), then FFT. | — (GPU used when available) |
| `"CS"` | L1-wavelet SENSE (FISTA) on the acquired samples, coil sensitivities from the k-space centre. Same solver as MRzero's "Zero-filled", without discarding any line. | — |
| `"NUFFT"` | Density-compensated adjoint NUFFT: on the trajectory of the sequence, or on the spoke angles rebuilt from the counters of a Siemens radial scan. | Siemens radial `.dat` or `sequencePath`; FINUFFT (CPU) or cuFINUFFT (GPU) |
| `"KWIC"` | Shot-centred readout windows in concentric k-space shells, then NUFFT. Shots = `Seg` counter (radial `.dat`) or inversion pulses (`.seq`). | Siemens radial `.dat` or `sequencePath`; FINUFFT (CPU) or cuFINUFFT (GPU) |
| `"Zero-filled"` | Inversion recovery: drops lines acquired with an irregular recovery time, then L1-wavelet CS. | `sequencePath` |

Method names are case-insensitive. FFT, POCS and GRAPPA return the
root-sum-of-squares (RSS) of the coil images; CS, Zero-filled return the
magnitude of a coil-combined image.

### Two pipelines

* **Twix counters** (default). k-space positions come from the MDH counters
  (Col, Lin, Par) of the `image` data. Works for any Cartesian Siemens scan
  that holds one image (see *Known limitations*). Methods FFT, POCS, GRAPPA, CS.
* **Radial twix** (no `sequencePath`, `sKSpace.ucTrajectory = 2`). Methods
  NUFFT and KWIC. The `.dat` stores the spoke number (`Lin`) and shot (`Seg`)
  of every readout but not its angle, which is rebuilt from a fixed rule
  (`radial.py`):
  * 2D: spoke `n` at `n · 111.25°` (golden angle) in the readout/phase plane.
  * 3D (koosh ball): the CBO_BEAT "double phyllotaxis" (trajectory choice 4,
    reorder InterleavedSI; `BEAT_PhyllotaxisRadialTraj3D.h`, after Piccini et
    al., MRM 2011, doi:10.1002/mrm.22898). The first readout of every shot is
    a superior-inferior self-navigation readout at the pole, left out of the
    image. Imaging readout `j = 1 … L−1` of shot `k = 0 … S−1` has
    `n = (j−1)·S + k + 1` (`N = S·(L−1)`), polar angle `θ_n = π/2·√(2n/N)`
    for `n ≤ N/2`, `π − π/2·√(2(N−n)/N)` otherwise, azimuth
    `φ_n = n · 137.51°`; direction (read, phase, slice) =
    `(cos φ sin θ, sin φ sin θ, cos θ)`. Every shot sweeps from the north to
    the south pole (`spoke_order="interleaved"`, default; `"sequential"` uses
    `n = Lin` without navigator).
  * Inversion recovery (`sPrepPulses.ucInversion ≠ 1`): early readouts of a
    shot have negative magnetization and, with the double phyllotaxis, cover
    the same lines as the late ones. Each position in the shot is multiplied by
    the sign of its coil-combined k = 0 signal relative to the last readout
    (one sign per position: tissues nulling at another time keep some
    cancellation).

  Samples are `c = col − CenterCol` steps of `1/(os·FOV)` from k = 0 (readout
  oversampling `os` and FOV from the header). Only samples inside the sphere
  `‖ω‖ < π` inscribed in the grid band are used. Density compensation is the
  analytic `|c|^(d−1)`, divided by the number of spokes kept at that radius
  (so KWIC stays scaled). Default matrix: base resolution on every encoded
  axis (256³ for a 3D scan at base resolution 256); a smaller matrix drops the
  outer samples. Voxel size = readout FOV / matrix. Coils are processed one at
  a time with cuFINUFFT on the GPU, or FINUFFT on the CPU (see
  [NUFFT backend](#nufft-backend)); the GPU is much faster for 3D.
* **Pulseq trajectory** (`sequencePath=` / `--sequence`). For data acquired
  with a Pulseq sequence: every ADC sample of the `.dat`, in acquisition order
  (`RecoMRTwin.get_adc_signal()`), takes the place of the MRzero simulated
  signal in `mrzero-reconstruct-core`. k-space positions and inversion timing
  come from the `.seq`, so the counters are not needed (Pulseq sequences often
  leave them unset). All methods. The output geometry matches
  `mrzero-reconstruct-core`, so a scan and its MRzero simulation overlay in
  Slicer. Needs the `pulseq` extra. The `.seq` must be the exact file that
  was played: its ADC sample count must equal the number of samples in the
  `.dat`, otherwise an error is raised.

## Installation

```bash
# from GitHub
python -m pip install "git+https://github.com/CyprienBouton/MRTwinReconstructCore.git"

# from a clone (editable, with test dependencies)
python -m pip install -e ".[test]"

# with the Pulseq pipeline (NUFFT, KWIC, Zero-filled; pulls mrzero-reconstruct-core)
python -m pip install -e ".[pulseq,test]"
```

Requirements: Python ≥ 3.9, `numpy`, `torch`, `finufft`, `scipy`, `tqdm`, `SimpleITK`,
`gt-twixtools` (installed automatically; this is the PyPI distribution of
`pehses/twixtools`, import name `twixtools`). Do not install the older
`twixtools` distribution alongside it: both provide the same `twixtools`
module.

**In 3D Slicer**, install from the Slicer Python console
(`slicer.util.pip_install("git+https://github.com/CyprienBouton/MRTwinReconstructCore.git")`)
or let the extension do it. Installing into your system Python does not make
the package available inside Slicer.

### NUFFT backend

NUFFT and KWIC use
[cuFINUFFT](https://finufft.readthedocs.io/en/latest/c_gpu.html) on a CUDA GPU
and [FINUFFT](https://finufft.readthedocs.io) on the CPU, in single precision.
With `nufft_device=None` (the default) the GPU is used when PyTorch sees one
and cuFINUFFT is installed, the CPU otherwise; `nufft_device="cpu"` or
`"cuda"` (`--nufft-device`) forces one. FINUFFT is installed with the package
(2.5.1 is the last release for Python 3.9 / 3D Slicer 5.8). cuFINUFFT is
Linux-only and needs a CUDA 12 driver and a CUDA build of PyTorch:

```bash
python -m pip install -e ".[cufinufft]"
```

PyTorch must be built for a CUDA version the driver supports
(`torch.cuda.is_available()` must be `True`); otherwise the CPU is used.

### BART

Not needed by any method of this package. The vendored BART bindings
(`MRTwinReconstructCoreLib.bart_python`) are kept so that both cores share the
same `reco_utils`; to use them (`reco_utils.run_bart`), install the
[BART](https://mrirecon.github.io/bart/) binary and set `BART_TOOLBOX_PATH`
(or install it in `/usr/local/bin`, `/usr/bin`, or inside WSL on Windows).

## Quick start

```python
import SimpleITK as sitk
from MRTwinReconstructCoreLib import MRTwinReconstructLogic

logic = MRTwinReconstructLogic()
image, kspace, raw_kspace = logic.runReconstruction(
    "meas_MID00042.dat",
    "POCS",
    pocs_dim=1,            # partial Fourier along Lin
)
sitk.WriteImage(image, "image.nii.gz")

# Siemens 3D radial (spiral phyllotaxis), no .seq needed
image, kspace, raw_kspace = logic.runReconstruction(
    "meas_MID00025_radial.dat", "NUFFT", nufft_shape=(128, 128, 128),
    nufft_device="cuda",
)

# Pulseq acquisition: reconstruct with the trajectory of the played .seq
image, kspace, raw_kspace = logic.runReconstruction(
    "meas_MID00043.dat", "KWIC", sequencePath="radial.seq",
    nufft_shape=(128, 128, 1), nufft_fov=(0.3, 0.3, 0.005),
)
```

### Command line

`pip install -e .` installs the `mrtwix-reconstruct` command
(`python examples/reconstruct_twix.py` runs the same thing):

```bash
mrtwix-reconstruct meas_*.dat --method CS --reg-cs 0.05 -o out/ [--plot]
mrtwix-reconstruct radial.dat --method KWIC --nufft-shape 128 128 128 --nufft-device cuda -o out/
mrtwix-reconstruct meas_*.dat --sequence radial.seq --method KWIC --kwic-shells 10 -o out/
mrtwix-reconstruct --help
```

Each successful reconstruction writes the image, reconstruction k-space and
raw k-space as NIfTI files.

## API

### `MRTwinReconstructLogic` (`MRTwinReconstructCoreLib.MRTwinReconstructCore`)

`runReconstruction(twixPath, method="FFT", apply_centering=True, pocs_iterations=30, pocs_device="cpu", pocs_dim=0, kernelSize=(4, 1, 5), reg=1e-4, af=None, sequencePath=None, reg_cs=0.1, calib_kernel="6:6:2", tol=0.1, reference_scan="mode", doRemoveNavigator=True, nufft_shape=None, nufft_fov=None, kwic_shells=10, kwic_shot_starts=None, nufft_device=None, spoke_order="interleaved")`

| Argument | Meaning |
|---|---|
| `twixPath` | Siemens `.dat` file (the last measurement of a multi-RAID file is used) |
| `method` | One of `METHODS`: `"FFT"`, `"POCS"`, `"GRAPPA"`, `"CS"`, `"NUFFT"`, `"KWIC"`, `"Zero-filled"` |
| `apply_centering` | Twix-counter pipeline: zero-pad so that the scanner-reported k-space centre is at `n // 2` |
| `pocs_iterations`, `pocs_device`, `pocs_dim` | POCS iterations, torch device, partial-Fourier axis (0 = Col, 1 = Lin, 2 = Par) |
| `kernelSize`, `reg`, `af` | GRAPPA kernel `(ky, kz, kx)`, Tikhonov regularisation, acceleration `(af_y, af_z)` (`None` = detected) |
| `sequencePath` | Pulseq `.seq` (or trusted pickled MRzero `.pkl`) played on the scanner; switches to the Pulseq pipeline |
| `reg_cs`, `calib_kernel` | CS / Zero-filled L1-wavelet weight; CS calibration window `"x:y:z"` |
| `tol`, `reference_scan` | Zero-filled: relative tolerance on the recovery time, reference (`"mode"` or `"min"`) |
| `doRemoveNavigator` | Pulseq pipeline: discard navigator blocks of inversion-recovery sequences |
| `nufft_shape`, `nufft_fov`, `nufft_device` | NUFFT/KWIC matrix `(x, y, z)` (`None` = base resolution for a radial `.dat`, `(128, 128, 1)` with a `.seq`), FOV in metres (`None` = header readout FOV, or estimated from a radial `.seq`), `"cuda"` (cuFINUFFT), `"cpu"` (FINUFFT) or `None` (GPU if available) |
| `kwic_shells`, `kwic_shot_starts` | KWIC shell count; with a `.seq`, zero-based shot-start repetitions (`None` = inversion pulses). Radial `.dat`: shots are the `Seg` counter |
| `spoke_order` | 3D radial `.dat`: `"interleaved"` (CBO_BEAT double phyllotaxis with navigator, default) or `"sequential"` mapping of spokes onto the phyllotaxis |

Returns `(image_sitk, reconstruction_kspace_sitk, raw_kspace_sitk)`: the
magnitude image, the k-space that produced it and the raw k-space (for NUFFT
and KWIC, the Cartesian spectrum of the image, since non-Cartesian samples have
no grid). The two k-space volumes are log-compressed RSS magnitudes normalised
to [0, 1], for display. Twix-counter pipeline: unit spacing, Lin axis flipped.
Pulseq pipeline: spacing in mm from the k-space step, centred on the origin,
MRzero image direction.

`runMultipleReconstructions(twixPaths, method="FFT", **kwargs)` runs several
files and returns a list of `{"filename", "result", "error"}`.

Static helpers: `kspace_to_sitk`, `make_sitk_image`, `center_origin`.

### `RecoMRTwin` (lower level)

| Method | Purpose |
|---|---|
| `get_kspace(apply_centering=False)` | Image k-space `[Col, Lin, Par, Cha]` |
| `get_refscan_kspace(image_shape)` | Separate GRAPPA reference scan, or `None` |
| `get_adc_signal()` | Every ADC sample in acquisition order `[n_samples, ncoils]` (MRzero signal layout) |
| `cs_reconstruct(kspace, regularization, calib_kernel)` | L1-wavelet SENSE on the acquired samples → complex image |
| `center_kspace(kspace)` | Zero-pad so that the twix centre is at `n // 2` |
| `fft_reconstruct(kspace)` | Unitary centred inverse FFT → coil images |
| `pocs_partial_fourier(kspace, dim_pf, number_of_iterations, center_index)` | POCS → completed k-space |
| `get_acs_from_kspace(kspace, center)` | Largest fully sampled block around the centre |
| `grappa_reconstruct(kspace, acs, af, kernel_size, reg)` | GRAPPA → filled k-space |
| `get_spacing(shape)` | Voxel size in mm (currently always 1 mm) |

### `reco_utils` (shared with the MRzero package)

Centred FFTs, centring by zero-padding, ACS / acceleration detection, GRAPPA,
POCS partial Fourier, BART calls and SimpleITK conversion. This file is kept
identical in both reconstruction cores.

## Conventions and methods

* **Arrays.** twixtools returns `[Par, Lin, Cha, Col]` after squeezing; the
  package works on `[Col, Lin, Par, Cha]` = `[nx, ny, nz, ncoils]`.
  Unacquired samples are exactly zero.
* **Centring.** The scanner-reported centre (`kspace_center_col/lin/par`) is
  moved to index `n // 2` by zero-padding (the `fftshift` convention).
  Already-centred axes are unchanged; asymmetric axes are padded to an even
  size; nothing is cropped.
* **POCS.** A real object has a Hermitian-symmetric k-space; MR images have a
  smooth phase instead. The phase `φ` is estimated from the symmetric,
  Gaussian-weighted centre of k-space, then the algorithm alternates
  `x ← |x|·e^{iφ}` in image space and "put the acquired samples back" in
  k-space. Only the partial-Fourier axis is iterated (the other axes stay in
  image space). Acquired samples are returned unchanged.
* **GRAPPA.** Each missing sample is a linear combination of the acquired
  neighbours of all coils, `s_j(k) = Σ_c Σ_d w_{j,c,d} s_c(k + d)`. The
  weights are fitted on the ACS by Tikhonov-regularised least squares,
  `W = (SᴴS + λ²σ_max I)⁻¹ SᴴT` with `λ = reg`.
* **Compressed sensing.** FISTA solves
  `argmin_x ½‖P F S x − y‖² + λ‖Ψx‖₁` with centred PyTorch FFTs and
  orthonormal Haar wavelets (`compressed_sensing.py`, identical to the MRzero
  package). P keeps the acquired samples (all of them for CS, the lines with a
  regular recovery time for Zero-filled). y is scaled to a maximum of 1, so
  `reg_cs` does not depend on the receiver gain. Coil sensitivities S are
  normalised low-frequency coil images from the central `calib_kernel` window.

## Repository structure

```text
MRTwixReconstructCore/
├── README.md
├── pyproject.toml
├── .gitignore
├── MRTwinReconstructCoreLib/
│   ├── __init__.py               # public API, __version__
│   ├── MRTwinReconstructCore.py  # MRTwinReconstructLogic (used by Slicer)
│   ├── RecoMRTwin.py             # twix reading + reconstruction back-ends
│   ├── cli.py                    # mrtwix-reconstruct command
│   ├── compressed_sensing.py     # wavelet-regularized SENSE (same as the MRzero package)
│   ├── radial.py                 # radial twix without .seq: golden angle / phyllotaxis, NUFFT, KWIC
│   ├── reco_utils.py             # shared with the MRzero package (keep identical)
│   ├── ggrappa/                  # vendored GRAPPA (BSD-3-Clause, see LICENSE)
│   └── bart_python/              # vendored BART bindings (BSD-3-Clause, see LICENSE)
├── docs/
│   └── radial_twix_reconstruction.tex/.pdf  # radial .dat without .seq: assumptions, equations, checks
├── examples/
│   └── reconstruct_twix.py
└── tests/                        # synthetic-data tests, no .dat file needed
```

## Development

```bash
python -m pip install -e ".[test]"
python -m pytest
```

The tests replace the twix reader with a synthetic multi-coil phantom, so no
raw data are needed. Never commit `.dat` files: they may contain patient data
(`.gitignore` excludes them).

## Licences

* **This package:** no licence has been chosen yet. Add a `LICENSE` file
  before publishing.
* **`ggrappa/`** — vendored from [gGRAPPA](https://github.com/mbertrait/ggrappa)
  (Maxime Bertrait and gGRAPPA collaborators) through the fork
  [CyprienBouton/ggrappa](https://github.com/CyprienBouton/ggrappa), commit
  `39cfab0`. BSD 3-Clause, `ggrappa/LICENSE` (upstream's `pyproject.toml`
  says MIT but its `LICENSE` file is BSD-3-Clause). Local change: the kernel
  sliding range in `application.py` (`- sbl + 1` instead of `- sbl - 1`), which
  left the last k-space lines/partitions unfilled.
* **`bart_python/`** — vendored from the Python bindings of
  [BART](https://github.com/mrirecon/bart) (`python/bart.py`, `cfl.py`,
  `wslsupport.py`). BSD 3-Clause, `bart_python/LICENSE`. Local changes: module
  renamed to `bart_python.py`, package-relative imports, WSL path helpers.
* Runtime dependencies: twixtools / `gt-twixtools` (MIT), PyTorch
  (BSD-style), NumPy/SciPy (BSD-3-Clause), SimpleITK (Apache-2.0), tqdm
  (MIT/MPL-2.0).

## Known limitations

* Siemens twix (`.dat`, VB and VD/VE/XA) only. GE, Philips, Canon or ISMRMRD
  raw data are not read.
* Twix-counter pipeline: one image per file, i.e. only Par, Lin, Cha and Col may
  be larger than 1 (single-slice 2D or one 3D slab). Multi-slice, echoes,
  cine phases, repetitions, segments, sets or averages raise an error. The
  voxel size is not read from the twix header (always 1 mm) and readout
  oversampling is not removed.
* Pulseq pipeline: only for scans played with a Pulseq sequence and that exact
  `.seq`. Product (vendor) sequences have no `.seq`: for them Zero-filled is
  not available, and NUFFT/KWIC only for radial scans (see below). Repeated k-space positions
  (averages, reference lines duplicating image lines) are summed by the
  Cartesian gridding.
* GRAPPA has only been tested on synthetic data; acceleration detection
  assumes a regular Cartesian pattern (no CAIPIRINHA shift).
* Radial twix without `.seq`: the spoke angles are not stored in the `.dat`;
  they are rebuilt with the 2D golden angle or the CBO_BEAT 3D double
  phyllotaxis above (verified on a FREEMAX T1MES scan; see
  `docs/radial_twix_reconstruction.pdf`). A sequence using another ordering (other increment, per-shot
  rotation, interleaves starting exactly at the pole) reconstructs
  wrongly without any error. One image per file (no slices, echoes, cine
  phases or repetitions); no motion correction or self-navigation.

"""Reconstruct Siemens twix files and save the results as NIfTI.

Example::

    mrtwix-reconstruct meas_*.dat --method GRAPPA -o out/
    mrtwix-reconstruct radial.dat --method NUFFT --nufft-shape 128 128 128 -o out/
    mrtwix-reconstruct meas_*.dat --sequence seq.seq --method KWIC -o out/

Writes ``<name>_<method>_image.nii.gz``, ``<name>_<method>_kspace.nii.gz``
and ``<name>_raw_kspace.nii.gz`` for every input file, and an optional PNG of
the raw sampling pattern (``--plot``, requires matplotlib).
"""

import argparse
import os

import SimpleITK as sitk

from . import METHODS, MRTwinReconstructLogic


def _method(name):
    """Case-insensitive match of a method name against METHODS."""
    for method in METHODS:
        if method.upper() == name.strip().upper():
            return method
    raise argparse.ArgumentTypeError(f"invalid method {name!r} (choose from {', '.join(METHODS)})")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("twix", nargs="+", help="Siemens .dat file(s)")
    parser.add_argument("--method", default="FFT", type=_method,
                        help=f"one of {', '.join(METHODS)} (default: FFT)")
    parser.add_argument("--sequence",
                        help="Pulseq .seq played on the scanner (or trusted MRzero .pkl): place the "
                             "ADC samples with its trajectory; required by Zero-filled, and by NUFFT / "
                             "KWIC unless the .dat is a Siemens radial scan")
    parser.add_argument("--pocs-dim", type=int, default=0,
                        help="partial-Fourier axis for POCS (0=Col, 1=Lin, 2=Par)")
    parser.add_argument("--reg-cs", type=float, default=0.1,
                        help="L1-wavelet weight for CS and Zero-filled (default: 0.1)")
    parser.add_argument("--nufft-shape", nargs=3, type=int, default=None,
                        metavar=("NX", "NY", "NZ"),
                        help="NUFFT/KWIC image matrix (default: base resolution for a radial "
                             ".dat, 128 128 1 with --sequence)")
    parser.add_argument("--nufft-fov", nargs=3, type=float, metavar=("FX", "FY", "FZ"),
                        help="NUFFT/KWIC field of view in metres (default: header readout FOV for a "
                             "radial .dat, estimated from the radial .seq otherwise)")
    parser.add_argument("--nufft-device", help="NUFFT/KWIC device: cuda (cuFINUFFT) or cpu "
                        "(FINUFFT); default: the GPU when available")
    parser.add_argument("--kwic-shells", type=int, default=10,
                        help="number of equal-width KWIC shells (default: 10)")
    parser.add_argument("--kwic-shot-starts", nargs="+", type=int,
                        help="with --sequence: zero-based shot-start repetition indices (default: "
                             "inversion pulses); without it the shots are the Seg counter")
    parser.add_argument("--spoke-order", choices=("sequential", "interleaved"),
                        default="interleaved",
                        help="3D radial .dat without --sequence: spoke n of the spiral "
                             "phyllotaxis is Lin (sequential) or spoke j of shot k is "
                             "j*shots+k (interleaved, Piccini; default)")
    parser.add_argument("-o", "--output", default=".", help="output directory")
    parser.add_argument("--plot", action="store_true",
                        help="save a PNG of the raw k-space sampling pattern")
    args = parser.parse_args(argv)

    os.makedirs(args.output, exist_ok=True)
    logic = MRTwinReconstructLogic()
    failed = False
    for twix in args.twix:
        entry, = logic.runMultipleReconstructions(
            [twix], method=args.method, sequencePath=args.sequence,
            pocs_dim=args.pocs_dim, reg_cs=args.reg_cs,
            nufft_shape=args.nufft_shape, nufft_fov=args.nufft_fov,
            nufft_device=args.nufft_device, kwic_shells=args.kwic_shells,
            kwic_shot_starts=args.kwic_shot_starts, spoke_order=args.spoke_order)
        name = os.path.splitext(os.path.basename(entry["filename"]))[0]
        if entry["error"] is not None:
            failed = True
            print(f"[ERROR] {name}: {entry['error']}")
            continue
        image, kspace, raw_kspace = entry["result"]
        prefix = os.path.join(args.output, name)
        sitk.WriteImage(image, f"{prefix}_{args.method}_image.nii.gz")
        sitk.WriteImage(kspace, f"{prefix}_{args.method}_kspace.nii.gz")
        sitk.WriteImage(raw_kspace, f"{prefix}_raw_kspace.nii.gz")
        print(f"[OK] {name} -> {prefix}_*.nii.gz")

        if args.plot:
            import matplotlib.pyplot as plt

            raw = sitk.GetArrayFromImage(raw_kspace)       # [Par, Lin, Col]
            sampled = raw.sum(axis=0) > 0                  # [Lin, Col]
            plt.imshow(sampled, cmap="gray", aspect="auto")
            plt.xlabel("Col")
            plt.ylabel("Lin")
            plt.title(f"{name}: acquired k-space positions")
            plt.savefig(f"{prefix}_sampling.png", dpi=150)
            plt.close()

    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

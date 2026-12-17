"""Train the full GC-Diffusion model on single-property SGeMS volumes.

Python 3.10+ with NumPy and PyTorch. Install dependencies with
    python -m pip install "numpy>=1.23" "torch>=2.5,<3"

Keep data and training outputs outside the source directory. For example,
    python train_gc_diffusion.py --data-dir ../data/train --output-dir ../runs/full --epochs 1000

Pass --device cpu for CPU training. To continue a run, use the same options,
increase --epochs and add --resume ../runs/full/resume_last.pt.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from gc_diffusion import (
    BETA_END,
    BETA_START,
    DIFFUSION_STEPS,
    FFT_EPSILON,
    FFT_WEIGHT,
    GPM_DENSITY_XYZ,
    SNR_GAMMA,
    build_model,
    coordinate_grid,
)


def load_sgems(path):
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        width, height, depth = map(int, stream.readline().split())
        if stream.readline().strip() != "1":
            raise ValueError(f"Expected one property in {path}")
        if not stream.readline().strip():
            raise ValueError(f"Missing property name in {path}")
        data = np.loadtxt(stream, dtype=np.float32, ndmin=1).reshape(-1)
    if min(width, height, depth) <= 0 or data.size != width * height * depth:
        raise ValueError(f"Invalid SGEMS grid dimensions or voxel count in {path}")
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite voxel in {path}")
    return data.reshape(depth, height, width)


class FoldDataset(Dataset):
    def __init__(self, files, cache=True):
        self.files = files
        self.cache = {} if cache else None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        if self.cache is not None and index in self.cache:
            return self.cache[index]
        volume = load_sgems(self.files[index])
        lo, hi = volume.min(), volume.max()
        volume = (volume - lo) / (hi - lo) * 2.0 - 1.0 if hi > lo else np.zeros_like(volume)
        tensor = torch.from_numpy(volume).unsqueeze(0)
        if self.cache is not None:
            self.cache[index] = tensor
        return tensor


def dataset_fingerprint(files):
    fingerprint = hashlib.sha256()
    for path in files:
        fingerprint.update(path.name.encode("utf-8") + b"\x00")
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    return fingerprint.hexdigest()


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def atomic_save(value, path):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def capture_rng(device):
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, has_gauss, cached_gaussian),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device, seed, reset_cuda_rng):
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state(
        (name, np.array(keys, dtype=np.uint32), position, has_gauss, cached_gaussian)
    )
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        if reset_cuda_rng:
            torch.cuda.manual_seed(seed)
            print(f"CUDA RNG reseeded to {seed}.", flush=True)
        else:
            try:
                torch.cuda.set_rng_state(state["cuda"], device=device)
            except RuntimeError as exc:
                raise RuntimeError(
                    "CUDA RNG restore failed. Use --reset-cuda-rng to reseed it."
                ) from exc


def inference_checkpoint(state):
    return {key: state[key] for key in ("epoch", "model", "training_config")}


def recover_log(path, epoch):
    """Drop log rows written after the checkpoint if the earlier job was interrupted."""
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        rows = [
            row for row in reader if len(row) == 3 and row[0].isdigit() and int(row[0]) <= epoch
        ]
    if header is not None:
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        os.replace(temporary, path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the full GC-Diffusion model")
    parser.add_argument("--resume", type=Path, help="Continue a run from resume_last.pt")
    parser.add_argument(
        "--conditioning",
        choices=("manuscript", "legacy"),
        default="manuscript",
        help="Random X/Y sections with -1 fill or one Z section with 0 fill",
    )
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Directory of training .sgems volumes"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Output directory for this training run"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2000,
        help="Final epoch number, including completed epochs",
    )
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--cache-data",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cache volumes in memory (requires --workers 0)",
    )
    parser.add_argument("--no-amp", action="store_true", help="Train entirely in float32")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--reset-cuda-rng",
        action="store_true",
        help="Reseed CUDA when resuming across PyTorch/CUDA RNG formats",
    )
    args = parser.parse_args(argv)
    if min(args.epochs, args.save_every, args.batch_size, args.lr, args.base_ch) <= 0:
        parser.error(
            "epochs, save interval, batch size, learning rate and base channels must be positive"
        )
    if not math.isfinite(args.lr) or args.base_ch % 16:
        parser.error("learning rate must be finite and base channels must be a multiple of 16")
    if args.workers < 0 or (args.workers > 0 and args.cache_data):
        parser.error("--workers must be nonnegative, and workers > 0 require --no-cache-data")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must lie between 0 and 2**32 - 1")
    if args.reset_cuda_rng and (args.resume is None or args.device != "cuda"):
        parser.error("--reset-cuda-rng requires --resume with CUDA")
    return args


def train(args):
    files = sorted(path for path in args.data_dir.glob("*.sgems") if path.is_file())
    if not files:
        raise ValueError(f"No .sgems files under {args.data_dir}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the current PyTorch environment")
    amp = device.type == "cuda" and not args.no_amp
    run_config = {
        "model": "GC-Diffusion",
        "conditioning": args.conditioning,
        "base_ch": args.base_ch,
        "gpm_xyz": list(GPM_DENSITY_XYZ),
        "gpm_trainable": False,
        "diffusion_steps": DIFFUSION_STEPS,
        "linear_beta": [BETA_START, BETA_END],
        "min_snr_gamma": SNR_GAMMA,
        "mse_weight": 0.5,
        "mae_weight": 0.5,
        "fft_weight": FFT_WEIGHT,
        "fft_epsilon": FFT_EPSILON,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "amp": amp,
        "device": args.device,
        "workers": args.workers,
        "training_volumes": len(files),
        "dataset_sha256": dataset_fingerprint(files),
    }
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()) and (args.resume is None or args.resume.resolve().parent != out):
        raise FileExistsError(f"Use an empty output directory or resume this run from {out}")

    seed_all(args.seed)
    model = build_model(args.base_ch, args.conditioning).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    dataset = FoldDataset(files, cache=args.cache_data)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    logfile = out / "training.csv"
    start_epoch = 0
    if args.resume is not None:
        checkpoint = load_checkpoint(args.resume)
        if (
            not {"epoch", "model", "optimizer", "scaler", "rng", "training_config"}
            <= checkpoint.keys()
        ):
            raise ValueError("--resume requires the full resume_last.pt produced by this script")
        saved_config = checkpoint["training_config"]
        differences = sorted(
            key
            for key in run_config.keys() | saved_config.keys()
            if key not in saved_config
            or key not in run_config
            or saved_config[key] != run_config[key]
        )
        if differences:
            raise ValueError("Resume configuration differs in: " + ", ".join(differences))
        start_epoch = int(checkpoint["epoch"])
        if start_epoch >= args.epochs:
            raise ValueError("--epochs must exceed the epoch in the resume checkpoint")
        if any(
            path.stem.removeprefix("epoch_").isdigit() and int(path.stem[6:]) > start_epoch
            for path in out.glob("epoch_*.pt")
        ):
            raise ValueError(
                "Output contains newer checkpoints. Resume the latest run or select a new directory."
            )
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        restore_rng(checkpoint["rng"], device, args.seed, args.reset_cuda_rng)
        weights_path = out / f"epoch_{start_epoch}.pt"
        if not weights_path.exists():
            atomic_save(inference_checkpoint(checkpoint), weights_path)
        recover_log(logfile, start_epoch)
        del checkpoint

    metadata = dict(
        run_config,
        source="resume" if args.resume else "fresh",
        target_epoch=args.epochs,
        start_epoch=start_epoch,
        save_every=args.save_every,
        torch=str(torch.__version__),
        cache_data=args.cache_data,
        reset_cuda_rng=args.reset_cuda_rng,
    )
    (out / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("START", json.dumps(metadata), flush=True)
    coordinates = {}
    parameters = list(model.parameters())
    for epoch in range(start_epoch + 1, args.epochs + 1):
        before = time.perf_counter()
        model.train()
        total = torch.zeros((), device=device)
        for x0 in loader:
            x0 = x0.to(device, non_blocking=device.type == "cuda")
            shape = tuple(x0.shape[-3:])
            if shape not in coordinates:
                coordinates[shape] = coordinate_grid(shape, "cpu").to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = model.loss(x0, coordinates[shape])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=not amp)
            scaler.step(optimizer)
            scaler.update()
            total.add_(loss.detach() * x0.shape[0])

        average = total.item() / len(dataset)
        if not math.isfinite(average):
            raise FloatingPointError(f"Non-finite loss in epoch {epoch}")
        elapsed = time.perf_counter() - before
        with logfile.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(["epoch", "loss", "seconds"])
            writer.writerow([epoch, f"{average:.8f}", f"{elapsed:.2f}"])
        print(f"epoch {epoch}/{args.epochs} loss={average:.6f} seconds={elapsed:.1f}", flush=True)

        if epoch % args.save_every == 0 or epoch == args.epochs:
            state = {
                "epoch": epoch,
                "model": model.state_dict(),
                "training_config": run_config,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": capture_rng(device),
            }
            atomic_save(state, out / "resume_last.pt")
            atomic_save(inference_checkpoint(state), out / f"epoch_{epoch}.pt")


if __name__ == "__main__":
    train(parse_args())

"""Fine-tune a pretrained backbone on RFMiD (multi-label).

    python -m retina_screen.train

Keeps the epoch with the best validation challenge score, then fits the risk
calibration and the decision thresholds on validation and writes the test metrics.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from timm.optim import create_optimizer_v2
from timm.scheduler import CosineLRScheduler
from timm.utils import ModelEmaV3
from torch.utils.data import DataLoader

from . import config
from .data import FundusDataset, read_split, train_transform
from .evaluate import (
    challenge_score,
    find_mistakes,
    fit_risk_calibration,
    fit_thresholds,
    make_loader,
    predict_logits,
    probabilities,
    report,
)
from .labels import build_targets, select_outputs
from .model import CHECKPOINT_NAME, METRICS_NAME, create_model, pick_device, save_checkpoint

DEFAULT_ARCH = "convnext_tiny.in12k_ft_in1k_384"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arch", default=DEFAULT_ARCH, help="any timm model name")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT)
    parser.add_argument("--cache-root", type=Path, default=config.CACHE_ROOT)
    parser.add_argument("--model-dir", type=Path, default=config.MODEL_DIR)
    args = parser.parse_args(argv)

    torch.manual_seed(config.SEED)
    device = pick_device()

    train_raw = read_split("train", args.data_root)
    outputs = select_outputs(train_raw)
    train_set = FundusDataset(
        args.cache_root / "train",
        train_raw["ID"],
        build_targets(train_raw, outputs),
        train_transform(args.image_size),
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )
    eval_args = (outputs, args.image_size, args.data_root, args.cache_root)
    eval_kwargs = dict(batch_size=args.batch_size * 2, workers=args.workers)
    val_loader, val_targets = make_loader("val", *eval_args, **eval_kwargs)

    model = create_model(args.arch, len(outputs), pretrained=not args.no_pretrained).to(device)
    ema = ModelEmaV3(model, decay=0.998, use_warmup=True)
    # Earlier layers get smaller learning rates: they hold the generic features.
    optimizer = create_optimizer_v2(
        model, opt="adamw", lr=args.lr, weight_decay=0.05, layer_decay=0.8
    )
    steps = args.epochs * len(train_loader)
    scheduler = CosineLRScheduler(
        optimizer, t_initial=steps, warmup_t=len(train_loader), warmup_lr_init=1e-6,
        lr_min=1e-6, t_in_epochs=False,
    )
    criterion = torch.nn.BCEWithLogitsLoss()
    print(f"{args.arch} on {device}: {len(outputs)} outputs, {len(train_set)} training images")

    best = {"score": -1.0}
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started, running = time.time(), 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            loss = criterion(model(images), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            scheduler.step_update(step)
            ema.update(model, step=step)
            running += loss.item()

        val_logits = predict_logits(ema.module, val_loader, device)
        scores = challenge_score(val_targets, val_logits)
        improved = scores["score"] > best["score"]
        if improved:
            best = {
                "score": scores["score"],
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()},
                "val_logits": val_logits,
            }
        print(
            f"epoch {epoch:>2}/{args.epochs}  loss {running / len(train_loader):.4f}  "
            f"val score {scores['score']:.4f}  risk auroc {scores['risk_auroc']:.4f}  "
            f"disease auroc {scores['disease_auroc']:.4f}  mAP {scores['disease_map']:.4f}  "
            f"{time.time() - started:.0f}s{'  *' if improved else ''}",
            flush=True,
        )

    ema.module.load_state_dict(best["state"])
    calibration = fit_risk_calibration(val_targets, best["val_logits"])
    meta = {
        "arch": args.arch,
        "image_size": args.image_size,
        "outputs": outputs,
        "calibration": calibration,
        "thresholds": fit_thresholds(val_targets, probabilities(best["val_logits"], calibration)),
        "best_epoch": best["epoch"],
    }
    save_checkpoint(args.model_dir / CHECKPOINT_NAME, ema.module, meta)

    test_loader, test_targets = make_loader("test", *eval_args, **eval_kwargs)
    test_logits = predict_logits(ema.module, test_loader, device)
    metrics = {
        "arch": args.arch,
        "image_size": args.image_size,
        "best_epoch": best["epoch"],
        "val": report(val_targets, best["val_logits"], meta),
        "test": report(test_targets, test_logits, meta),
    }
    metrics["test"]["mistakes"] = find_mistakes(
        "test", test_targets, test_logits, meta, args.data_root, args.cache_root
    )
    (args.model_dir / METRICS_NAME).write_text(json.dumps(metrics, indent=2))
    summary = {k: v for k, v in metrics["test"].items() if k not in ("diseases", "roc", "mistakes")}
    print("test", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

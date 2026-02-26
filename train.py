"""
fitzpatrick_classifier/train.py
---------------------------------
Main entrypoint for lesion-robust Fitzpatrick skin tone classifier training.

Usage:
    python -m fitzpatrick_classifier.train \
        --csv /path/to/fitzpatrick17k.csv \
        --image_dir /path/to/images \
        --output_dir ./runs/exp_01 \
        --gcs_bucket my-bucket \
        --epochs 50 \
        --batch_size 32 \
        --suppress_method combined \
        --fill_strategy median_fill \
        --use_attention_gate \
        --use_amp

For ablation study, pass --ablation and modify suppress_method / freeze flags.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# ─── project imports ──────────────────────────────────────────────────────────
from fitzpatrick_classifier.data.dataset import (
    load_and_clean_metadata,
    leakage_aware_split,
    FitzpatrickSkinToneDataset,
    build_transforms,
)
from fitzpatrick_classifier.models.inception_skin import LesionRobustInceptionV3
from fitzpatrick_classifier.training.losses import build_loss
from fitzpatrick_classifier.training.trainer import (
    FitzpatrickTrainer,
    build_optimizer,
    build_scheduler,
    build_training_config,
)
from fitzpatrick_classifier.evaluation.evaluator import generate_evaluation_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Train lesion-robust Fitzpatrick classifier")
    # Data
    p.add_argument("--csv",         required=True,  help="Path to metadata CSV")
    p.add_argument("--image_dir",   required=True,  help="Directory containing images")
    p.add_argument("--output_dir",  default="./runs/exp_01")
    p.add_argument("--gcs_bucket",  default=None,   help="GCS bucket for checkpoint syncing")
    # Preprocessing
    p.add_argument("--suppress_method", default="combined",
                   choices=["none", "lab", "ycbcr", "combined"])
    p.add_argument("--fill_strategy",   default="median_fill",
                   choices=["median_fill", "inpaint", "blur_blend"])
    p.add_argument("--no_clahe",        action="store_true")
    # Model
    p.add_argument("--freeze_stem",     action="store_true", default=True)
    p.add_argument("--freeze_mid6",     action="store_true", default=False)
    p.add_argument("--use_attention_gate", action="store_true", default=True)
    p.add_argument("--aux_weight",      type=float, default=0.3)
    p.add_argument("--dropout_1",       type=float, default=0.4)
    p.add_argument("--dropout_2",       type=float, default=0.3)
    # Loss
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--use_ordinal",     action="store_true")
    # Training
    p.add_argument("--epochs",          type=int,   default=50)
    p.add_argument("--batch_size",      type=int,   default=32)
    p.add_argument("--lr",              type=float, default=1e-4)
    p.add_argument("--weight_decay",    type=float, default=1e-4)
    p.add_argument("--use_amp",         action="store_true", default=True)
    p.add_argument("--patience",        type=int,   default=10)
    p.add_argument("--num_workers",     type=int,   default=4)
    p.add_argument("--seed",            type=int,   default=42)
    # Split
    p.add_argument("--train_frac",      type=float, default=0.70)
    p.add_argument("--val_frac",        type=float, default=0.15)
    p.add_argument("--group_split_col", default="label",
                   help="Column for leakage-aware group splitting")
    # Ablation
    p.add_argument("--ablation",        action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Setup ───────────────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    log_dir = output_dir / "tensorboard"
    eval_dir = output_dir / "evaluation"

    writer = SummaryWriter(log_dir=str(log_dir))
    logger.info(f"TensorBoard logs: {log_dir}")

    # ── Data ────────────────────────────────────────────────────────────
    logger.info("Loading and cleaning metadata...")
    df = load_and_clean_metadata(args.csv)

    train_df, val_df, test_df = leakage_aware_split(
        df,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        seed=args.seed,
        stratify_col="fitzpatrick_scale",
        group_col=args.group_split_col,
    )

    suppress = args.suppress_method != "none"

    def make_dataset(split_df, split_name):
        return FitzpatrickSkinToneDataset(
            df=split_df,
            image_dir=args.image_dir,
            split=split_name,
            suppress=suppress,
            mask_method=args.suppress_method if suppress else "combined",
            fill_strategy=args.fill_strategy,
            use_clahe=not args.no_clahe,
            transform=build_transforms(split_name),
        )

    train_dataset = make_dataset(train_df, "train")
    val_dataset   = make_dataset(val_df,   "val")
    test_dataset  = make_dataset(test_df,  "test")

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    logger.info(f"Dataset sizes — train: {len(train_dataset)}, val: {len(val_dataset)}, test: {len(test_dataset)}")

    # Class weights from training set
    class_weights = train_dataset.class_weights.to(device)
    logger.info(f"Class weights: {class_weights.cpu().numpy()}")

    # ── Model ────────────────────────────────────────────────────────────
    logger.info("Building model...")
    model = LesionRobustInceptionV3(
        num_classes=6,
        pretrained=True,
        freeze_stem=args.freeze_stem,
        freeze_mixed_6=args.freeze_mid6,
        use_attention_gate=args.use_attention_gate,
        aux_weight=args.aux_weight,
        dropout_1=args.dropout_1,
        dropout_2=args.dropout_2,
    )
    model.print_freeze_status()

    # ── Loss ─────────────────────────────────────────────────────────────
    criterion = build_loss(
        class_weights=class_weights,
        label_smoothing=args.label_smoothing,
        aux_weight=args.aux_weight,
        use_ordinal=args.use_ordinal,
    )

    # ── Optimiser & Scheduler ────────────────────────────────────────────
    training_config = build_training_config(
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        use_amp=args.use_amp,
        patience=args.patience,
        gcs_bucket=args.gcs_bucket,
    )

    optimizer = build_optimizer(model, training_config)
    scheduler = build_scheduler(optimizer, training_config)

    # ── Trainer ──────────────────────────────────────────────────────────
    trainer = FitzpatrickTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        config=training_config,
        writer=writer,
        checkpoint_dir=str(checkpoint_dir),
    )

    if args.ablation:
        logger.info("Running ablation study (single epoch per variant for quick comparison)")
        _run_ablation_study(args, train_dataset, val_dataset, test_dataset,
                            class_weights, device, output_dir)
        return

    # ── Train ────────────────────────────────────────────────────────────
    logger.info("Starting training...")
    history = trainer.fit(num_epochs=args.epochs)

    # ── Evaluate ─────────────────────────────────────────────────────────
    logger.info("Loading best model for evaluation...")
    best_ckpt = torch.load(checkpoint_dir / "best_model.pt", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    results = generate_evaluation_report(
        model=model,
        test_loader=test_loader,
        device=device,
        output_dir=str(eval_dir),
        use_amp=args.use_amp,
    )

    logger.info(
        f"\nFINAL TEST RESULTS:\n"
        f"  Accuracy: {results['overall']['accuracy']:.4f}\n"
        f"  Macro-F1: {results['overall']['macro_f1']:.4f}\n"
    )


def _run_ablation_study(args, train_dataset, val_dataset, test_dataset,
                         class_weights, device, output_dir):
    """
    Quick ablation: train for 3 epochs each with different suppress_method values.
    Intended for cloud spot instances where full training per variant is expensive.
    """
    from fitzpatrick_classifier.evaluation.evaluator import AblationRunner
    from torch.utils.data import DataLoader
    from fitzpatrick_classifier.data.dataset import FitzpatrickSkinToneDataset, build_transforms

    ablation = AblationRunner(results_dir=str(output_dir / "ablation"))
    ablation_variants = [
        {"name": "no_masking",       "suppress": False, "mask_method": "none"},
        {"name": "lab_masking",      "suppress": True,  "mask_method": "lab"},
        {"name": "ycbcr_masking",    "suppress": True,  "mask_method": "ycbcr"},
        {"name": "combined_masking", "suppress": True,  "mask_method": "combined"},
    ]

    for variant in ablation_variants:
        logger.info(f"\n{'='*50}\nAblation: {variant['name']}\n{'='*50}")

        model = LesionRobustInceptionV3(
            num_classes=6, pretrained=True, freeze_stem=True,
            use_attention_gate=args.use_attention_gate,
        ).to(device)
        criterion = build_loss(class_weights=class_weights, label_smoothing=0.1)
        optimizer = build_optimizer(model, {"lr": 1e-4, "weight_decay": 1e-4})
        scheduler = build_scheduler(optimizer, {"warmup_epochs": 1})

        # Rebuild val/test datasets with this variant's suppress setting
        variant_val = FitzpatrickSkinToneDataset(
            df=val_dataset.df, image_dir=str(val_dataset.image_dir),
            split="val",
            suppress=variant["suppress"],
            mask_method=variant["mask_method"] if variant["suppress"] else "combined",
            fill_strategy=args.fill_strategy,
            transform=build_transforms("val"),
        )
        val_loader = DataLoader(variant_val, batch_size=64, shuffle=False, num_workers=2)
        test_loader = DataLoader(
            FitzpatrickSkinToneDataset(
                df=test_dataset.df, image_dir=str(test_dataset.image_dir),
                split="test",
                suppress=variant["suppress"],
                mask_method=variant["mask_method"] if variant["suppress"] else "combined",
                fill_strategy=args.fill_strategy,
                transform=build_transforms("test"),
            ),
            batch_size=64, shuffle=False, num_workers=2
        )
        train_loader = DataLoader(
            FitzpatrickSkinToneDataset(
                df=train_dataset.df, image_dir=str(train_dataset.image_dir),
                split="train",
                suppress=variant["suppress"],
                mask_method=variant["mask_method"] if variant["suppress"] else "combined",
                fill_strategy=args.fill_strategy,
                transform=build_transforms("train"),
            ),
            batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True
        )

        config = build_training_config(lr=1e-4, num_epochs=3, use_amp=args.use_amp)
        trainer = FitzpatrickTrainer(
            model=model, criterion=criterion, optimizer=optimizer,
            scheduler=scheduler, train_loader=train_loader, val_loader=val_loader,
            device=device, config=config,
            checkpoint_dir=str(output_dir / "ablation" / variant["name"]),
        )
        trainer.fit(num_epochs=3)

        from fitzpatrick_classifier.evaluation.evaluator import run_inference
        results_df = run_inference(model, test_loader, device, use_amp=args.use_amp)
        ablation.register_run(variant["name"], results_df, variant)

    summary = ablation.summary_table()
    logger.info(f"\nAblation summary:\n{summary[['run_name','accuracy','macro_f1']].to_string()}")


if __name__ == "__main__":
    main()

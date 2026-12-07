"""11 - Train (or re-evaluate) a deep segmentation model for vegetation.

    uv run scripts/11_train_segmentation.py --arch deeplabv3_mobilenetv3   # champion
    uv run scripts/11_train_segmentation.py --arch fcn_resnet50 --batch-size 8 --accumulation-steps 2
    uv run scripts/11_train_segmentation.py --arch deeplabv3_mobilenetv3 --evaluate-only

``--evaluate-only`` scores the existing checkpoint on the held-out test views
(no training) and rewrites the model card; it is how the published numbers are
verified. Training overwrites the checkpoint only with ``--force``.

in : data/raw/labels/<city>/{train,test}
out: models/<arch>_best.pth, models/<arch>.card.json
"""

import os

import torch
from dotenv import load_dotenv

from equitree.schemas.segmentation import ModelCard
from equitree.segmentation.data import load_split
from equitree.segmentation.models import load_for_inference
from equitree.segmentation.train import evaluate, train_model
from equitree.utils import get_logger, script_args, set_seed, write_json

log = get_logger("11_train_segmentation")

DESCRIPTIONS = {
    "deeplabv3_mobilenetv3": "DeepLabV3 + MobileNetV3-Large (COCO/VOC-pretrained), 2-class head",
    "fcn_resnet50": "FCN + ResNet-50 (COCO/VOC-pretrained), 2-class head",
}


def _args(a):
    a.add_argument("--arch", choices=list(DESCRIPTIONS), default=None)
    a.add_argument("--batch-size", type=int, default=None)
    a.add_argument("--accumulation-steps", type=int, default=None)
    a.add_argument("--epochs", type=int, default=None)
    a.add_argument("--evaluate-only", action="store_true")
    a.add_argument("--wandb", action="store_true", help="log to Weights & Biases (needs WANDB_API_KEY)")


def main() -> None:
    cfg, args = script_args(__doc__, _args)
    p = cfg.paths
    overrides = {
        k: v
        for k, v in {
            "arch": args.arch,
            "batch_size": args.batch_size,
            "accumulation_steps": args.accumulation_steps,
            "num_epochs": args.epochs,
        }.items()
        if v is not None
    }
    seg = cfg.segmentation.model_copy(update=overrides)
    ckpt_path = p.model(f"{seg.arch}_best.pth")
    card_path = p.model(f"{seg.arch}.card.json")

    x_test, y_test = load_split(p.labels, "test", seg.img_size)
    log.info("test: %d views", len(x_test))

    if args.evaluate_only:
        model, ckpt = load_for_inference(ckpt_path, seg.arch)
        test = evaluate(model, x_test, y_test, seg.inference_batch_size)
        n_train_all = len(list((p.labels / "train").glob("*_mask.png")))
        n_train = int((1 - seg.val_split) * n_train_all)
        # the checkpoint stores only the best val mIoU, not the full val metrics
        card = ModelCard(
            name=seg.arch,
            family="deep_learning",
            description=DESCRIPTIONS[seg.arch],
            config={**ckpt.get("config", {}), "arch": seg.arch, "best_val_miou": float(ckpt["val_miou"])},
            n_train=n_train,
            n_val=n_train_all - n_train,
            n_test=len(x_test),
            best_epoch=ckpt.get("epoch"),
            test_metrics=test,
            artifact=ckpt_path.name,
        )
    else:
        if ckpt_path.exists() and not args.force:
            raise SystemExit(f"{ckpt_path.name} exists; pass --force to retrain or --evaluate-only")
        set_seed(seg.seed)
        x_train, y_train = load_split(p.labels, "train", seg.img_size)
        tracker = None
        if args.wandb:
            import wandb

            load_dotenv(cfg.root / ".env")
            wandb.login(key=os.environ["WANDB_API_KEY"])
            tracker = wandb.init(project="equitree", config=seg.model_dump(), name=seg.arch)
        card = train_model(seg, x_train, y_train, x_test, y_test, ckpt_path, tracker)
        if tracker:
            card.tracking_url = tracker.url
            tracker.finish()

    write_json(card, card_path)
    t = card.test_metrics
    log.info(
        "%s test: mIoU %.4f | Dice %.4f | P %.4f | R %.4f", seg.arch, t.miou, t.dice, t.precision, t.recall
    )
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()

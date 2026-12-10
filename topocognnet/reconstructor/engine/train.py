"""Train the Patch Reconstructor on A-scan patches (A-scan -> voxel fields with strand embeddings).
The train/test split is stored in <out>/splits.json and reused by later evaluation.

Usage (GPU):
    python -m topocognnet.reconstructor.engine.train --splits-init <splits.json> \
        --tiers-root data/patches --out <dir> --backbone ascan_voxel_v2 --t-crop 656 --epochs 90
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import AScanTopoDataset, build_splits
from ..models.multitask_unet import MultiTaskUNet, MultiTaskUNetConfig
from ..models.coupled_heads import AUX_TASKS, AUX_WEIGHTS, aux_losses, ls_disagree
from .objectives import TASK_NAMES, collate_dict, compute_losses
from ..losses.multitask import UncertaintyAggregator

PIPE_IDX = 1


def _load_or_build_splits(out: Path, root: Path, seed: int, tiers=None,
                          test_per_tier: int = 0, train_cap_per_tier: int = 0):
    sp = out / "splits.json"
    if sp.exists():
        d = json.loads(sp.read_text())
        return d["train"], d["test"]
    train, test = build_splits(root, tiers=tiers, seed=seed, test_per_tier=test_per_tier,
                               train_cap_per_tier=train_cap_per_tier)
    train = [str(p) for p in train]; test = [str(p) for p in test]
    sp.write_text(json.dumps({"train": train, "test": test}))
    return train, test


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tiers-root", type=Path, default=Path("data/patches"))
    p.add_argument("--out", type=Path, default=Path("runs/reconstructor"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--feat-dim", type=int, default=32)
    p.add_argument("--embedding-dim", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--topo-warmup-epochs", type=int, default=5)
    p.add_argument("--topo-loss", type=str, default="cldice",
                   choices=["cldice", "skelrecall", "both", "none"],
                   help="connectivity loss: cldice = soft-clDice; skelrecall = "
                        "Skeleton Recall (ECCV'24); both; none = off")
    p.add_argument("--train-limit", type=int, default=0, help="if >0, use only the first N training samples")
    p.add_argument("--splits-init", type=str, default="",
                   help="reuse the train/test split stored in this splits.json")
    p.add_argument("--extra-train-dirs", type=str, default="",
                   help="text file listing extra training patch directories, one per line")
    p.add_argument("--tiers", nargs="+", default=None,
                   help="tier folders under --tiers-root to split (e.g. env1_light_v2 env2_medium_v2); "
                        "not needed with --splits-init")
    p.add_argument("--test-per-tier", type=int, default=20,
                   help="held-out test samples per tier (with --tiers)")
    p.add_argument("--train-cap-per-tier", type=int, default=0,
                   help="cap on training samples per tier (with --tiers; 0 = no cap)")
    p.add_argument("--t-crop", type=int, default=0,
                   help="A-scan time crop in samples (0 = none). Patches have 832 samples "
                        "over 8 ns; the released models use 656")
    p.add_argument("--init-from", type=Path, default=None,
                   help="warm-start the model weights from a checkpoint (no optimizer state)")
    p.add_argument("--val-limit", type=int, default=32, help="size of the validation subset")
    p.add_argument("--bpa-source", choices=["bpa", "cscan"], default="bpa",
                   help="input for the BPA slot: the classic BPA image, or the raw time-domain volume (cscan, used by PR-Inv)")
    p.add_argument("--use-bpa", action="store_true", help="add the BPA auxiliary input")
    p.add_argument("--amp-head", action="store_true",
                   help="add the amplitude regression head A (target: per-sample normalized BPA envelope), "
                        "so features keep amplitude and ghosts or clutter get less confident")
    p.add_argument("--ghost-neg", action="store_true",
                   help="amplitude-weighted negatives: penalize the pipe probability on background voxels "
                        "with high BPA amplitude (multiples and ghosts)")
    p.add_argument("--v2-base", type=int, default=None,
                   help="front-end width of ascan_voxel_v2 (default 48)")
    p.add_argument("--v2-t-ch", type=int, default=None,
                   help="time-encoder channels of ascan_voxel_v2 (default 96)")
    p.add_argument("--v2-k", type=int, default=None,
                   help="directional kernel length of ascan_voxel_v2 (default 5)")
    p.add_argument("--backbone", type=str, default="ascan_voxel",
                   help="{ascan_voxel, ascan_voxel_v2, coupled_heads, invnet_topo}. ascan_voxel_v2 adds "
                        "capacity and learned aperture focusing (Patch Reconstructor); coupled_heads = v2 + "
                        "coupled heads; invnet_topo = PR-Inv (BPA-slot input, 3DInvNet MSFA trunk, "
                        "needs --use-bpa, the A-scan is ignored)")
    p.add_argument("--coupled-heads", type=str, default="full",
                   choices=["off", "trunk", "full"],
                   help="only used with --backbone coupled_heads (off otherwise). "
                        "full = coarse-pass conditioning + deep supervision + refinement trunk; "
                        "trunk = fuse + refinement trunk only (capacity control)")
    # per-voxel loss weighting for weak reflectors (off by default; see data/weak_weight.py)
    p.add_argument("--weak-weight", action="store_true",
                   help="weight the loss on thin pipes and on pipe segments next to "
                        "thicker pipes. Computed from GT geometry only")
    p.add_argument("--weak-heads", type=str, default="SL",
                   help="heads that use the weights (S and/or L)")
    p.add_argument("--weak-p", type=float, default=1.0,
                   help="inverse-radius exponent p: w_r = clip((r_ref/r)^p, 1, cap_r)")
    p.add_argument("--weak-r-ref", type=float, default=0.020,
                   help="reference radius (m), about the median training radius")
    p.add_argument("--weak-cap-r", type=float, default=4.0, help="cap on the inverse-radius term")
    p.add_argument("--weak-lambda", type=float, default=3.0,
                   help="extra factor lambda when a thicker pipe lies 4-12 cm away laterally and within 4 cm in depth")
    p.add_argument("--weak-ratio", type=float, default=1.5,
                   help="radius ratio above which a neighbor counts as thicker")
    p.add_argument("--weak-w-cap", type=float, default=8.0, help="cap on the final weight")
    p.add_argument("--weak-margin-vox", type=float, default=2.0,
                   help="weighted region = pipe body plus a shell this many voxels thick (0 = body only)")
    # input degradation augmentations, all off by default
    p.add_argument("--aug-trace-dropout", type=float, default=0.0, help="probability of zeroing a whole A-scan (dead trace)")
    p.add_argument("--aug-trace-gain", type=float, default=0.0, help="per-trace multiplicative gain jitter of +-x")
    p.add_argument("--aug-trace-shift", type=int, default=0, help="per-trace time shift of up to +-n samples")
    p.add_argument("--aug-blur-t", type=float, default=0.0, help="Gaussian blur sigma along time (samples)")
    p.add_argument("--aug-cutout", type=float, default=0.0, help="cutout probability")
    p.add_argument("--aug-cutout-frac", type=float, default=0.15, help="cutout size as a fraction of each axis")
    p.add_argument("--aug-noise-std", type=float, default=0.02, help="additive Gaussian noise std")
    p.add_argument("--aug-no-flips", action="store_true", help="disable x/y flips")
    p.add_argument("--heads", type=str, default="all",
                   help="comma-separated heads whose losses are kept; the others get weight 0 "
                        "(e.g. --heads S trains occupancy and clDice only; the architecture is unchanged)")
    p.add_argument("--no-augment", action="store_true",
                   help="disable data augmentation (on by default: x/y flips, gain and noise jitter)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    # all coupled-heads training changes are gated on this flag
    is_coupled = (args.backbone == "coupled_heads")
    coupled_mode = args.coupled_heads if is_coupled else "off"

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.splits_init:
        _sp = json.loads(open(args.splits_init).read())
        train_dirs = [Path(p) for p in _sp["train"]]
        test_dirs = [Path(p) for p in _sp["test"]]
        print(f"[splits-init] {args.splits_init}: train={len(train_dirs)} test={len(test_dirs)}", flush=True)
    else:
        train_dirs, test_dirs = _load_or_build_splits(
            args.out, args.tiers_root, args.seed,
            tiers=args.tiers, test_per_tier=args.test_per_tier,
            train_cap_per_tier=args.train_cap_per_tier)
    if args.extra_train_dirs:
        from pathlib import Path as _P
        _ex = [_P(l.strip()) for l in open(args.extra_train_dirs) if l.strip()]
        _ex = [d for d in _ex if (d/"physics"/"scan.h5").exists() and (d/"dense"/"labels.npz").exists()]
        train_dirs = list(train_dirs) + _ex
        print(f"[extra-train] +{len(_ex)} dirs", flush=True)
    if args.train_limit > 0:
        train_dirs = train_dirs[:args.train_limit]
    # The validation set is the tail of the (already shuffled) train list, never part of test,
    # because best.pt is selected by validation loss.
    n_val = min(args.val_limit, max(1, len(train_dirs) // 10))
    val_dirs = train_dirs[-n_val:]
    train_dirs = train_dirs[:-n_val]
    print(f"[train] device={device} train={len(train_dirs)} "
          f"test={len(test_dirs)} val_monitor={len(val_dirs)}")

    need_bpa_gt = args.amp_head or args.ghost_neg
    weak_cfg = {"r_ref": args.weak_r_ref, "p": args.weak_p,
                "cap_r": args.weak_cap_r, "lam": args.weak_lambda,
                "ratio_thresh": args.weak_ratio, "w_cap": args.weak_w_cap,
                "margin_vox": args.weak_margin_vox}
    weak_heads = args.weak_heads if args.weak_weight else ""
    if args.weak_weight:
        print(f"[train] weak-side weighting ON heads={weak_heads} {weak_cfg}")
    from topocognnet.reconstructor.data.dataset import AUG
    AUG.update(flips=not args.aug_no_flips, noise_std=args.aug_noise_std,
               trace_dropout_p=args.aug_trace_dropout, trace_gain_jitter=args.aug_trace_gain,
               trace_shift_max=args.aug_trace_shift, blur_t_sigma=args.aug_blur_t,
               cutout_p=args.aug_cutout, cutout_frac=args.aug_cutout_frac)
    if not args.no_augment:
        print(f"[train] augment ON: {AUG}", flush=True)
    ds_tr = AScanTopoDataset(train_dirs, train=True, use_bpa=args.use_bpa, bpa_source=args.bpa_source,
                             bpa_target=need_bpa_gt, augment=not args.no_augment,
                             t_crop=args.t_crop, weak_weight=args.weak_weight,
                             weak_cfg=weak_cfg)
    ds_va = AScanTopoDataset(val_dirs, train=False, cache=True, use_bpa=args.use_bpa, bpa_source=args.bpa_source,
                             bpa_target=need_bpa_gt, t_crop=args.t_crop,
                             weak_weight=args.weak_weight, weak_cfg=weak_cfg)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True,
                       num_workers=args.num_workers, collate_fn=collate_dict,
                       pin_memory=(device.type == "cuda"), drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=1, shuffle=False,
                       num_workers=2, collate_fn=collate_dict)

    mcfg = MultiTaskUNetConfig(
        backbone=args.backbone, in_channels=1, feat_dim=args.feat_dim,
        n_sem=3, n_node=4, n_mat=8, use_material=True,
        use_embedding=True, embedding_dim=args.embedding_dim,
        use_bpa=args.use_bpa, use_amplitude=args.amp_head,
        v2_base=args.v2_base, v2_t_ch=args.v2_t_ch, v2_k=args.v2_k,
        img_size=(48, 64, 64), coupled_heads=coupled_mode)
    model = MultiTaskUNet(mcfg).to(device)
    if args.init_from is not None:
        sd = torch.load(args.init_from, map_location="cpu", weights_only=False)["model"]
        if coupled_mode != "off":
            # coupled heads keep the plain heads under heads.bank.*; the new layers stay random
            sd = {(k.replace("heads.", "heads.bank.", 1) if k.startswith("heads.")
                   else k): v for k, v in sd.items()}
        cur = model.state_dict()
        # strict=False still fails on shape mismatches, so filter by shape for partial warm starts
        keep = {k: v for k, v in sd.items() if k in cur and cur[k].shape == v.shape}
        skipped = [k for k in sd if k not in keep]
        miss, unexp = model.load_state_dict(keep, strict=False)
        print(f"[train] init from {args.init_from}: loaded={len(keep)}/{len(cur)} "
              f"skipped_shape_mismatch={len(skipped)} missing={len(miss)}")
    # Fixed loss weights (learned uncertainty weighting diverged). Small or easy losses (R, M, Jt)
    # get low weights so none dominates; E and cldice carry the topology.
    WEIGHTS = {"S": 1.0, "L": 1.0, "R": 0.1, "T": 0.5, "Tsm": 0.3, "J": 1.5,
               "Jt": 0.2, "M": 0.2, "E": 1.0, "cldice": 0.6,
               # the SREC_W environment variable overrides the Skeleton Recall weight
               "srec": float(__import__("os").environ.get("SREC_W", 0.6)),
               "A": 0.5, "gneg": 0.5}
    if args.heads != "all":
        keep = {h.strip() for h in args.heads.split(",") if h.strip()}
        group = {"S": {"S", "cldice", "srec"}, "T": {"T", "Tsm"}}      # losses that belong to one head
        on = set().union(*(group.get(h, {h}) for h in keep))
        WEIGHTS = {k: (v if k in on else 0.0) for k, v in WEIGHTS.items()}
        print(f"[train] heads={sorted(keep)} -> active losses {sorted(k for k, v in WEIGHTS.items() if v)}")
    task_names = list(TASK_NAMES)
    if is_coupled:
        # deep supervision of the coarse pass, 0.3x the main head weights
        task_names += AUX_TASKS
        WEIGHTS = {**WEIGHTS, **AUX_WEIGHTS}
    agg = UncertaintyAggregator(task_names, manual_weights=WEIGHTS,
                                use_uncertainty=False,
                                topo_warmup_epochs=args.topo_warmup_epochs).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[train] params={n_par/1e6:.2f}M backbone={args.backbone} "
          f"t_crop={args.t_crop or 'none'} T={ds_tr[0]['input'].shape[-1]}")

    params = list(model.parameters()) + list(agg.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    def run_batch(batch, this_epoch, backward):
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            bpa = batch["bpa"].float() if "bpa" in batch else None
            out = model(batch["input"].float(), bpa)
            losses = compute_losses(out, batch, PIPE_IDX, topo_mode=args.topo_loss,
                                    ghost_neg=args.ghost_neg,
                                    weak_heads=weak_heads)
            if is_coupled:
                losses.update(aux_losses(out, batch))
            total, comp = agg(losses, epoch=this_epoch)
        # validation-only diagnostic: |P_L - P_S,pipe| where L > 0.5
        if is_coupled and not backward and "L" in out and "S" in out:
            comp["LS_disagree"] = ls_disagree(out, PIPE_IDX)
        if backward:
            # skip non-finite losses so one bad batch cannot corrupt the weights
            if not torch.isfinite(total):
                opt.zero_grad(set_to_none=True)
                return comp
            opt.zero_grad(set_to_none=True)
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
        return comp

    best = float("inf"); history = []
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); rows = []
        for batch in dl_tr:
            rows.append(run_batch(batch, ep, True))
        sched.step()
        model.eval(); vrows = []
        with torch.no_grad():
            for batch in dl_va:
                vrows.append(run_batch(batch, ep, False))

        def mean(rs, k):
            xs = [r[k] for r in rs if k in r]; return float(np.mean(xs)) if xs else float("nan")
        tr = mean(rows, "__total__"); va = mean(vrows, "__total__")
        val_keys = task_names + (["LS_disagree"] if is_coupled else [])
        row = {"epoch": ep, "dt_s": time.time() - t0, "lr": opt.param_groups[0]["lr"],
               "train_total": tr, "val_total": va,
               "train": {k: mean(rows, k) for k in task_names},
               "val":   {k: mean(vrows, k) for k in val_keys}}
        history.append(row)
        print(f"[ep {ep:03d}] train={tr:.3f} val={va:.3f} E_tr={mean(rows,'E'):.3f} "
              f"S_tr={mean(rows,'S'):.3f} cldice_tr={mean(rows,'cldice'):.3f} "
              f"srec_tr={mean(rows,'srec'):.3f} dt={row['dt_s']:.0f}s")
        ckpt = {"model": model.state_dict(), "agg": agg.state_dict(), "epoch": ep,
                "cfg": {"model": asdict(mcfg)}}
        if va < best:
            best = va; torch.save(ckpt, args.out / "best.pt")
        torch.save(ckpt, args.out / "last.pt")
        (args.out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"[train] done. best val={best:.3f} out={args.out}")


if __name__ == "__main__":
    main()

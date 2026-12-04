"""Per-component gradient / update measurement, unified entry point.

Two modes:

``arch-sweep``
    Sweep ``(arch, scheme, width, seed)`` using the Phase-2 config builders.
    Records per-component gradient RMS at each step. Equivalent to the
    legacy ``scripts/measure_gradients.py``.

``joint-sweep``
    Independently vary ``d_model``, ``ssm_expand``, ``ssm_d_state`` (i.e.
    decouple ``N_u`` from ``N_x``) on the MHMH layer pattern. Suitable for
    fitting joint power laws ``RMS ∝ N_u^α · N_x^β · d^γ``. With
    ``--quantity update`` additionally records direct optimizer-step delta,
    ``v_t`` (Adam exp_avg_sq), and ``m_t`` (Adam exp_avg) per component.
    Equivalent to ``measure_gradients_joint.py`` (gradient quantity) and
    ``measure_updates_joint.py`` (update quantity).

Both modes write JSON files; ``joint-sweep`` writes one file per config so
the sweep can be parallelised over a SLURM array, while ``arch-sweep``
aggregates the full grid into a single JSON for an interactive summary.

Usage examples:

    # arch-sweep across HHHH/MHMH at widths 128..2048
    python scripts/measure.py arch-sweep \\
        --archs HHHH MHMH MM --widths 128 256 512 1024 \\
        --schemes mup_naive sp --steps 10 --seeds 3 \\
        --data-dir data/wikitext103

    # joint-sweep recording gradient stats only
    python scripts/measure.py joint-sweep \\
        --d-model 256 --ssm-expand 2 --d-state 16 \\
        --seed 0 --steps 200 \\
        --data-dir data/wikitext103 --output-dir results/gradient_joint

    # joint-sweep recording grad + direct update + Adam v/m
    python scripts/measure.py joint-sweep --quantity update \\
        --d-model 256 --ssm-expand 2 --d-state 16 \\
        --seed 0 --steps 200 --optimizer adamw --lr 1.0 \\
        --data-dir data/wikitext103 --output-dir results/updates_joint
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.collator import TokenCollator
from data.dataset import TokenDataset
from model.config import ModelConfig
from model.hybrid_lm import HybridLM
from parameterization.config_builder import (
    PHASE2A_ARCHS,
    PHASE2B_ARCHS,
    build_gla_hybrid_config,
    build_phase2a_model_config,
    build_phase2b_model_config,
)
from parameterization.schemes import apply_parameterization, build_param_groups
from utils.seed import set_seed

from scripts._measurement_utils import (  # noqa: E402  (sys.path mutation above)
    aggregate_components,
    classify_param,
    detect_data_format,
    rms_sq,
)


DEPTH = 16
JOINT_LAYER_PATTERN = "MHMHMHMHMHMHMHMH"  # MHMH at depth 16


# ---------------------------------------------------------------------------
# arch-sweep mode (formerly measure_gradients.py)
# ---------------------------------------------------------------------------


def measure_arch_one(arch, width, scheme, seed, data_dir, device, n_steps,
                    batch_size=16):
    """Measure gradient norms for one (arch, width, scheme, seed) config."""
    set_seed(seed)
    dtype, vocab_size = detect_data_format(data_dir)

    if arch in PHASE2A_ARCHS:
        config = build_phase2a_model_config(
            arch=arch, depth=DEPTH, width=width, vocab_size=vocab_size,
            depth_scaling=False, ssm_split_projections=False,
        )
    elif arch in PHASE2B_ARCHS:
        config = build_phase2b_model_config(
            arch=arch, depth=DEPTH, width=width, vocab_size=vocab_size,
            depth_scaling=False, hybrid_mode="parallel", hybrid_merge="add",
            ssm_split_projections=False,
        )
    elif arch in ("GTGT", "GT", "GLA"):  # Gated Linear Attention hybrid
        # Same branch coord_check.py:83 already carries. Added so the gradient
        # instrument can be pointed at GLA: the claim that g/sqrt(v) absorbs a
        # per-component disparity outside Mamba had only its absorption half
        # (the coordinate check) measured there.
        config = build_gla_hybrid_config(
            depth=DEPTH, width=width, vocab_size=vocab_size, depth_scaling=False,
        )
    else:
        raise ValueError(f"Unknown arch '{arch}'")

    model = HybridLM(config).to(device)
    apply_parameterization(model, scheme, config)
    model.train()

    param_groups = build_param_groups(model, scheme, 1.0, config)
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    dataset = TokenDataset(data_dir / "train.bin", seq_len=128, dtype=dtype)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=TokenCollator(), drop_last=True)
    data_iter = iter(loader)

    step_records = []
    for step in range(n_steps):
        batch = next(data_iter)
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)

        optimizer.zero_grad()
        loss = model(input_ids, targets=targets)["loss"]
        loss.backward()

        comp_grads = defaultdict(list)
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            comp = classify_param(name)
            comp_grads[comp].append({
                "rms_sq": rms_sq(p.grad),
                "param_norm": p.detach().float().norm().item(),
                "param_norm_sq": p.detach().float().pow(2).mean().item(),
                "numel": p.numel(),
            })

        rec = {"step": step, "loss": loss.item()}
        # Gradient RMS aggregation (uses rms_sq + numel)
        grad_agg = aggregate_components(
            {c: [{"rms_sq": x["rms_sq"], "numel": x["numel"]} for x in parts]
             for c, parts in comp_grads.items()}
        )
        # Param RMS aggregation (uses param_norm_sq + numel)
        param_agg = aggregate_components(
            {c: [{"rms_sq": x["param_norm_sq"], "numel": x["numel"]} for x in parts]
             for c, parts in comp_grads.items()}
        )
        for comp, parts in comp_grads.items():
            rec[f"{comp}_grad_rms"] = grad_agg[comp]
            rec[f"{comp}_param_rms"] = param_agg[comp]
            rec[f"{comp}_numel"] = sum(p["numel"] for p in parts)
            rec[f"{comp}_n_tensors"] = len(parts)

        step_records.append(rec)
        optimizer.step()

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return step_records


def cmd_arch_sweep(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Gradient measurement (arch-sweep)")
    print(f"  Archs: {args.archs}")
    print(f"  Widths: {args.widths}")
    print(f"  Schemes: {args.schemes}")
    print(f"  Steps: {args.steps}, Seeds: {args.seeds}")
    print(f"  Device: {device}\n")

    all_results: dict[str, list] = {}
    for arch in args.archs:
        for scheme in args.schemes:
            for width in args.widths:
                seed_records = []
                for seed in range(args.seeds):
                    print(f"  {arch} / {scheme} / w={width} / seed={seed}...",
                          end="", flush=True)
                    try:
                        records = measure_arch_one(
                            arch, width, scheme, seed,
                            data_dir, device, args.steps, batch_size=args.batch_size,
                        )
                        seed_records.append(records)
                        print(f" loss={records[-1]['loss']:.3f}")
                    except RuntimeError as e:
                        if "out of memory" in str(e):
                            print(" OOM — skipping")
                            torch.cuda.empty_cache()
                            continue
                        raise
                all_results[f"{arch}_{scheme}_w{width}"] = seed_records

    json_path = output_dir / "gradient_measurements.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nRaw data saved to: {json_path}")

    _print_arch_summary(args, all_results)
    print(f"\nDone. Full data: {json_path}")


def _print_arch_summary(args, all_results):
    """Print step-0 gradient RMS summary table by (arch, scheme, component)."""
    print("\n" + "=" * 80)
    print("GRADIENT RMS AT INITIALIZATION (step 0, averaged over seeds)")
    print("=" * 80)
    for arch in args.archs:
        for scheme in args.schemes:
            print(f"\n{arch} / {scheme}:")
            components = set()
            for width in args.widths:
                key = f"{arch}_{scheme}_w{width}"
                if key in all_results and all_results[key]:
                    for k in all_results[key][0][0].keys():
                        if k.endswith("_grad_rms"):
                            components.add(k.replace("_grad_rms", ""))
            components = sorted(components)

            header = f"{'Component':>20s}"
            for w in args.widths:
                header += f"  w={w:>5d}"
            header += "  ratio(max/min)"
            print(header)
            print("-" * len(header))

            for comp in components:
                row = f"{comp:>20s}"
                vals = []
                for w in args.widths:
                    key = f"{arch}_{scheme}_w{w}"
                    if key in all_results and all_results[key]:
                        seed_vals = [r[0].get(f"{comp}_grad_rms", 0)
                                     for r in all_results[key] if r]
                        mean_val = float(np.mean(seed_vals)) if seed_vals else 0
                        vals.append(mean_val)
                        row += f"  {mean_val:>8.2e}" if mean_val > 0 else f"  {'---':>8s}"
                    else:
                        row += f"  {'OOM':>8s}"
                nonzero = [v for v in vals if v > 0]
                if len(nonzero) >= 2:
                    row += f"  {max(nonzero) / min(nonzero):>8.1f}x"
                else:
                    row += f"  {'---':>8s}"
                print(row)


# ---------------------------------------------------------------------------
# joint-sweep mode (formerly measure_gradients_joint.py / measure_updates_joint.py)
# ---------------------------------------------------------------------------


def build_joint_config(d_model, ssm_expand, d_state, vocab_size,
                       split_projections=False, seq_len=128) -> ModelConfig:
    n_heads = max(1, d_model // 64)
    d_ffn = (d_model * 11) // 4
    return ModelConfig(
        d_model=d_model, n_heads=n_heads, n_kv_heads=n_heads, d_ffn=d_ffn,
        max_seq_len=seq_len, vocab_size=vocab_size, tie_embeddings=False,
        layer_pattern=JOINT_LAYER_PATTERN,
        ssm_d_state=d_state, ssm_d_conv=4, ssm_expand=ssm_expand,
        ssm_split_projections=split_projections,
        hybrid_mode="parallel", hybrid_merge="add",
    )


def measure_joint(d_model, ssm_expand, d_state, scheme, vankadara_faithful,
                  seed, data_dir, device, n_steps,
                  optimizer_name="adamw", base_lr=1.0, momentum=0.9,
                  split_projections=False, record_updates=False,
                  seq_len=128, batch_size=8, weight_decay=None):
    set_seed(seed)
    dtype, vocab_size = detect_data_format(data_dir)
    config = build_joint_config(d_model, ssm_expand, d_state, vocab_size,
                                split_projections=split_projections,
                                seq_len=seq_len)
    d_inner = d_model * ssm_expand

    model = HybridLM(config).to(device)
    apply_parameterization(model, scheme, config)
    model.train()

    param_groups = build_param_groups(
        model, scheme, base_lr, config,
        vankadara_faithful=vankadara_faithful, n_u_ref=512,
    )
    if weight_decay is not None:
        # Condition-2 probes under SGD are otherwise unreadable: at the learning
        # rates SGD tolerates here the model barely trains, so lambda*theta
        # dominates every decayed group and in_proj/ffn end up with identical
        # updates despite different gradients. Zeroing decay makes the recorded
        # updates gradient-driven, which is what the measurement claims to show.
        for g in param_groups:
            g["weight_decay"] = weight_decay
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(param_groups, momentum=momentum)
    else:
        raise ValueError(f"unknown optimizer: {optimizer_name}")

    dataset = TokenDataset(data_dir / "train.bin", seq_len=seq_len, dtype=dtype)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=TokenCollator(), drop_last=True)
    data_iter = iter(loader)

    records = []
    for step in range(n_steps):
        batch = next(data_iter)
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)

        optimizer.zero_grad()
        loss = model(input_ids, targets=targets)["loss"]
        loss.backward()

        comp_grads = defaultdict(list)
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            comp_grads[classify_param(name)].append({
                "rms_sq": rms_sq(p.grad), "numel": p.numel(),
            })

        if record_updates:
            before = {n: p.detach().clone() for n, p in model.named_parameters()
                      if p.requires_grad}
            optimizer.step()

            comp_updates = defaultdict(list)
            comp_params = defaultdict(list)
            comp_v = defaultdict(list)
            comp_m = defaultdict(list)
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                comp = classify_param(name)
                delta = p.detach() - before[name]
                comp_updates[comp].append({"rms_sq": rms_sq(delta), "numel": p.numel()})
                # Post-step weight RMS. The update-to-weight ratio is
                # ||dW||_F / ||W_t||_F = update_rms / param_rms, and without this
                # field any analysis has to substitute ||W_0|| -- i.e. assume the
                # weights have not moved over the measurement window. arch-sweep
                # has recorded param_rms all along; joint-sweep never did, which is
                # why results/updates_joint cannot form the ratio it was built for.
                comp_params[comp].append({"rms_sq": rms_sq(p.detach()),
                                          "numel": p.numel()})
                state = optimizer.state.get(p, {})
                if "exp_avg_sq" in state:
                    comp_v[comp].append({"rms_sq": rms_sq(state["exp_avg_sq"]),
                                         "numel": p.numel()})
                if "exp_avg" in state:
                    comp_m[comp].append({"rms_sq": rms_sq(state["exp_avg"]),
                                         "numel": p.numel()})
            del before

            grads_agg = aggregate_components(comp_grads)
            updates_agg = aggregate_components(comp_updates)
            params_agg = aggregate_components(comp_params)
            v_agg = aggregate_components(comp_v)
            m_agg = aggregate_components(comp_m)

            rec = {"step": step, "loss": loss.item()}
            for c, val in grads_agg.items():
                rec[f"{c}_grad_rms"] = val
            for c, val in updates_agg.items():
                rec[f"{c}_update_rms"] = val
            for c, val in params_agg.items():
                rec[f"{c}_param_rms"] = val
            for c, val in v_agg.items():
                rec[f"{c}_v_rms"] = val
            for c, val in m_agg.items():
                rec[f"{c}_m_rms"] = val
            records.append(rec)
        else:
            grads_agg = aggregate_components(comp_grads)
            rec = {"step": step, "loss": loss.item()}
            for c, parts in comp_grads.items():
                rec[f"{c}_grad_rms"] = grads_agg[c]
                rec[f"{c}_numel"] = sum(p["numel"] for p in parts)
            records.append(rec)
            optimizer.step()

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    config_dict = {
        "d_model": d_model,
        "ssm_expand": ssm_expand,
        "d_state": d_state,
        "d_inner_Nu": d_inner,
        "N_x": d_state,
        "seed": seed,
        "n_steps": n_steps,
        "scheme": scheme,
        "vankadara_faithful": vankadara_faithful,
        "optimizer": optimizer_name,
        "base_lr": base_lr,
        "momentum": momentum if optimizer_name == "sgd" else None,
        "arch": "MHMH",
        "depth": DEPTH,
    }
    if not record_updates:
        # Match the legacy gradient-only schema (which included split flag).
        config_dict["ssm_split_projections"] = split_projections
    return {"config": config_dict, "records": records}


def cmd_joint_sweep(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scheme_tag = args.scheme
    if args.scheme == "mup_blockwise" and args.vankadara_faithful:
        scheme_tag = "mup_blockwise_vank"

    if args.optimizer == "adamw" and args.lr == 1.0:
        opt_tag = ""  # back-compat with existing AdamW filenames
    else:
        opt_tag = f"_{args.optimizer}lr{args.lr:g}"

    # Keep the historical filename when the protocol is the original one, so the
    # existing results/updates_joint and results/gradient_joint sets stay addressable.
    seq_tag = ("" if (args.seq_len, args.batch_size) == (128, 8)
               else f"_sq{args.seq_len}bs{args.batch_size}")
    if args.weight_decay is not None:
        seq_tag += f"_wd{args.weight_decay:g}"
    fname = (f"{scheme_tag}_d{args.d_model}_exp{args.ssm_expand}"
             f"_ns{args.d_state}_s{args.seed}{opt_tag}{seq_tag}.json")
    out_path = out_dir / fname
    if out_path.exists():
        print(f"SKIP (exists): {fname}")
        return

    record_updates = (args.quantity == "update")
    print(f"[config] mode=joint-sweep quantity={args.quantity} "
          f"scheme={scheme_tag} optimizer={args.optimizer} lr={args.lr} "
          f"d_model={args.d_model} expand={args.ssm_expand} d_state={args.d_state} "
          f"N_u={args.d_model * args.ssm_expand} N_x={args.d_state} "
          f"seed={args.seed} steps={args.steps}")

    result = measure_joint(
        args.d_model, args.ssm_expand, args.d_state,
        args.scheme, args.vankadara_faithful,
        args.seed, data_dir, device, args.steps,
        optimizer_name=args.optimizer, base_lr=args.lr,
        momentum=args.momentum,
        split_projections=getattr(args, "split_projections", False),
        record_updates=record_updates,
        seq_len=args.seq_len, batch_size=args.batch_size,
        weight_decay=args.weight_decay,
    )

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote: {out_path}  final_loss={result['records'][-1]['loss']:.3f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser():
    p = argparse.ArgumentParser(
        description="Per-component gradient/update measurement (unified entry).")
    sub = p.add_subparsers(dest="mode", required=True)

    # ---- arch-sweep ----
    pa = sub.add_parser("arch-sweep",
                        help="Sweep (arch, scheme, width, seed) on Phase-2 configs.")
    pa.add_argument("--archs", type=str, nargs="+", default=["HHHH", "MHMH", "MM"])
    pa.add_argument("--widths", type=int, nargs="+", default=[128, 256, 512, 1024])
    pa.add_argument("--schemes", type=str, nargs="+", default=["mup_naive", "sp"])
    pa.add_argument("--steps", type=int, default=10)
    pa.add_argument("--seeds", type=int, default=3)
    pa.add_argument("--batch-size", type=int, default=16)
    pa.add_argument("--data-dir", type=str, default="data/wikitext103")
    pa.add_argument("--output-dir", type=str, default="results/gradient_analysis")
    pa.set_defaults(func=cmd_arch_sweep)

    # ---- joint-sweep ----
    pj = sub.add_parser("joint-sweep",
                        help="Independently vary d_model, ssm_expand, d_state on MHMH.")
    pj.add_argument("--quantity", choices=["grad", "update"], default="grad",
                    help="'grad' records gradient RMS only; 'update' additionally "
                         "records direct optimizer-step delta + Adam v/m state.")
    pj.add_argument("--d-model", type=int, required=True)
    pj.add_argument("--ssm-expand", type=int, required=True)
    pj.add_argument("--d-state", type=int, required=True)
    pj.add_argument("--scheme", type=str, default="mup_naive",
                    choices=["mup_naive", "mup_sgd", "mup_flat", "mup_blockwise"])
    pj.add_argument("--vankadara-faithful", action="store_true",
                    help="Only meaningful with --scheme mup_blockwise.")
    pj.add_argument("--seed", type=int, default=0)
    pj.add_argument("--steps", type=int, default=200)
    # Sequence length is the axis the mechanism has never been measured on: attention
    # takes gradient through an LxL score matrix while the SSM takes it through an
    # L-step recurrence, so the per-component gradient *ratio* can move with L even
    # though the transferred optimum does not (results/phase3e, 24/24 at seq 128-1024).
    # Hold batch_size * seq_len fixed when comparing lengths, as phase3e does.
    pj.add_argument("--weight-decay", type=float, default=None,
                    help="Override every group's weight decay. Use 0 to make the "
                         "recorded updates purely gradient-driven.")
    pj.add_argument("--seq-len", type=int, default=128)
    pj.add_argument("--batch-size", type=int, default=8)
    pj.add_argument("--data-dir", type=str, default="data/wikitext103")
    pj.add_argument("--output-dir", type=str, default="results/gradient_joint")
    pj.add_argument("--optimizer", type=str, default="adamw",
                    choices=["adamw", "sgd"])
    pj.add_argument("--lr", type=float, default=1.0,
                    help="Base LR (η_base). Per-param effective LR depends on scheme.")
    pj.add_argument("--momentum", type=float, default=0.9,
                    help="SGD momentum (ignored for AdamW).")
    pj.add_argument("--split-projections", action="store_true",
                    help="Use ssm_split_projections=True (gradient quantity only).")
    pj.set_defaults(func=cmd_joint_sweep)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

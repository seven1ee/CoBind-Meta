"""Joint target-disjoint meta-training: KIBA DTA + BindingDB DTI."""

import argparse
import copy
import csv
import distutils.version  # PyTorch 1.10 compatibility: populate distutils.version.
import json
import math
import os
import random
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, mean_squared_error
from sklearn.metrics import r2_score, roc_auc_score
try:
    from torch_geometric.loader import DataLoader
except ImportError:
    from torch_geometric.data import DataLoader

from model.Trainer_cts import (DynamicWeightAverage, EMAGradientTaskWeights, Trainer,
                           regression_correlations)
from model.task_selector_cts import TaskSelector
from model.gcn import AdaGCNNet
from model.gine import GINENet
from utils.MultitaskDataset import MultitaskDataset
from utils.ProteinESM import load_and_validate_esm_cache, normalize_sequence
from utils.SeparateTaskDataSplit import build_dta_tasks, build_dti_tasks
from utils.criterion import ci

# Keep compatibility/deprecation warnings visible on older PyTorch/PyG stacks.


def parse_args():
    parser = argparse.ArgumentParser(
        description="Joint KIBA-DTA and BindingDB-DTI meta-learning")
    parser.add_argument("--root", default="/tmp/AdaMBind-main")
    parser.add_argument(
        "--training_mode", choices=["joint", "dta_only", "dti_only"],
        default="joint",
        help="Run joint training or a single-task ablation")
    parser.add_argument(
        "--run_label", default="dti_only",
        help="Optional label appended to the automatically created run folder",
    )
    parser.add_argument("--use_dynamic_task_weights", type=int,
                        choices=[0, 1], default=1,
                        help="Dynamically weight the DTA and DTI streams")
    parser.add_argument("--use_pcgrad", type=int, choices=[0, 1], default=1,
                        help="Project conflicting DTA/DTI shared gradients")
    parser.add_argument(
        "--pcgrad_mode", choices=["hard", "soft"], default="soft",
        help=("hard removes the complete conflicting component; soft "
              "scales the bilateral projection by conflict severity"))
    parser.add_argument(
        "--pcgrad_strength", type=float, default=0.5,
        help=("Maximum soft-PCGrad projection strength. Ignored in hard "
              "mode; use a value in [0, 1]"))
    parser.add_argument(
        "--pcgrad_power", type=float, default=1.0,
        help=("Exponent applied to negative gradient cosine in soft mode; "
              "must be positive"))

    parser.add_argument("--dta_dataset", default="kiba")
    parser.add_argument("--dti_dataset", default="zerobind_dti")
    parser.add_argument("--dta_csv", default=None)
    parser.add_argument("--dti_csv", default=None)
    parser.add_argument("--dta_processed_name", default=None)
    parser.add_argument("--dti_processed_name", default=None)
    parser.add_argument("--dta_esm_cache", default=None)
    parser.add_argument("--dti_esm_cache", default=None)
    parser.add_argument("--seed", type=int, default=1300)
    parser.add_argument("--gpu_id", type=int, default=1)
    parser.add_argument(
        "--gnn", nargs="*", choices=["gine", "gcn"], default=["gine"],
        help=("Drug graph encoder(s): existing edge-aware GINE or the "
              "AdaMBind-style GCN ablation"))
    parser.add_argument("--noise_val", type=float, default=0.2)
    parser.add_argument("--noise", type=int, default=0)
    parser.add_argument("--meta_lr", type=float, default=1e-4)
    parser.add_argument("--reg_lr", type=float, default=1e-3)
    parser.add_argument(
        "--inner_optimizer", choices=["sgd", "adam"], default="sgd",
        help="SGD is faster and usually more stable for short FOMAML inner loops",
    )
    parser.add_argument("--inner_momentum", type=float, default=0.0)
    parser.add_argument(
        "--second_order", type=int, choices=[0, 1], default=0,
        help=("Use exact second-order MAML through a functional SGD inner "
              "loop. Requires inner_optimizer=sgd and inner_momentum=0."))
    parser.add_argument("--update_step_test", type=int, default=5)
    parser.add_argument("--update_step_train", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--support_update_mode", choices=["aggregate", "minibatch"],
        default="aggregate", help="Experimental support update mode; legacy is aggregate")
    parser.add_argument(
        "--train_query_update_mode", choices=["aggregate", "minibatch_last"],
        default="aggregate", help=("Training only: sequential query optimizer "
            "updates and final-batch meta-gradient; never used for valid/test"))
    parser.add_argument("--support_train_batch_size", type=int, default=8)
    parser.add_argument("--support_eval_batch_size", type=int, default=2)
    parser.add_argument("--train_query_batch_size", type=int, default=8)
    parser.add_argument("--nums", type=int, default=10,
                        help="KIBA DTA support size")

    parser.add_argument(
        "--dta_min_query", type=int, default=20,
        help="Minimum KIBA DTA query samples required per target",
    )

    parser.add_argument("--dta_train_query_size", type=int, default=32)
    parser.add_argument(
        "--joint_shot", type=int, default=None,
        help=("Joint K-shot experiment: DTI K positives + K negatives; "
              "DTA 2*K support samples. Overrides nums/dti_shot and "
              "sets run_label to Kshot. Existing defaults are unchanged "
              "when omitted."))
    parser.add_argument("--dti_shot", type=int, default=5,
                        help="BindingDB DTI support size per class")
    parser.add_argument(
        "--dti_query_per_class", type=int, default=5,
        help="Minimum DTI query samples required per class",
    )
    parser.add_argument(
        "--dti_train_query_per_class", type=int, default=16,
        help="Dynamic DTI training-query samples per class (32 total by default)",
    )
    parser.add_argument(
        "--hop_negative_scope",
        choices=("train_only", "all"),
        default="train_only",
        help=("Use binding_type=created hop negatives only for training "
              "targets, or in all train/valid/test targets"),
    )

    parser.add_argument("--meta_batch_size", type=int, default=8)
    parser.add_argument(
        "--candidate_tasks", type=int, default=15,
        help=("Training targets drawn per stream before selecting "
              "meta_batch_size episodes; uniform randomly keeps 8"))


    parser.add_argument("--outer_iters", type=int, default=15)
    parser.add_argument("--meta_iterations_per_outer", type=int, default=100)
    parser.add_argument(
        "--task_weight_mode",
        choices=["dwa", "ema_gradnorm"],
        default="ema_gradnorm",
        help=("dwa uses EMA-smoothed loss dynamics; ema_gradnorm uses "
              "parameter-free shared-gradient norm EMAs"))


    parser.add_argument("--dwa_temperature", type=float, default=1.0,
                        help="Softmax temperature for DWA loss-rate weights")
    parser.add_argument(
        "--gradient_consistency_temperature", type=float, default=1.0,
        help="Legacy compatibility argument; selected episodes use equal weights")


    parser.add_argument("--task_weight_ema_beta", type=float, default=0.85,
                        help="EMA decay for DTA/DTI losses or gradient norms")
    parser.add_argument(
        "--gradient_norm_power", type=float, default=0.5,
        help=("Exponent for inverse EMA shared-gradient norms. 0.5 gives "
              "gentle balancing; 1.0 gives complete inverse-norm balancing"))  ##--->0.25
    parser.add_argument("--task_weight_min", type=float, default=0.5,
                        help="Minimum EMA gradient task coefficient")
    parser.add_argument("--task_weight_max", type=float, default=1.5,
                        help="Maximum EMA gradient task coefficient")
    parser.add_argument("--task_weight_warmup_steps", type=int, default=20,
                        help="Initial updates kept at fixed 1:1 weighting")
    parser.add_argument(
        "--intra_task_weighting",
        choices=["uniform", "gradient_consistency",
                 "adaptation_query_consistency", "relative_query_gain",
                 "learned_gain_transfer"],
        default="learned_gain_transfer")

    parser.add_argument("--grad_clip", type=float, default=20.0)
    parser.add_argument("--model_weight_decay", type=float, default=1e-5)
    parser.add_argument("--selector_lr", type=float, default=5e-4)#5e-4
    parser.add_argument("--selector_log_interval", type=int, default=100,
                        help="Log every N global meta-updates' individual learned-selector candidates; 0 disables")
    parser.add_argument("--selector_hidden_dim", type=int, default=32)
    parser.add_argument("--selector_depth", type=int, choices=[1, 2, 3], default=2,
                        help="Shared selector hidden layers; 1 reproduces shallow MLP")
    parser.add_argument("--selector_temperature", type=float, default=1.0)
    parser.add_argument("--selector_reward_mode",
                        choices=["cross_transfer", "temporal_joint"],
                        default="cross_transfer",
                        help="Paired per-stream transfer rewards or legacy temporal joint reward")
    parser.add_argument("--transfer_cross_weight", type=float, default=0.1,
                        help="Opposite-task share of each selector-head reward")##0.1
    parser.add_argument("--transfer_probe_lr", type=float, default=None,
                        help="Shared SGD probe LR; default follows current outer model LR")
    parser.add_argument("--joint_alpha", type=float, default=0.5,
                        help="Fixed DTA share of normalized validation joint")
    parser.add_argument("--joint_calibration_repeats", type=int, default=10,
                        help="Pre-training validation repeats for frozen reference losses")
    parser.add_argument("--joint_ref_dta", type=float, default=0.85,
                        help="Reuse a fixed STANDARDIZED DTA MSE reference")
    parser.add_argument("--joint_ref_dti", type=float, default=0.35,
                        help="Reuse a fixed DTI BCE reference; supply both references")
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--ckpt_dir", default="/tmp/AdaMBind-main/ckpt")
    parser.add_argument("--result_dir", default="/tmp/AdaMBind-main/results")

    parser.add_argument(
        "--test_only", action="store_true",
        help="Skip training and run the final test from the saved best checkpoint",
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="With --test_only, an experiment directory or checkpoint path",
    )
    args = parser.parse_args()
    if args.joint_shot is not None:
        if args.training_mode != "joint":
            parser.error("--joint_shot requires --training_mode joint")
        if args.joint_shot < 1:
            parser.error("--joint_shot must be positive")
        args.nums = 2 * args.joint_shot
        args.dti_shot = args.joint_shot
        args.run_label = "{}shot".format(args.joint_shot)
    if args.nums < 1 or args.dti_shot < 1:
        parser.error("--nums and --dti_shot must be positive")
    for name in ("support_train_batch_size", "support_eval_batch_size",
                 "train_query_batch_size"):
        if getattr(args, name) < 1:
            parser.error("--{} must be positive".format(name))
    experiment = (args.support_update_mode != "aggregate" or
                  args.train_query_update_mode != "aggregate")
    if experiment:
        if args.second_order:
            parser.error("Batch-update experiments require --second_order 0")
        protocol = "batchtest_s{}_q{}_sb{}-{}_qb{}".format(
            args.support_update_mode, args.train_query_update_mode,
            args.support_train_batch_size, args.support_eval_batch_size,
            args.train_query_batch_size)
        args.run_label = args.run_label + "_" + protocol
        # Keep experiments outside all legacy shot result directories.
        args.ckpt_dir = os.path.join(args.ckpt_dir or os.path.join(
            args.root, "ckpt"), "batch_update_tests")
        args.result_dir = os.path.join(args.result_dir or os.path.join(
            args.root, "results"), "batch_update_tests")
    return args


def run_dta_only(args, device):
    """Train and evaluate the DTA stream without constructing any DTI task."""
    dta_frame, dta_dataset, dta_embeddings = load_stream(args, "dta")
    dta_tasks, dta_split, dta_excluded = build_dta_tasks(
        dta_frame, dta_dataset, dta_embeddings, args.nums, args.seed,
        args.dta_min_query, args.dta_train_query_size)
    print("\nDTA-only target split (seed={}; 80/10/10)".format(args.seed))
    print_split("KIBA DTA", dta_split, dta_excluded)
    smoke_check(dta_tasks)
    normalized = dta_frame["target_sequence"].map(normalize_sequence)
    affinity = dta_frame.loc[
        normalized.isin(set(dta_split["train"])), "affinity"]
    args.affinity_mean = float(affinity.mean())
    args.affinity_std = float(affinity.std())
    if not np.isfinite(args.affinity_std) or args.affinity_std <= 0:
        raise ValueError("Invalid training-target affinity standard deviation")
    if len(dta_split["train"]) < args.meta_batch_size:
        raise ValueError("Not enough training DTA tasks")
    if len(dta_split["valid"]) < args.meta_batch_size:
        raise ValueError("Not enough validation DTA tasks")

    for gnn_name in args.gnn:
        seed_torch(args.seed)
        rng = np.random.RandomState(args.seed)
        model_class = {"gine": GINENet, "gcn": AdaGCNNet}[gnn_name]
        run_name = "{}_{}_dta_only_seed{}".format(
            args.dta_dataset, gnn_name, args.seed)
        run_directory = create_unique_run_directory(
            args.ckpt_dir, run_name, args.run_label)
        result_dir = os.path.join(run_directory, "results")
        os.makedirs(result_dir, exist_ok=False)
        checkpoint_path = os.path.join(run_directory, "model_best_dta.pt")
        with open(os.path.join(run_directory, "run_config.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(vars(args), handle, indent=2, sort_keys=True)

        model = model_class().to(device)
        model.initialize_dta_output(args.affinity_mean)
        trainer = Trainer(model, device=device)
        decay, no_decay = [], []
        for name, parameter in model.named_parameters():
            target = no_decay if any(
                token in name.lower() for token in ("bias", "norm", "eps")) else decay
            target.append(parameter)
        optimizer = torch.optim.AdamW([
            {"params": decay, "weight_decay": args.model_weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ], lr=args.meta_lr)
        total_steps = args.outer_iters * args.meta_iterations_per_outer
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_steps), eta_min=args.meta_lr * 0.1)
        validation_rng = np.random.RandomState(args.seed + 3000)
        validation_targets = sample_targets(
            dta_split["valid"], args.meta_batch_size, validation_rng)
        best_mse = float("inf")
        history = []
        global_step = 0
        for outer in range(args.outer_iters):
            for inner in range(args.meta_iterations_per_outer):
                selected = sample_targets(
                    dta_split["train"], args.meta_batch_size, rng)
                train_metrics = trainer.train_step_dta_only(
                    model, args, selected, dta_tasks, optimizer)
                lr_scheduler.step()
                if inner % args.eval_interval == 0:
                    metrics = trainer.predict_dta_only(
                        model, args, validation_targets, dta_tasks)
                    current = metrics["dta_mse"]
                    print("[DTA-only valid] outer={} step={} mse={:.4f} "
                          "ci={:.4f} r2={:.4f}".format(
                              outer + 1, inner, current, metrics["dta_ci"],
                              metrics["dta_r2"]))
                    history.append(metrics_row(
                        dict(metrics, **train_metrics), phase="validation",
                        outer_iteration=outer + 1, inner_iteration=inner,
                        global_step=global_step,
                        improved_dta=int(current < best_mse)))
                    save_metrics_csv(
                        history, os.path.join(
                            result_dir, run_name + "_validation_history.csv"))
                    if current < best_mse:
                        best_mse = current
                        torch.save({"model_state": trainer.get_params(),
                                    "selection": "best_dta",
                                    "selection_value": current,
                                    "global_step": global_step},
                                   checkpoint_path)
                global_step += 1

        saved = torch.load(checkpoint_path, map_location=device)
        test_model = model_class().to(device)
        test_model.load_state_dict(saved["model_state"])
        test_trainer = Trainer(test_model, device=device)
        random.seed(args.seed + 7777)
        metrics = test_trainer.predict_dta_only(
            test_model, args, dta_split["test"], dta_tasks)
        save_metrics(metrics, os.path.join(result_dir, run_name + ".txt"))
        print("\nDTA-only test: mse={:.4f} ci={:.4f} r2={:.4f} "
              "spearman={:.4f} pearson={:.4f}".format(
                  metrics["dta_mse"], metrics["dta_ci"], metrics["dta_r2"],
                  metrics["dta_spearman"], metrics["dta_pearson"]))
        print("DTA-only checkpoint:", checkpoint_path)


def run_dti_only(args, device):
    """Train and evaluate the DTI stream without constructing any DTA task."""
    dti_frame, dti_dataset, dti_embeddings = load_stream(args, "dti")
    dti_tasks, dti_split, dti_excluded = build_dti_tasks(
        dti_frame, dti_dataset, dti_embeddings, args.dti_shot,
        args.dti_query_per_class, args.seed,
        args.dti_train_query_per_class, args.hop_negative_scope)
    print("\nDTI-only target split (seed={}; 80/10/10)".format(args.seed))
    print_split("BindingDB DTI", dti_split, dti_excluded)
    smoke_check(dti_tasks)
    if len(dti_split["train"]) < args.meta_batch_size:
        raise ValueError("Not enough training DTI tasks")
    if len(dti_split["valid"]) < args.meta_batch_size:
        raise ValueError("Not enough validation DTI tasks")

    for gnn_name in args.gnn:
        seed_torch(args.seed)
        rng = np.random.RandomState(args.seed)
        model_class = {"gine": GINENet, "gcn": AdaGCNNet}[gnn_name]
        run_name = "{}_{}_dti_only_seed{}".format(
            args.dti_dataset, gnn_name, args.seed)
        run_directory = create_unique_run_directory(
            args.ckpt_dir, run_name, args.run_label)
        result_dir = os.path.join(run_directory, "results")
        os.makedirs(result_dir, exist_ok=False)
        checkpoint_path = os.path.join(run_directory, "model_best_dti.pt")
        with open(os.path.join(run_directory, "run_config.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(vars(args), handle, indent=2, sort_keys=True)

        model = model_class().to(device)
        trainer = Trainer(model, device=device)
        decay, no_decay = [], []
        for name, parameter in model.named_parameters():
            target = no_decay if any(
                token in name.lower() for token in ("bias", "norm", "eps")) else decay
            target.append(parameter)
        optimizer = torch.optim.AdamW([
            {"params": decay, "weight_decay": args.model_weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ], lr=args.meta_lr)
        total_steps = args.outer_iters * args.meta_iterations_per_outer
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_steps), eta_min=args.meta_lr * 0.1)
        validation_rng = np.random.RandomState(args.seed + 3000)
        validation_targets = sample_targets(
            dti_split["valid"], args.meta_batch_size, validation_rng)
        best_pr_auc = -float("inf")
        history = []
        global_step = 0
        for outer in range(args.outer_iters):
            for inner in range(args.meta_iterations_per_outer):
                selected = sample_targets(
                    dti_split["train"], args.meta_batch_size, rng)
                train_metrics = trainer.train_step_dti_only(
                    model, args, selected, dti_tasks, optimizer)
                lr_scheduler.step()
                if inner % args.eval_interval == 0:
                    metrics = trainer.predict_dti_only(
                        model, args, validation_targets, dti_tasks)
                    current = metrics["dti_pr_auc"]
                    print(
                        "[DTI-only valid] outer={} step={} loss={:.4f} "
                        "roc={:.4f} pr={:.4f} f1={:.4f}".format(
                            outer + 1, inner, scalar(metrics["dti_loss"]),
                            metrics["dti_roc_auc"], current,
                            metrics["dti_f1"]))
                    history.append(metrics_row(
                        dict(metrics, **train_metrics), phase="validation",
                        outer_iteration=outer + 1, inner_iteration=inner,
                        global_step=global_step,
                        improved_dti=int(current > best_pr_auc)))
                    save_metrics_csv(
                        history, os.path.join(
                            result_dir, run_name + "_validation_history.csv"))
                    if current > best_pr_auc:
                        best_pr_auc = current
                        torch.save({"model_state": trainer.get_params(),
                                    "selection": "best_dti",
                                    "selection_value": current,
                                    "global_step": global_step},
                                   checkpoint_path)
                global_step += 1

        saved = torch.load(checkpoint_path, map_location=device)
        test_model = model_class().to(device)
        test_model.load_state_dict(saved["model_state"])
        test_trainer = Trainer(test_model, device=device)
        random.seed(args.seed + 7777)
        metrics = test_trainer.predict_dti_only(
            test_model, args, dti_split["test"], dti_tasks)
        save_metrics(metrics, os.path.join(result_dir, run_name + ".txt"))
        print("\nDTI-only test: loss={:.4f} roc={:.4f} pr={:.4f} "
              "f1={:.4f}".format(
                  scalar(metrics["dti_loss"]), metrics["dti_roc_auc"],
                  metrics["dti_pr_auc"], metrics["dti_f1"]))
        print("DTI-only checkpoint:", checkpoint_path)


def seed_torch(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_pairs(dta_targets, dti_targets, size, rng):
    if len(dta_targets) < size or len(dti_targets) < size:
        raise ValueError("Both task streams need at least {} targets".format(size))
    dta = rng.choice(np.asarray(dta_targets, dtype=object), size=size, replace=False)
    dti = rng.choice(np.asarray(dti_targets, dtype=object), size=size, replace=False)
    return np.asarray(list(zip(dta, dti)), dtype=object)


def sample_targets(targets, size, rng):
    if len(targets) < size:
        raise ValueError("Task stream needs at least {} targets".format(size))
    return rng.choice(np.asarray(targets, dtype=object), size=size, replace=False)


def scalar(value):
    return float(value.detach().cpu().item()) if torch.is_tensor(value) else float(value)


def save_metrics(metrics, path):
    with open(path, "w", encoding="utf-8") as handle:
        for name, value in metrics.items():
            if torch.is_tensor(value):
                if value.numel() != 1:
                    continue
                value = value.detach().cpu().item()
            handle.write("{}: {}\n".format(name, value))


def metrics_row(metrics, **metadata):
    row = dict(metadata)
    for name, value in metrics.items():
        if torch.is_tensor(value):
            if value.numel() != 1:
                continue
            value = value.detach().cpu().item()
        if isinstance(value, np.generic):
            value = value.item()
        row[name] = value
    return row


def save_metrics_csv(rows, path):
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for name in row:
            if name not in fieldnames:
                fieldnames.append(name)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def best_validation_metadata(validation_path):
    """Recover best-step metadata when evaluating an existing checkpoint."""
    if not os.path.isfile(validation_path):
        return float("nan"), -1, -1
    frame = pd.read_csv(validation_path)
    if frame.empty or "joint_loss" not in frame:
        return float("nan"), -1, -1
    best = frame.loc[pd.to_numeric(frame["joint_loss"]).idxmin()]
    return (float(best["joint_loss"]), int(best["outer_iteration"]),
            int(best["global_step"]))


def checkpoint_paths(base_path):
    stem, extension = os.path.splitext(base_path)
    for suffix in ("_best_joint", "_best_dta", "_best_dti"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    extension = extension or ".pt"
    return {
        "best_joint": stem + "_best_joint" + extension,
        "best_dta": stem + "_best_dta" + extension,
        "best_dti": stem + "_best_dti" + extension,
    }


def create_unique_run_directory(base_dir, run_name, label=None):
    """Create a new run folder without ever reusing an earlier model path."""
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    safe_label = ""
    if label:
        safe_label = "_" + "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in str(label))
    parent = os.path.join(base_dir, run_name)
    os.makedirs(parent, exist_ok=True)
    candidate = os.path.join(parent, timestamp + safe_label)
    suffix = 1
    while os.path.exists(candidate):
        candidate = os.path.join(
            parent, "{}{}_{:02d}".format(timestamp, safe_label, suffix))
        suffix += 1
    os.makedirs(candidate, exist_ok=False)
    return candidate


def normalized_joint_metrics(metrics, reference):
    """A frozen evaluation scale; task-weight coefficients do not enter it."""
    a = scalar(metrics["dta_loss"]) / reference["dta"]
    i = scalar(metrics["dti_loss"]) / reference["dti"]
    alpha = reference["alpha"]
    joint = alpha * a + (1.0 - alpha) * i
    metrics["dynamic_weighted_joint_loss"] = metrics["joint_loss"]
    metrics.update(joint_loss=joint, fixed_joint_loss=joint,
                   normalized_dta_loss=a, normalized_dti_loss=i,
                   joint_ref_dta=reference["dta"],
                   joint_ref_dti=reference["dti"], joint_alpha=alpha)
    return joint


def establish_joint_reference(trainer, model, args, dta_split, dta_tasks,
                              dti_split, dti_tasks, run_directory):
    """Calibrate using ordinary validation episodes, then freeze the means.

    Calibration never updates the base model, policy or task coefficients.
    All global RNG states, module modes and base model state are restored.
    """
    if args.joint_ref_dta is not None:
        return {"dta": args.joint_ref_dta, "dti": args.joint_ref_dti,
                "alpha": args.joint_alpha, "source": "supplied",
                "repeats": 0}
    previous_python = random.getstate()
    previous_numpy = np.random.get_state()
    previous_cpu = torch.get_rng_state()
    previous_cuda = (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None)
    previous_model = copy.deepcopy(model.state_dict())
    previous_modes = [(module, module.training) for module in model.modules()]
    previous_training = getattr(trainer, "training", None)
    rows = []
    # Local target RNG cannot consume the training/validation target RNGs.
    calibration_rng = np.random.RandomState(args.seed + 9000011)
    try:
        random.seed(args.seed + 9000011)
        torch.manual_seed(args.seed + 9000011)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + 9000011)
        for index in range(args.joint_calibration_repeats):
            targets_a = sample_targets(dta_split["valid"],
                                       args.meta_batch_size, calibration_rng)
            targets_i = sample_targets(dti_split["valid"],
                                       args.meta_batch_size, calibration_rng)
            metrics = trainer.predict(model, args, targets_a, dta_tasks,
                                      targets_i, dti_tasks)
            loss_a = scalar(metrics["dta_loss"])
            loss_i = scalar(metrics["dti_loss"])
            if not (math.isfinite(loss_a) and loss_a > 0 and
                    math.isfinite(loss_i) and loss_i > 0):
                raise ValueError("Reference losses must be finite and positive")
            rows.append({"repeat": index + 1, "dta_loss": loss_a,
                         "dti_loss": loss_i})
            print("Joint calibration {}/{}: DTA={:.6f}, DTI={:.6f}".format(
                index + 1, args.joint_calibration_repeats, loss_a, loss_i))
    finally:
        model.load_state_dict(previous_model)
        for module, mode in previous_modes:
            module.training = mode
        if previous_training is None:
            if hasattr(trainer, "training"):
                del trainer.training
        else:
            trainer.training = previous_training
        random.setstate(previous_python)
        np.random.set_state(previous_numpy)
        torch.set_rng_state(previous_cpu)
        if previous_cuda is not None:
            torch.cuda.set_rng_state_all(previous_cuda)
    save_metrics_csv(rows, os.path.join(run_directory, "joint_calibration.csv"))
    return {"dta": sum(row["dta_loss"] for row in rows) / len(rows),
            "dti": sum(row["dti_loss"] for row in rows) / len(rows),
            "alpha": args.joint_alpha, "source": "initial_model_validation",
            "repeats": len(rows), "seed": args.seed + 9000011}


def checkpoint_payload(trainer, task_weights, scheduler, selection,
                       selection_value, outer, step, model_optimizer=None,
                       scheduler_optimizer=None):
    return {
        "joint_reference": getattr(trainer, "joint_reference", None),
        "model_state": trainer.get_params(),
        "task_weights": task_weights.state_dict(),
        "selector_state": (scheduler.state_dict() if scheduler is not None else None),
        "selector_optimizer_state": (scheduler_optimizer.state_dict()
                                     if scheduler_optimizer is not None else None),
        "selector_previous_validation_loss": trainer.selector_previous_validation_loss,
        "selection": selection,
        "selection_value": selection_value,
        "outer_iteration": outer,
        "global_step": step,
        "model_optimizer_state": (model_optimizer.state_dict()
                                  if model_optimizer is not None else None),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (torch.cuda.get_rng_state_all()
                           if torch.cuda.is_available() else None),
    }


def build_task_weights(args):
    if args.task_weight_mode == "dwa":
        return DynamicWeightAverage(
            beta=args.task_weight_ema_beta,
            temperature=args.dwa_temperature,
            minimum=args.task_weight_min,
            maximum=args.task_weight_max,
            warmup_steps=args.task_weight_warmup_steps,
        )
    return EMAGradientTaskWeights(
        beta=args.task_weight_ema_beta,
        minimum=args.task_weight_min,
        maximum=args.task_weight_max,
        warmup_steps=args.task_weight_warmup_steps,
        power=args.gradient_norm_power,
    )


def run_one_test(model_class, checkpoint_path, checkpoint_name, device, args,
                 dta_split, dta_tasks, dti_split, dti_tasks):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError("Checkpoint not found: {}".format(checkpoint_path))
    test_model = model_class().to(device)
    saved = torch.load(checkpoint_path, map_location=device)
    model_state = saved.get("model_state", saved) if isinstance(saved, dict) else saved
    test_model.load_state_dict(model_state)
    task_weights = build_task_weights(args).to(device)
    if isinstance(saved, dict) and "task_weights" in saved:
        incompatible = task_weights.load_state_dict(
            saved["task_weights"], strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            warnings.warn(
                "Checkpoint task weights use a different implementation; "
                "EMA task weights were initialized from defaults")
    test_trainer = Trainer(test_model, device=device, task_weights=task_weights)
    metrics, outputs = test_trainer.predict(
        test_model, args, dta_split["test"], dta_tasks,
        dti_split["test"], dti_tasks, return_outputs=True)
    reference = (saved.get("joint_reference")
                 if isinstance(saved, dict) else None)
    if reference is not None:
        normalized_joint_metrics(metrics, reference)
    metrics.update(
        checkpoint_name=checkpoint_name,
        checkpoint=checkpoint_path,
        selection_value=(saved.get("selection_value", float("nan"))
                         if isinstance(saved, dict) else float("nan")),
        best_outer_iteration=(saved.get("outer_iteration", -1)
                              if isinstance(saved, dict) else -1),
        best_global_step=(saved.get("global_step", -1)
                          if isinstance(saved, dict) else -1),
    )
    return metrics, outputs


def run_final_tests(model_class, paths, device, args, dta_split, dta_tasks,
                    dti_split, dti_tasks, result_dir, run_name):
    rows, predictions = [], []
    # Each checkpoint must be evaluated on the same dynamically sampled test
    # support episode; otherwise "all non-support" query labels differ and a
    # prediction ensemble is not mathematically aligned.
    previous_random_state = random.getstate()
    previous_numpy_state = np.random.get_state()
    previous_cpu_state = torch.get_rng_state()
    previous_cuda_state = (torch.cuda.get_rng_state_all()
                           if torch.cuda.is_available() else None)
    for checkpoint_name, checkpoint_path in paths.items():
        random.seed(args.seed + 7777)
        np.random.seed((args.seed + 7777) % (2 ** 32))
        torch.manual_seed(args.seed + 7777)
        if previous_cuda_state is not None:
            torch.cuda.manual_seed_all(args.seed + 7777)
        metrics, outputs = run_one_test(
            model_class, checkpoint_path, checkpoint_name, device, args,
            dta_split, dta_tasks, dti_split, dti_tasks)
        predictions.append(outputs)
        rows.append(metrics_row(metrics, phase="test", seed=args.seed,
                                dta_dataset=args.dta_dataset,
                                dti_dataset=args.dti_dataset))
        print("\n{} test: DTA mse={:.4f} ci={:.4f} r2={:.4f} "
              "spearman={:.4f} pearson={:.4f} | "
              "DTI roc={:.4f} pr={:.4f} f1={:.4f}".format(
                  checkpoint_name, metrics["dta_mse"], metrics["dta_ci"],
                  metrics["dta_r2"], metrics["dta_spearman"],
                  metrics["dta_pearson"], metrics["dti_roc_auc"],
                  metrics["dti_pr_auc"], metrics["dti_f1"]))
    random.setstate(previous_random_state)
    np.random.set_state(previous_numpy_state)
    torch.set_rng_state(previous_cpu_state)
    if previous_cuda_state is not None:
        torch.cuda.set_rng_state_all(previous_cuda_state)

    reference_dta_y = predictions[0]["dta_y"]
    reference_dti_y = predictions[0]["dti_y"]
    if not all(np.array_equal(item["dta_y"], reference_dta_y)
               and np.array_equal(item["dti_y"], reference_dti_y)
               for item in predictions[1:]):
        raise RuntimeError("Checkpoint test outputs use different label ordering")
    ensemble_dta = np.mean(
        np.stack([item["dta_prediction"] for item in predictions]), axis=0)
    ensemble_dti_probability = np.mean(
        np.stack([item["dti_probability"] for item in predictions]), axis=0)
    ensemble_dti_prediction = (ensemble_dti_probability >= 0.5).astype(int)
    standardized_error = (
        (ensemble_dta - reference_dta_y) / (args.affinity_std + 1e-8))
    clipped_probability = np.clip(ensemble_dti_probability, 1e-8, 1.0 - 1e-8)
    ensemble = {
        "dta_loss": float(np.mean(standardized_error ** 2)),
        "dti_loss": float(-np.mean(
            reference_dti_y * np.log(clipped_probability)
            + (1 - reference_dti_y) * np.log(1 - clipped_probability))),
        "dta_mse": float(mean_squared_error(reference_dta_y, ensemble_dta)),
        "dta_ci": float(ci(reference_dta_y, ensemble_dta)),
        "dta_r2": float(r2_score(reference_dta_y, ensemble_dta)),
        "dti_roc_auc": float(roc_auc_score(
            reference_dti_y, ensemble_dti_probability)),
        "dti_pr_auc": float(average_precision_score(
            reference_dti_y, ensemble_dti_probability)),
        "dti_f1": float(f1_score(
            reference_dti_y, ensemble_dti_prediction)),
        "checkpoint_name": "three_checkpoint_prediction_ensemble",
        "checkpoint": "best_joint+best_dta+best_dti",
    }
    ensemble.update(regression_correlations(reference_dta_y, ensemble_dta))
    rows.append(metrics_row(
        ensemble, phase="test_ensemble", seed=args.seed,
        dta_dataset=args.dta_dataset, dti_dataset=args.dti_dataset))
    result_path = os.path.join(result_dir, run_name + ".txt")
    save_metrics(ensemble, result_path)
    test_csv_path = os.path.join(result_dir, run_name + "_final_test.csv")
    save_metrics_csv(rows, test_csv_path)
    print("\nThree-checkpoint prediction ensemble: "
          "DTA mse={:.4f} ci={:.4f} r2={:.4f} "
          "spearman={:.4f} pearson={:.4f} | "
          "DTI roc={:.4f} pr={:.4f} f1={:.4f}".format(
              ensemble["dta_mse"], ensemble["dta_ci"], ensemble["dta_r2"],
              ensemble["dta_spearman"], ensemble["dta_pearson"],
              ensemble["dti_roc_auc"], ensemble["dti_pr_auc"],
              ensemble["dti_f1"]))
    print("Final test results saved to:", result_path, "and", test_csv_path)


def load_stream(args, task_type):
    dataset_name = getattr(args, "{}_dataset".format(task_type))
    if task_type == "dta":
        csv_path = args.dta_csv or os.path.join(
            args.root, "newdata", "restored",
            "{}-full-data-labeled.csv".format(dataset_name))
        processed_name = args.dta_processed_name or (
            "{}-multitask-bond-full-data".format(dataset_name))
    else:
        csv_path = args.dti_csv or os.path.join(
            args.root, "newdata", "zerobind_dti", "zerobind-dti-full-data.csv")
        processed_name = args.dti_processed_name or (
            "{}-dti-bond-full-data".format(dataset_name))
    if not os.path.isfile(csv_path):
        raise FileNotFoundError("{} CSV not found: {}".format(task_type.upper(), csv_path))
    frame = pd.read_csv(csv_path).reset_index(drop=True)
    required = {"compound_iso_smiles", "target_sequence",
                "affinity" if task_type == "dta" else "dti_label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("{} CSV missing {}".format(task_type.upper(), sorted(missing)))
    dataset = MultitaskDataset(
        root=os.path.join(args.root, "data"), dataset=processed_name)
    if len(frame) != len(dataset):
        raise ValueError("{} CSV/PyG length mismatch: {} vs {}".format(
            task_type.upper(), len(frame), len(dataset)))
    # Length equality alone cannot detect a reordered CSV. Verify that every
    # graph still corresponds to the same compound row used at preprocessing.
    for index, expected_smiles in enumerate(frame["compound_iso_smiles"]):
        stored_smiles = getattr(dataset[index], "smiles", None)
        if stored_smiles is None or str(stored_smiles) != str(expected_smiles):
            raise ValueError(
                "{} CSV/PyG sample mismatch at row {}: {!r} vs {!r}".format(
                    task_type.upper(), index, expected_smiles, stored_smiles))
    cache_arg = getattr(args, "{}_esm_cache".format(task_type))
    cache_path = cache_arg or os.path.join(
        args.root, "data", "protein_esm2",
        "{}-esm2-t33-650m.pt".format(dataset_name))
    cache = load_and_validate_esm_cache(
        cache_path, frame["target_sequence"].tolist(), expected_dim=1280)
    return frame, dataset, cache["sequence_to_embedding"]


def print_split(name, split, excluded):
    print("{} tasks: train={} valid={} test={} | excluded={}/{}/{}".format(
        name, len(split["train"]), len(split["valid"]), len(split["test"]),
        excluded["train"], excluded["valid"], excluded["test"]))


def smoke_check(tasks):
    first = next(iter(tasks.values()))["support"][:2]
    batch = next(iter(DataLoader(first, batch_size=2, shuffle=False)))
    if batch.protein_esm.dim() != 2 or batch.protein_esm.size(1) != 1280:
        raise ValueError("Invalid protein_esm shape: {}".format(
            tuple(batch.protein_esm.shape)))
    if batch.edge_attr.dim() != 2 or batch.edge_attr.size(1) != 12:
        raise ValueError("Invalid edge_attr shape: {}".format(
            tuple(batch.edge_attr.shape)))


def evaluate_log(metrics, train_metrics, outer, step):
    pos = metrics["dti_positive_probability_mean"]
    neg = metrics["dti_negative_probability_mean"]
    print("\n[Valid] outer={} step={} joint={:.4f}".format(
        outer, step, scalar(metrics["joint_loss"])))
    print("  DTA: loss={:.4f} mse={:.4f} ci={:.4f} r2={:.4f} "
          "spearman={:.4f} pearson={:.4f}".format(
        scalar(metrics["dta_loss"]), metrics["dta_mse"], metrics["dta_ci"],
        metrics["dta_r2"], metrics["dta_spearman"],
        metrics["dta_pearson"]))
    print("  DTI: loss={:.4f} roc={:.4f} pr={:.4f} f1={:.4f} gap={:.4f} | "
          "grad_cos={:.4f} conflict={:.1%} pcgrad_ratio={:.3f}".format(
              scalar(metrics["dti_loss"]), metrics["dti_roc_auc"],
              metrics["dti_pr_auc"], metrics["dti_f1"], pos - neg,
              scalar(train_metrics["gradient_cosine_after_scheduler"]),
              train_metrics["pcgrad_trigger_rate"],
              scalar(train_metrics["pcgrad_projection_ratio"])))
    print("  Task balance: w_dta={:.4f} w_dti={:.4f} | "
          "grad_norm={:.4f}/{:.4f} ema_norm={:.4f}/{:.4f}".format(
              scalar(train_metrics["weight_dta"]),
              scalar(train_metrics["weight_dti"]),
              scalar(train_metrics["gradient_norm_dta"]),
              scalar(train_metrics["gradient_norm_dti"]),
              scalar(train_metrics["ema_gradient_norm_dta"]),
              scalar(train_metrics["ema_gradient_norm_dti"])))
    print("  Scheduler: advantage={:.4f}/{:.4f}/{:.4f} (DTA/DTI/joint) | "
          "reliability={:.3f}/{:.3f} strength={:.3f}/{:.3f}".format(
              scalar(train_metrics["scheduler_alignment_advantage_dta"]),
              scalar(train_metrics["scheduler_alignment_advantage_dti"]),
              scalar(train_metrics["scheduler_alignment_advantage_joint"]),
              scalar(train_metrics["scheduler_reliability_dta"]),
              scalar(train_metrics["scheduler_reliability_dti"]),
              scalar(train_metrics["scheduler_effective_strength_dta"]),
              scalar(train_metrics["scheduler_effective_strength_dti"])))
    print("  Scheduler tasks: raw={:.2f}/{:.2f} final={:.2f}/{:.2f} | "
          "raw_max={:.3f}/{:.3f}".format(
              scalar(train_metrics["raw_effective_tasks_dta"]),
              scalar(train_metrics["raw_effective_tasks_dti"]),
              scalar(train_metrics["effective_tasks_dta"]),
              scalar(train_metrics["effective_tasks_dti"]),
              scalar(train_metrics["raw_max_task_weight_dta"]),
              scalar(train_metrics["raw_max_task_weight_dti"])))


def main():
    args = parse_args()
    if args.support_update_mode != "aggregate" or args.train_query_update_mode != "aggregate":
        print("EXPERIMENT: support={}, train query={}; support batch train/eval={}/{}, "
              "train query batch={}. Valid/test query never updates. "
              "All other CoBind hyperparameters are retained.".format(
                  args.support_update_mode, args.train_query_update_mode,
                  args.support_train_batch_size, args.support_eval_batch_size,
                  args.train_query_batch_size))
    if args.joint_shot is not None:
        print("Joint {}-shot: DTA support={}, DTI support={}/class "
              "({} total), label={}".format(
                  args.joint_shot, args.nums, args.dti_shot,
                  2 * args.dti_shot, args.run_label))
    if args.meta_batch_size < 1 or args.candidate_tasks < args.meta_batch_size:
        raise ValueError(
            "--candidate_tasks must be >= --meta_batch_size >= 1")
    if args.second_order:
        if args.inner_optimizer != "sgd" or abs(args.inner_momentum) > 1e-12:
            raise ValueError(
                "--second_order 1 requires --inner_optimizer sgd "
                "--inner_momentum 0")
    if not 0.0 < args.joint_alpha < 1.0:
        raise ValueError("joint_alpha must be in (0, 1)")
    if args.joint_calibration_repeats < 1:
        raise ValueError("joint_calibration_repeats must be positive")
    if (args.joint_ref_dta is None) != (args.joint_ref_dti is None):
        raise ValueError("Supply both joint_ref_dta and joint_ref_dti")
    for value in (args.joint_ref_dta, args.joint_ref_dti):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("Joint references must be finite and positive")
    if not 0.0 <= args.transfer_cross_weight <= 1.0:
        raise ValueError("transfer_cross_weight must be in [0, 1]")
    if args.transfer_probe_lr is not None and (
            not math.isfinite(args.transfer_probe_lr) or args.transfer_probe_lr <= 0):
        raise ValueError("transfer_probe_lr must be finite and positive")
    if args.eval_interval < 1:
        raise ValueError("eval_interval must be positive")
    if args.selector_lr <= 0 or args.selector_temperature <= 0:
        raise ValueError("selector_lr and selector_temperature must be positive")
    if args.selector_hidden_dim < 1:
        raise ValueError("selector_hidden_dim must be positive")
    if args.gradient_consistency_temperature <= 0.0:
        raise ValueError(
            "--gradient_consistency_temperature must be positive")
    if not 0.0 <= args.pcgrad_strength <= 1.0:
        raise ValueError("--pcgrad_strength must be in [0, 1]")
    if args.pcgrad_power <= 0.0:
        raise ValueError("--pcgrad_power must be positive")
    seed_torch(args.seed)
    device = torch.device("cuda:{}".format(args.gpu_id)
                          if torch.cuda.is_available() else "cpu")
    print("Training device:", device)
    args.ckpt_dir = args.ckpt_dir or os.path.join(args.root, "ckpt")
    args.result_dir = args.result_dir or os.path.join(args.root, "results")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)

    if args.training_mode == "dta_only":
        run_dta_only(args, device)
        return
    if args.training_mode == "dti_only":
        run_dti_only(args, device)
        return

    dta_frame, dta_dataset, dta_embeddings = load_stream(args, "dta")
    dti_frame, dti_dataset, dti_embeddings = load_stream(args, "dti")
    dta_tasks, dta_split, dta_excluded = build_dta_tasks(
        dta_frame, dta_dataset, dta_embeddings, args.nums, args.seed,
        args.dta_min_query, args.dta_train_query_size)
    dti_tasks, dti_split, dti_excluded = build_dti_tasks(
        dti_frame, dti_dataset, dti_embeddings, args.dti_shot,
        args.dti_query_per_class, args.seed,
        args.dti_train_query_per_class, args.hop_negative_scope)
    print("\nIn-memory target split (seed={}; 80/10/10)".format(args.seed))
    print_split("KIBA DTA", dta_split, dta_excluded)
    print_split("BindingDB DTI", dti_split, dti_excluded)
    smoke_check(dta_tasks)
    smoke_check(dti_tasks)

    normalized_dta_targets = dta_frame["target_sequence"].map(normalize_sequence)
    training_affinity = dta_frame.loc[
        normalized_dta_targets.isin(set(dta_split["train"])), "affinity"]
    args.affinity_mean = float(training_affinity.mean())
    args.affinity_std = float(training_affinity.std())
    if not np.isfinite(args.affinity_std) or args.affinity_std <= 0:
        raise ValueError("Invalid training-target affinity standard deviation")
    for split_name in ("train", "valid", "test"):
        minimum = (args.candidate_tasks if split_name == "train" else
                   args.meta_batch_size if split_name == "valid" else 1)
        if len(dta_split[split_name]) < minimum or len(dti_split[split_name]) < minimum:
            raise ValueError("Not enough {} DTA/DTI tasks".format(split_name))

    model_dict = {"gine": GINENet, "gcn": AdaGCNNet}
    for gnn_name in args.gnn:
        seed_torch(args.seed)
        rng = np.random.RandomState(args.seed)
        run_name = "{}_{}_{}_seed{}".format(
            args.dta_dataset, args.dti_dataset, gnn_name, args.seed)
        if args.test_only:
            if not args.checkpoint:
                raise ValueError(
                    "--test_only requires --checkpoint pointing to an old "
                    "experiment directory or checkpoint file")
            checkpoint_base = (os.path.join(args.checkpoint, "model.pt")
                               if os.path.isdir(args.checkpoint)
                               else args.checkpoint)
            checkpoints = checkpoint_paths(checkpoint_base)
            result_dir = create_unique_run_directory(
                args.result_dir, run_name + "_test", args.run_label)
            run_final_tests(
                model_dict[gnn_name], checkpoints, device, args,
                dta_split, dta_tasks, dti_split, dti_tasks,
                result_dir, run_name)
            continue

        run_directory = create_unique_run_directory(
            args.ckpt_dir, run_name, args.run_label)
        checkpoint_base = os.path.join(run_directory, "model.pt")
        checkpoints = checkpoint_paths(checkpoint_base)
        result_dir = os.path.join(run_directory, "results")
        os.makedirs(result_dir, exist_ok=False)
        validation_path = os.path.join(
            result_dir, run_name + "_validation_history.csv")
        with open(os.path.join(run_directory, "run_config.json"), "w",
                  encoding="utf-8") as config_handle:
            json.dump(vars(args), config_handle, indent=2, sort_keys=True)
        print("New experiment directory:", run_directory)

        model = model_dict[gnn_name]().to(device)
        model.initialize_dta_output(args.affinity_mean)
        task_weights = build_task_weights(args).to(device)
        trainer = Trainer(model, device=device, task_weights=task_weights)
        trainer.selector_candidate_log_path = os.path.join(
            result_dir, run_name + "_selector_candidates.csv")
        if args.intra_task_weighting == "learned_gain_transfer" and args.selector_log_interval > 0:
            print("Selector candidate snapshots every {} updates: {}".format(
                args.selector_log_interval, trainer.selector_candidate_log_path))
        trainer.joint_reference = establish_joint_reference(
            trainer, model, args, dta_split, dta_tasks, dti_split, dti_tasks,
            run_directory)
        with open(os.path.join(run_directory, "run_config.json"), "w",
                  encoding="utf-8") as config_handle:
            configuration = dict(vars(args))
            configuration["joint_reference"] = trainer.joint_reference
            json.dump(configuration, config_handle, indent=2, sort_keys=True)
        print("Frozen joint reference:", trainer.joint_reference)
        scheduler = None
        if args.intra_task_weighting == "learned_gain_transfer":
            # CPU initialization of the policy must not consume the model's
            # stochastic adaptation sequence used by the baseline.
            with torch.random.fork_rng(devices=[]):
                scheduler = TaskSelector(
                    hidden_dim=args.selector_hidden_dim,
                    temperature=args.selector_temperature,
                    depth=args.selector_depth).to(device)
        decay, no_decay = [], []
        for name, parameter in model.named_parameters():
            tokens = ("bias", "norm", "eps")
            (no_decay if any(token in name.lower() for token in tokens)
             else decay).append(parameter)
        optimizer_groups = [
            {"params": decay, "weight_decay": args.model_weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        model_optimizer = torch.optim.AdamW(
            optimizer_groups, lr=args.meta_lr)
        scheduler_optimizer = (torch.optim.Adam(
            scheduler.parameters(), lr=args.selector_lr)
            if scheduler is not None else None)
        total_steps = args.outer_iters * args.meta_iterations_per_outer
        # Apply cosine annealing to the model parameter groups.
        def cosine_factor(step, total):
            progress = min(float(step) / max(1, total), 1.0)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        model_lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            model_optimizer,
            lr_lambda=lambda step: cosine_factor(step, total_steps))
        print(
            "[learning rates] initial: meta_lr={:.6e} "
            "task_weights={}; minimum meta_lr={:.6e}".format(
                model_optimizer.param_groups[0]["lr"],
                (args.task_weight_mode if args.use_dynamic_task_weights
                 else "fixed_1:1"),
                args.meta_lr * 0.1))
        validation_history = []
        training_history = []
        training_path = os.path.join(
            result_dir, run_name + "_training_history.csv")
        best_joint, best_dta, best_dti = float("inf"), float("inf"), -float("inf")
        global_step = 0
        validation_rng = np.random.RandomState(args.seed + 3000)
        print("Validation targets are resampled every meta-update "
              "({} DTA + {} DTI; seed={}).".format(
                  args.meta_batch_size, args.meta_batch_size,
                  args.seed + 3000))

        for outer in range(args.outer_iters):
            for inner in range(args.meta_iterations_per_outer):
                validation = (
                    sample_targets(
                        dta_split["valid"], args.meta_batch_size,
                        validation_rng),
                    sample_targets(
                        dti_split["valid"], args.meta_batch_size,
                        validation_rng),
                )
                selected_dta = sample_targets(
                    dta_split["train"], args.candidate_tasks, rng)
                selected_dti = sample_targets(
                    dti_split["train"], args.candidate_tasks, rng)
                train_metrics = trainer.train_step(
                    model, args, selected_dta, dta_tasks,
                    selected_dti, dti_tasks, scheduler,
                    model_optimizer, scheduler_optimizer, validation,
                    warmup=False,
                    update_scheduler=(inner % args.eval_interval == 0),
                    global_step=global_step)
                model_lr_scheduler.step()
                training_history.append(metrics_row(
                    train_metrics, phase="train", outer_iteration=outer + 1,
                    inner_iteration=inner, global_step=global_step,
                    scheduler_warmup=0))
                save_metrics_csv(training_history, training_path)

                if inner % args.eval_interval == 0:
                    # Keep evaluation episodes identical across Scheduler
                    # ablations while retaining dynamic support sampling.
                    random.seed(args.seed + 2000003 + 1019 * global_step)
                    prepared_valid = trainer.transfer_validation_tasks
                    valid_a = dta_tasks if prepared_valid is None else prepared_valid[0]
                    valid_i = dti_tasks if prepared_valid is None else prepared_valid[1]
                    metrics = trainer.predict(
                        model, args, validation[0], valid_a,
                        validation[1], valid_i)
                    trainer.transfer_validation_tasks = None
                    metrics["dta_validation_metric"] = metrics["dta_ci"]
                    metrics["dti_validation_metric"] = metrics["dti_pr_auc"]
                    current = normalized_joint_metrics(
                        metrics, trainer.joint_reference)
                    evaluate_log(metrics, train_metrics, outer + 1, inner)
                    if (args.intra_task_weighting == "learned_gain_transfer" and
                            args.selector_reward_mode == "temporal_joint"):
                        selector_report = trainer.update_selector_from_validation(
                            current, scheduler_optimizer)
                        train_metrics.update(selector_report)
                        train_metrics["scheduler_loss"] = selector_report["selector_loss"]
                        training_history[-1].update(metrics_row(selector_report))
                        training_history[-1]["scheduler_loss"] = selector_report["selector_loss"]
                        save_metrics_csv(training_history, training_path)
                    current_dta = float(metrics["dta_mse"])
                    current_dti = float(metrics["dti_pr_auc"])
                    improved_joint = current < best_joint
                    improved_dta = current_dta < best_dta
                    improved_dti = current_dti > best_dti
                    validation_history.append(metrics_row(
                        dict(metrics, **train_metrics),
                        phase="validation",
                        outer_iteration=outer + 1,
                        inner_iteration=inner,
                        global_step=global_step,
                        improved_joint=int(improved_joint),
                        improved_dta=int(improved_dta),
                        improved_dti=int(improved_dti),
                    ))
                    save_metrics_csv(validation_history, validation_path)
                    selections = (
                        ("best_joint", improved_joint, current),
                        ("best_dta", improved_dta, current_dta),
                        ("best_dti", improved_dti, current_dti),
                    )
                    for selection, improved, selection_value in selections:
                        if improved:
                            torch.save(checkpoint_payload(
                                trainer, task_weights, scheduler, selection,
                                selection_value, outer + 1, global_step,
                                model_optimizer, scheduler_optimizer),
                                checkpoints[selection])
                            print("  {} checkpoint saved: {}".format(
                                selection, checkpoints[selection]))
                    if improved_joint:
                        best_joint = current
                    if improved_dta:
                        best_dta = current_dta
                    if improved_dti:
                        best_dti = current_dti
                global_step += 1

        run_final_tests(
            model_dict[gnn_name], checkpoints, device, args,
            dta_split, dta_tasks, dti_split, dti_tasks,
            result_dir, run_name)
        print("Validation history saved to:", validation_path)
        print("Training history saved to:", training_path)


if __name__ == "__main__":
    main()

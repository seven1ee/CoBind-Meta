"""Independent DTA/DTI meta-episodes with dynamic weighting and PCGrad."""

import copy
import csv
import hashlib
import os
import random
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, mean_squared_error
from sklearn.metrics import r2_score, roc_auc_score
from scipy.stats import rankdata
from torch import nn
try:
    # PyG >= 2.0
    from torch_geometric.loader import DataLoader
except ImportError:
    # PyG 1.x, commonly paired with PyTorch 1.10.x
    from torch_geometric.data import DataLoader
from utils.criterion import ci

EPS = 1e-8


def regression_correlations(labels, predictions):
    labels = np.asarray(labels, dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    def correlation(left, right):
        if left.size < 2 or np.std(left) <= EPS or np.std(right) <= EPS:
            return 0.0
        return float(np.corrcoef(left, right)[0, 1])

    return {
        "dta_pearson": correlation(labels, predictions),
        "dta_spearman": correlation(rankdata(labels), rankdata(predictions)),
    }


class EMAGradientTaskWeights(nn.Module):
    """Balance DTA/DTI contributions using shared-gradient norm EMAs.

    This module has no learned parameters.  During warmup both coefficients
    are one.  Afterwards, the task with the smaller historical gradient norm
    receives the larger coefficient.  The two coefficients always sum to two
    and are bounded symmetrically around one.
    """

    learnable_loss_weights = False

    def __init__(self, beta=0.85, minimum=0.5, maximum=1.5,
                 warmup_steps=20, power=0.5):
        super().__init__()
        if not 0.0 <= beta < 1.0:
            raise ValueError("EMA beta must be in [0, 1)")
        if minimum <= 0.0 or minimum > 1.0:
            raise ValueError("Minimum task weight must be in (0, 1]")
        if maximum < 1.0 or abs((minimum + maximum) - 2.0) > 1e-6:
            raise ValueError(
                "Task-weight bounds must be symmetric around one")
        if warmup_steps < 0:
            raise ValueError("Task-weight warmup steps must be non-negative")
        if power <= 0.0:
            raise ValueError("Gradient-norm power must be positive")
        self.beta = float(beta)
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.warmup_steps = int(warmup_steps)
        self.power = float(power)
        self.register_buffer("ema_norm_dta", torch.zeros(()))
        self.register_buffer("ema_norm_dti", torch.zeros(()))
        self.register_buffer("current_weight_dta", torch.ones(()))
        self.register_buffer("current_weight_dti", torch.ones(()))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))

    @property
    def weight_dta(self):
        return self.current_weight_dta

    @property
    def weight_dti(self):
        return self.current_weight_dti

    def combine(self, dta, dti):
        return self.weight_dta * dta + self.weight_dti * dti

    def update_from_gradients(self, dta_gradient, dti_gradient):
        norm_dta = dta_gradient.detach().norm()
        norm_dti = dti_gradient.detach().norm()
        with torch.no_grad():
            if int(self.num_updates.item()) == 0:
                self.ema_norm_dta.copy_(norm_dta)
                self.ema_norm_dti.copy_(norm_dti)
            else:
                self.ema_norm_dta.mul_(self.beta).add_(
                    norm_dta, alpha=1.0 - self.beta)
                self.ema_norm_dti.mul_(self.beta).add_(
                    norm_dti, alpha=1.0 - self.beta)
            self.num_updates.add_(1)
            if int(self.num_updates.item()) <= self.warmup_steps:
                self.current_weight_dta.fill_(1.0)
                self.current_weight_dti.fill_(1.0)
            else:
                # Tempered inverse-norm weighting. power=1 gives complete
                # inverse-norm balancing; power=0.5 is a gentler default.
                score_dta = (self.ema_norm_dta + EPS).pow(-self.power)
                score_dti = (self.ema_norm_dti + EPS).pow(-self.power)
                denominator = score_dta + score_dti + EPS
                weight_dta = 2.0 * score_dta / denominator
                weight_dta.clamp_(self.minimum, self.maximum)
                self.current_weight_dta.copy_(weight_dta)
                self.current_weight_dti.copy_(2.0 - weight_dta)
        return norm_dta, norm_dti


class DynamicWeightAverage(nn.Module):
    """Parameter-free DWA retained for ablation compatibility."""

    learnable_loss_weights = False

    def __init__(self, beta=0.7, temperature=1.0, minimum=0.5,
                 maximum=1.5, warmup_steps=20):
        super().__init__()
        if not 0.0 <= beta < 1.0:
            raise ValueError("DWA EMA beta must be in [0, 1)")
        if temperature <= 0.0:
            raise ValueError("DWA temperature must be positive")
        if minimum <= 0.0 or maximum < minimum:
            raise ValueError("Invalid DWA weight bounds")
        self.beta = float(beta)
        self.temperature = float(temperature)
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.warmup_steps = int(warmup_steps)
        self.register_buffer("ema_loss_dta", torch.zeros(()))
        self.register_buffer("ema_loss_dti", torch.zeros(()))
        self.register_buffer("previous_ema_dta", torch.zeros(()))
        self.register_buffer("previous_ema_dti", torch.zeros(()))
        self.register_buffer("current_weight_dta", torch.ones(()))
        self.register_buffer("current_weight_dti", torch.ones(()))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))

    @property
    def weight_dta(self):
        return self.current_weight_dta

    @property
    def weight_dti(self):
        return self.current_weight_dti

    def combine(self, dta, dti):
        return self.weight_dta * dta + self.weight_dti * dti

    def update_from_losses(self, loss_dta, loss_dti):
        loss_dta = loss_dta.detach()
        loss_dti = loss_dti.detach()
        with torch.no_grad():
            updates = int(self.num_updates.item())
            if updates == 0:
                self.ema_loss_dta.copy_(loss_dta)
                self.ema_loss_dti.copy_(loss_dti)
                self.previous_ema_dta.copy_(loss_dta)
                self.previous_ema_dti.copy_(loss_dti)
            else:
                old_dta = self.ema_loss_dta.clone()
                old_dti = self.ema_loss_dti.clone()
                self.ema_loss_dta.mul_(self.beta).add_(
                    loss_dta, alpha=1.0 - self.beta)
                self.ema_loss_dti.mul_(self.beta).add_(
                    loss_dti, alpha=1.0 - self.beta)
                self.previous_ema_dta.copy_(old_dta)
                self.previous_ema_dti.copy_(old_dti)
            self.num_updates.add_(1)
            if int(self.num_updates.item()) <= self.warmup_steps:
                self.current_weight_dta.fill_(1.0)
                self.current_weight_dti.fill_(1.0)
            else:
                rates = torch.stack((
                    self.ema_loss_dta / (self.previous_ema_dta + EPS),
                    self.ema_loss_dti / (self.previous_ema_dti + EPS)))
                weights = 2.0 * torch.softmax(rates / self.temperature, dim=0)
                weight_dta = weights[0].clamp(self.minimum, self.maximum)
                self.current_weight_dta.copy_(weight_dta)
                self.current_weight_dti.copy_(2.0 - weight_dta)


class Trainer(object):
    def __init__(self, net, device=None, task_weights=None):
        self.device = device or next(net.parameters()).device
        self.init_params = copy.deepcopy(net.state_dict())
        self.task_weights = task_weights or EMAGradientTaskWeights().to(
            self.device)
        self.training = False
        self.selector_pending_log_probs = []
        self.selector_previous_validation_loss = None
        self.selector_current_log_probs = None
        self.transfer_validation_tasks = None

    @staticmethod
    def _mean(values):
        return sum(loss * count for loss, count in values) / sum(
            count for _, count in values)

    def _dta_loss(self, net, samples, args, shuffle=False):
        values = []
        for data in self._batches(samples, args.batch_size, shuffle):
            data = data.to(self.device)
            affinity = data.y[:, 0].view(-1, 1).float()
            if args.noise == 1 and self.training and shuffle:
                affinity = affinity + torch.empty_like(affinity).uniform_(
                    -args.noise_val, args.noise_val)
            target = (affinity - args.affinity_mean) / (args.affinity_std + EPS)
            loss = nn.functional.mse_loss(net(data)["dta"], target)
            values.append((loss, int(data.y.size(0))))
        return self._mean(values)

    def _dti_loss(self, net, samples, args, shuffle=False):
        values = []
        for data in self._batches(samples, args.batch_size, shuffle):
            data = data.to(self.device)
            labels = data.y[:, 0].view(-1, 1).float()
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(data)["dti"], labels)
            values.append((loss, int(data.y.size(0))))
        return self._mean(values)

    def _loss(self, net, task, kind, args, part):
        function = self._dta_loss if kind == "dta" else self._dti_loss
        key = part + "_batches"
        return function(net, task.get(key, task[part]), args,
                        shuffle=part == "support")

    @staticmethod
    def _batches(samples, batch_size, shuffle=False):
        """Accept raw PyG samples or already-collated batches.

        Materializing a DataLoader in every inner step is expensive for tiny
        few-shot episodes. Prepared batches are plain lists and are reused.
        """
        if isinstance(samples, (list, tuple)) and samples and hasattr(samples[0], "batch"):
            return samples
        return DataLoader(samples, batch_size=batch_size, shuffle=shuffle)

    @staticmethod
    def _prepare_batches(task, args):
        """Collate an episode once on CPU and reuse it in all inner steps."""
        prepared = dict(task)
        if "support_batches" not in prepared:
            prepared["support_batches"] = list(DataLoader(
                prepared["support"], batch_size=args.batch_size, shuffle=False))
        if "query_batches" not in prepared:
            prepared["query_batches"] = list(DataLoader(
                prepared["query"], batch_size=args.batch_size, shuffle=False))
        return prepared

    @staticmethod
    def _sample_episode(task, kind, rng):
        """Build an episode according to its split-specific sampling policy."""
        policy = task.get("episode_policy", "fixed_all_remaining")
        if kind == "dta" and policy in (
                "dynamic_capped", "dynamic_support_all_remaining"):
            samples = list(task["pool"])
            rng.shuffle(samples)
            support_size = int(task["support_size"])
            query = samples[support_size:]
            if policy == "dynamic_capped":
                query = query[:int(task["query_size"])]
            return {"support": samples[:support_size], "query": query}
        if kind == "dti" and policy in (
                "dynamic_balanced_capped", "dynamic_support_all_remaining"):
            positive = list(task["positive_pool"])
            negative = list(task["negative_pool"])
            rng.shuffle(positive)
            rng.shuffle(negative)
            shot = int(task["shot"])
            positive_query = positive[shot:]
            negative_query = negative[shot:]
            if policy == "dynamic_balanced_capped":
                per_class = int(task["query_per_class"])
                positive_query = positive_query[:per_class]
                negative_query = negative_query[:per_class]
            return {"support": positive[:shot] + negative[:shot],
                    "query": positive_query + negative_query}
        return task

    def _adapt(self, net, task, kind, args, steps, training_episode=False,
               return_optimizer=False):
        adapted = copy.deepcopy(net).to(self.device)
        if args.inner_optimizer == "adam":
            optimizer = torch.optim.Adam(adapted.parameters(), lr=args.reg_lr)
        else:
            optimizer = torch.optim.SGD(
                adapted.parameters(), lr=args.reg_lr,
                momentum=args.inner_momentum)
        adapted.train()
        if getattr(args, "support_update_mode", "aggregate") == "minibatch":
            # Use raw support samples: prepared batches use the legacy query
            # batch size and cannot be re-split merely by passing another size.
            batch_size = getattr(args, "support_train_batch_size", 8) if (
                training_episode) else getattr(args, "support_eval_batch_size", 2)
            loader = DataLoader(task["support"], batch_size=batch_size,
                                shuffle=True)
            function = self._dta_loss if kind == "dta" else self._dti_loss
            for _ in range(steps):
                for data in loader:
                    optimizer.zero_grad(set_to_none=True)
                    function(adapted, [data], args, shuffle=True).backward()
                    optimizer.step()
        else:
            # Preserve the original full-support weighted loss and RNG path.
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                self._loss(adapted, task, kind, args, "support").backward()
                optimizer.step()
        return (adapted, optimizer) if return_optimizer else adapted

    def _query_minibatch_update(self, adapted, optimizer, task, kind, args):
        """Training only: sequential query updates, final pre-step gradient.

        The reporting loss is the sample-weighted mean of predictions made
        before each query batch update, not a loss of one fixed model.
        Preserve CoBind's query eval mode, loss scaling and per-episode
        optimizer isolation; this is not a full AdaMBind reproduction.
        """
        function = self._dta_loss if kind == "dta" else self._dti_loss
        values, last_gradients = [], None
        loader = DataLoader(task["query"], batch_size=getattr(
            args, "train_query_batch_size", 8), shuffle=False)
        for data in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = function(adapted, [data], args, shuffle=False)
            last_gradients = self._gradient_dict(adapted, loss)
            # autograd.grad does not populate parameter.grad. The same inner
            # optimizer continues from support, but only on this model copy.
            for name, parameter in adapted.named_parameters():
                parameter.grad = last_gradients[name].clone()
            optimizer.step()
            values.append((loss.detach(), int(data.y.size(0))))
        if last_gradients is None:
            raise ValueError("Training query must contain at least one sample")
        return self._mean(values), last_gradients

    @staticmethod
    def _gradient_dict(net, loss):
        named = list(net.named_parameters())
        grads = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True)
        return {name: (torch.zeros_like(p) if g is None else g.detach())
                for (name, p), g in zip(named, grads)}

    @staticmethod
    def _selected_gradient_vector(net, loss, names):
        """Return a detached gradient vector for a named parameter subset."""
        named = dict(net.named_parameters())
        parameters = [named[name] for name in names]
        gradients = torch.autograd.grad(
            loss, parameters, allow_unused=True)
        return torch.cat([
            (torch.zeros_like(parameter) if gradient is None else gradient)
            .detach().reshape(-1)
            for parameter, gradient in zip(parameters, gradients)
        ])

    @staticmethod
    def _vector(grads, names):
        return torch.cat([grads[name].reshape(-1) for name in names])

    @staticmethod
    def _parameter_delta_vector(before_net, after_net, names):
        """Flatten the full inner-loop parameter displacement."""
        before = dict(before_net.named_parameters())
        after = dict(after_net.named_parameters())
        return torch.cat([
            (after[name].detach() - before[name].detach()).reshape(-1)
            for name in names
        ])

    @staticmethod
    def _cosine(left, right):
        return torch.dot(left, right) / (left.norm() * right.norm() + EPS)

    @staticmethod
    def _relative_query_gain(before, after):
        """Fractional query-loss reduction on an identical episode query set."""
        before_value = before.detach()
        after_value = after.detach()
        return (before_value - after_value) / (before_value + EPS)

    @staticmethod
    def _task_scores(episodes, args):
        """Score training candidates within one DTA or DTI stream."""
        mode = args.intra_task_weighting
        if mode == "uniform":
            return None
        if mode in ("gradient_consistency", "adaptation_query_consistency",
                    "relative_query_gain"):
            return torch.stack([item[mode] for item in episodes])
        raise ValueError("Unsupported intra-task weighting: {}".format(mode))

    @staticmethod
    def _selected_episode_weights(episodes, device):
        """Average selected episode gradients without score reweighting."""
        count = len(episodes)
        if count == 0:
            raise ValueError("Cannot aggregate an empty episode selection")
        return torch.full((count,), 1.0 / count, device=device)

    @classmethod
    def _select_candidates(cls, episodes, args):
        """Keep the top meta-batch of training episodes from a candidate pool.

        Candidates were sampled without replacement by the training entrypoint.
        Uniform takes the first random candidates and avoids computing extra
        episodes. Active methods score every candidate before selection.
        """
        count = len(episodes)
        keep = int(args.meta_batch_size)
        if count < keep:
            raise ValueError("Need at least {} candidate episodes".format(keep))
        if count == keep or args.intra_task_weighting == "uniform":
            return episodes[:keep], count
        scores = cls._task_scores(episodes, args)
        chosen = sorted(torch.topk(scores, keep, largest=True).indices.tolist())
        return [episodes[index] for index in chosen], count

    def _episode(self, net, target, tasks, kind, args, relation_names, rng):
        task = self._sample_episode(tasks[target], kind, rng)
        task = self._prepare_batches(task, args)
        net.eval()
        # The same query set is used before and after support adaptation.
        # The before gradient is used only to score episode reliability.
        before = self._loss(net, task, kind, args, "query")
        before_relation = self._selected_gradient_vector(
            net, before, relation_names)
        if getattr(args, "train_query_update_mode", "aggregate") == "minibatch_last":
            adapted, inner_optimizer = self._adapt(
                net, task, kind, args, args.update_step_train,
                training_episode=True, return_optimizer=True)
            adapted.eval()
            after, gradients = self._query_minibatch_update(
                adapted, inner_optimizer, task, kind, args)
        else:
            adapted = self._adapt(
                net, task, kind, args, args.update_step_train,
                training_episode=True)
            adapted.eval()
            after = self._loss(adapted, task, kind, args, "query")
            gradients = self._gradient_dict(adapted, after)
        after_relation = self._vector(gradients, relation_names)
        consistency = self._cosine(before_relation, after_relation)
        adaptation_delta = self._parameter_delta_vector(
            net, adapted, relation_names)
        # Query gradient points uphill; -gradient is its descent direction.
        adaptation_query_consistency = -self._cosine(
            adaptation_delta, after_relation)
        return {
            "target": target,
            "loss": after.detach(),
            "improvement": before.detach() - after.detach(),
            "relative_query_gain": self._relative_query_gain(before, after),
            "gradients": gradients,
            "relation": after_relation,
            "before_relation": before_relation,
            "gradient_consistency": consistency.detach(),
            "adaptation_query_consistency": (
                adaptation_query_consistency.detach()),
        }

    def _features(self, own, other):
        losses = torch.stack([item["loss"] for item in own])
        normalized = (losses - losses.mean()) / (losses.std(unbiased=False) + EPS)
        reference = torch.stack([item["relation"] for item in other]).mean(0)
        features, cosines = [], []
        for index, item in enumerate(own):
            cosine = self._cosine(item["relation"], reference)
            cosines.append(cosine)
            features.append(torch.stack((
                normalized[index], cosine,
                torch.log(item["relation"].norm() + EPS),
                item["improvement"],
            )))
        features = torch.stack(features)
        # The signals have different scales. Rank episodes from their relative
        # values instead of letting log gradient norm dominate the MLP input.
        features = ((features - features.mean(0, keepdim=True)) /
                    (features.std(0, unbiased=False, keepdim=True) + EPS))
        return features.detach(), torch.stack(cosines)

    @staticmethod
    def _mix_with_uniform(weights, strength):
        """Conservatively interpolate a learned policy with uniform weights."""
        uniform = torch.full_like(weights, 1.0 / len(weights))
        if not torch.is_tensor(strength):
            strength = torch.as_tensor(
                strength, device=weights.device, dtype=weights.dtype)
        strength = strength.to(device=weights.device, dtype=weights.dtype)
        return uniform + strength.clamp(0.0, 1.0) * (weights - uniform)

    @staticmethod
    def _aggregate(episodes, weights, name, detach_weights=True):
        return sum((weight.detach() if detach_weights else weight)
                   * item["gradients"][name]
                   for weight, item in zip(weights, episodes))

    def _validation_objective(self, net, args, validation, dta_tasks, dti_tasks,
                              train_dta, train_dti, dta_weights, dti_weights,
                              episode_rng):
        """Candidate-vs-uniform validation-gradient alignment advantage.

        This avoids torch.func/stateless dependencies required only by newer
        PyTorch releases. Only the same shared parameter subset used by the
        scheduler features participates in this objective. Validation tasks
        never update the real model.
        """
        dta_gradients, dti_gradients = [], []
        for target in validation[0]:
            task = self._sample_episode(dta_tasks[target], "dta", episode_rng)
            task = self._prepare_batches(task, args)
            adapted = self._adapt(
                net, task, "dta", args, args.update_step_test)
            adapted.eval()
            loss = self._dta_loss(adapted, task["query_batches"], args)
            dta_gradients.append(self._gradient_dict(adapted, loss))
        for target in validation[1]:
            task = self._sample_episode(dti_tasks[target], "dti", episode_rng)
            task = self._prepare_batches(task, args)
            adapted = self._adapt(
                net, task, "dti", args, args.update_step_test)
            adapted.eval()
            loss = self._dti_loss(adapted, task["query_batches"], args)
            dti_gradients.append(self._gradient_dict(adapted, loss))

        if args.use_dynamic_task_weights:
            scale_dta = self.task_weights.weight_dta.detach()
            scale_dti = self.task_weights.weight_dti.detach()
        else:
            scale_dta = torch.ones((), device=self.device)
            scale_dti = torch.ones((), device=self.device)

        named = dict(net.named_parameters())
        relation_ids = {id(p) for p in net.scheduler_shared_parameters()}
        relation_names = [name for name, parameter in named.items()
                          if id(parameter) in relation_ids]
        if not relation_names:
            raise RuntimeError("Scheduler shared parameter set is empty")
        uniform_dta = torch.full_like(dta_weights, 1.0 / len(train_dta))
        uniform_dti = torch.full_like(dti_weights, 1.0 / len(train_dti))

        candidate_dta_parts, candidate_dti_parts = [], []
        uniform_dta_parts, uniform_dti_parts = [], []
        validation_dta_parts, validation_dti_parts = [], []
        for name in relation_names:
            candidate_dta_parts.append(scale_dta * self._aggregate(
                train_dta, dta_weights, name, False))
            candidate_dti_parts.append(scale_dti * self._aggregate(
                train_dti, dti_weights, name, False))
            uniform_dta_parts.append(scale_dta * self._aggregate(
                train_dta, uniform_dta, name, False))
            uniform_dti_parts.append(scale_dti * self._aggregate(
                train_dti, uniform_dti, name, False))
            validation_dta_parts.append(scale_dta * torch.stack(
                [item[name] for item in dta_gradients]).mean(0))
            validation_dti_parts.append(scale_dti * torch.stack(
                [item[name] for item in dti_gradients]).mean(0))

        flatten = lambda parts: torch.cat(
            [part.reshape(-1) for part in parts])
        candidate_dta = flatten(candidate_dta_parts)
        candidate_dti = flatten(candidate_dti_parts)
        uniform_dta_gradient = flatten(uniform_dta_parts)
        uniform_dti_gradient = flatten(uniform_dti_parts)
        validation_dta = flatten(validation_dta_parts).detach()
        validation_dti = flatten(validation_dti_parts).detach()

        candidate_alignment_dta = self._cosine(
            candidate_dta, validation_dta)
        uniform_alignment_dta = self._cosine(
            uniform_dta_gradient, validation_dta)
        candidate_alignment_dti = self._cosine(
            candidate_dti, validation_dti)
        uniform_alignment_dti = self._cosine(
            uniform_dti_gradient, validation_dti)
        advantage_dta = candidate_alignment_dta - uniform_alignment_dta
        advantage_dti = candidate_alignment_dti - uniform_alignment_dti

        candidate_joint = candidate_dta + candidate_dti
        uniform_joint = uniform_dta_gradient + uniform_dti_gradient
        validation_joint = validation_dta + validation_dti
        candidate_alignment_joint = self._cosine(
            candidate_joint, validation_joint)
        uniform_alignment_joint = self._cosine(
            uniform_joint, validation_joint)
        advantage_joint = (candidate_alignment_joint
                           - uniform_alignment_joint)
        alignment_weight = getattr(args, "scheduler_alignment_weight", 1.0)
        joint_weight = getattr(args, "scheduler_joint_alignment_weight", 0.25)
        objective = -alignment_weight * (
            advantage_dta + advantage_dti + joint_weight * advantage_joint)
        return {
            "loss": objective,
            "advantage_dta": advantage_dta.detach(),
            "advantage_dti": advantage_dti.detach(),
            "advantage_joint": advantage_joint.detach(),
            "candidate_alignment_dta": candidate_alignment_dta.detach(),
            "candidate_alignment_dti": candidate_alignment_dti.detach(),
            "candidate_alignment_joint": candidate_alignment_joint.detach(),
            "uniform_alignment_dta": uniform_alignment_dta.detach(),
            "uniform_alignment_dti": uniform_alignment_dti.detach(),
            "uniform_alignment_joint": uniform_alignment_joint.detach(),
        }

    def _selector_features(self, own):
        # Observations from the same query episode, detached from the model.
        # Each column is standardized within its stream by TaskSelector.
        losses = torch.stack([item["loss"] for item in own])
        gains = torch.stack([item["relative_query_gain"] for item in own])
        return torch.stack((losses, gains), dim=1).detach()

    def _record_selector_candidates(self, args, global_step, kind, pool, features,
                                    actions, diagnostics):
        """Snapshot the actual pre-update policy; no extra episodes or draws."""
        path = self.selector_candidate_log_path
        rows = features.detach().cpu().tolist()
        standardized = diagnostics["standardized_features"].detach().cpu().tolist()
        probabilities = diagnostics["sampling_probability"].detach().cpu().tolist()
        logits = diagnostics["logits"].detach().cpu().tolist()
        draws = [float(value.cpu()) for value in diagnostics["draw_probability"]]
        action_order = {candidate: rank for rank, candidate in enumerate(actions)}
        fieldnames = ["step", "task_type", "target_id", "candidate_index",
                      "query_loss_after", "relative_query_gain", "sampling_probability",
                      "selected", "query_loss_after_standardized", "relative_query_gain_standardized",
                      "selector_logit", "selection_rank", "draw_probability", "seed", "global_step"]
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        new_file = not os.path.isfile(path) or os.path.getsize(path) == 0
        targets = []
        known = getattr(self, "_logged_selector_targets", set())
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if new_file:
                writer.writeheader()
            for index, episode in enumerate(pool):
                sequence = str(episode["target"])
                target_id = hashlib.sha256(sequence.encode("utf-8")).hexdigest()
                rank = action_order.get(index)
                writer.writerow({"step": int(global_step) + 1, "task_type": kind,
                                 "target_id": target_id, "candidate_index": index,
                                 "query_loss_after": rows[index][0], "relative_query_gain": rows[index][1],
                                 "sampling_probability": probabilities[index], "selected": int(rank is not None),
                                 "query_loss_after_standardized": standardized[index][0],
                                 "relative_query_gain_standardized": standardized[index][1],
                                 "selector_logit": logits[index],
                                 "selection_rank": rank + 1 if rank is not None else "",
                                 "draw_probability": draws[rank] if rank is not None else "",
                                 "seed": args.seed, "global_step": int(global_step)})
                key = (kind, target_id)
                if key not in known:
                    targets.append({"task_type": kind, "target_id": target_id, "target_sequence": sequence})
                    known.add(key)
        self._logged_selector_targets = known
        mapping = os.path.splitext(path)[0] + "_targets.csv"
        mapping_new = not os.path.isfile(mapping) or os.path.getsize(mapping) == 0
        with open(mapping, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["task_type", "target_id", "target_sequence"])
            if mapping_new:
                writer.writeheader()
            writer.writerows(targets)

    def _learned_select(self, net, args, dta_pool, dti_pool, selector,
                        selector_optimizer, global_step):
        """Sample tasks; cross-transfer rewards credit this selection only."""
        if selector is None or selector_optimizer is None:
            raise ValueError("learned_gain_transfer requires a selector and optimizer")
        fa = self._selector_features(dta_pool)
        fi = self._selector_features(dti_pool)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(args.seed + 7000003 + 1031 * int(global_step))
        interval = int(getattr(args, "selector_log_interval", 100))
        record = (bool(getattr(self, "selector_candidate_log_path", None)) and
                  interval > 0 and (int(global_step) + 1) % interval == 0)
        diagnostic_a, diagnostic_i = ({}, {}) if record else (None, None)
        aa, log_a, entropy_a = selector.sample(
            fa, "dta", args.meta_batch_size, generator, diagnostics=diagnostic_a)
        ai, log_i, entropy_i = selector.sample(
            fi, "dti", args.meta_batch_size, generator, diagnostics=diagnostic_i)
        if record:
            self._record_selector_candidates(args, global_step, "dta", dta_pool, fa, aa, diagnostic_a)
            self._record_selector_candidates(args, global_step, "dti", dti_pool, fi, ai, diagnostic_i)
        cross_reward = getattr(args, "selector_reward_mode", "cross_transfer") == "cross_transfer"
        if cross_reward:
            # No stale policy graphs or credit for unmeasured prior selections.
            self.selector_current_log_probs = (log_a, log_i)
        else:
            self.selector_pending_log_probs.append(log_a + log_i)
        selected_a = [dta_pool[index] for index in sorted(aa)]
        selected_i = [dti_pool[index] for index in sorted(ai)]
        zero = fa.new_zeros(())
        stats = {"selector_updated": 0.0, "selector_loss": zero,
                 "selector_reward": zero, "selector_previous_valid_loss": zero,
                 "selector_current_valid_loss": zero,
                 "selector_pending_steps": (0.0 if cross_reward else
                                            float(len(self.selector_pending_log_probs))),
                 "selector_entropy_dta": entropy_a.detach(),
                 "selector_entropy_dti": entropy_i.detach(),
                 "selector_selected_query_loss_dta": fa[aa, 0].mean(),
                 "selector_selected_query_loss_dti": fi[ai, 0].mean(),
                 "selector_selected_relative_gain_dta": fa[aa, 1].mean(),
                 "selector_selected_relative_gain_dti": fi[ai, 1].mean()}
        return selected_a, selected_i, stats

    def update_selector_from_validation(self, fixed_joint_loss, selector_optimizer):
        """REINFORCE credit for selections between two existing validations.

        No extra model update or validation episode is constructed here.
        Previous validation is a detached temporal reward baseline, not a
        matched random-selection counterfactual.
        """
        current = float(fixed_joint_loss)
        if not np.isfinite(current):
            raise FloatingPointError("Non-finite selector validation loss")
        previous = self.selector_previous_validation_loss
        count = len(self.selector_pending_log_probs)
        report = {"selector_updated": 0.0, "selector_loss": 0.0,
                  "selector_reward": 0.0,
                  "selector_previous_valid_loss": current if previous is None else previous,
                  "selector_current_valid_loss": current,
                  "selector_pending_steps": float(count)}
        if previous is not None and count:
            reward = (previous - current) / (previous + EPS)
            # No model gradient path: only cached selector log probabilities.
            loss = -reward * torch.stack(self.selector_pending_log_probs).mean()
            selector_optimizer.zero_grad()
            loss.backward()
            selector_optimizer.step()
            report.update(selector_updated=1.0,
                          selector_loss=float(loss.detach().cpu()),
                          selector_reward=reward)
        # First evaluation establishes the baseline; no undefined reward.
        self.selector_pending_log_probs.clear()
        self.selector_previous_validation_loss = current
        return report

    @staticmethod
    def _transfer_rewards(base, branch_a, branch_i, reference, cross_weight):
        """Detached, fixed-scale loss improvements; positive means helpful."""
        own_a = (base[0] - branch_a[0]) / reference["dta"]
        cross_a = (base[1] - branch_a[1]) / reference["dti"]
        own_i = (base[1] - branch_i[1]) / reference["dti"]
        cross_i = (base[0] - branch_i[0]) / reference["dta"]
        return {
            "transfer_gain_dta_self": own_a,
            "transfer_gain_dta_to_dti": cross_a,
            "transfer_gain_dti_self": own_i,
            "transfer_gain_dti_to_dta": cross_i,
            "selector_reward_dta": (1.0 - cross_weight) * own_a + cross_weight * cross_a,
            "selector_reward_dti": (1.0 - cross_weight) * own_i + cross_weight * cross_i,
        }

    @staticmethod
    def _transfer_probe_state(base, shared_names, gradient, probe_lr):
        """SGD probe on shared parameters only; never mutate base or heads."""
        state = dict(base)
        offset = 0
        with torch.no_grad():
            for name in shared_names:
                parameter = base[name]
                size = parameter.numel()
                delta = gradient[offset:offset + size].view_as(parameter)
                state[name] = parameter - float(probe_lr) * delta.detach()
                offset += size
        if offset != gradient.numel():
            raise ValueError("Shared probe-gradient dimensions do not match")
        return state

    def _transfer_validation(self, validation, dta_tasks, dti_tasks, args,
                             global_step):
        # Same targets as the ordinary valid call, with one dynamic episode
        # per target reused by all three probe models and post-update valid.
        rng = random.Random(args.seed + 2000003 + 1019 * int(global_step))
        prepared = []
        for targets, tasks, kind in ((validation[0], dta_tasks, "dta"),
                                     (validation[1], dti_tasks, "dti")):
            prepared.append({target: self._prepare_batches(
                self._sample_episode(tasks[target], kind, rng), args)
                for target in targets})
        return tuple(prepared)

    def _measure_transfer(self, net, args, validation, dta_tasks, dti_tasks,
                          shared_names, grad_a, grad_i, global_step, probe_lr):
        """Paired validation of base / DTA-only / DTI-only shared SGD probes.

        Inner adaptation remains differentiable locally; this is NOT wrapped
        in no_grad. Query evaluation and all reward scalars are detached.
        One reusable probe module is isolated from the real model/optimizer.
        """
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        cpu_state = torch.get_rng_state()
        cuda_state = (torch.cuda.get_rng_state_all()
                      if torch.cuda.is_available() else None)
        training = self.training
        try:
            self.training = False  # No training label-noise during valid.
            prepared = self._transfer_validation(
                validation, dta_tasks, dti_tasks, args, global_step)
            base = {name: value.detach().clone()
                    for name, value in self.init_params.items()}
            probe = copy.deepcopy(net).to(self.device)
            branch_a = self._transfer_probe_state(
                base, shared_names, grad_a, probe_lr)
            branch_i = self._transfer_probe_state(
                base, shared_names, grad_i, probe_lr)
            outcomes = []
            seed = args.seed + 5000011 + 1033 * int(global_step)
            for state in (base, branch_a, branch_i):
                # Identical dropout/inner-loop RNG sequence in all branches.
                random.seed(seed)
                np.random.seed(seed % (2 ** 32))
                torch.manual_seed(seed)
                if cuda_state is not None:
                    torch.cuda.manual_seed_all(seed)
                loss_a, _, _ = self._evaluate(
                    probe, list(validation[0]), prepared[0], "dta", args, state)
                loss_i, _, _ = self._evaluate(
                    probe, list(validation[1]), prepared[1], "dti", args, state)
                outcomes.append((float(loss_a.detach().cpu()),
                                 float(loss_i.detach().cpu())))
            if not all(np.isfinite(value) for pair in outcomes for value in pair):
                raise FloatingPointError("Non-finite transfer probe loss")
            self.transfer_validation_tasks = prepared
            return outcomes
        finally:
            self.training = training
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)

    def _update_selector_cross_transfer(
            self, net, args, validation, dta_tasks, dti_tasks, shared_names,
            grad_a, grad_i, selector_optimizer, global_step, probe_lr):
        if self.selector_current_log_probs is None:
            raise RuntimeError("Cross-transfer update requires current selection log-probabilities")
        reference = getattr(self, "joint_reference", None)
        if reference is None:
            raise RuntimeError("Cross-transfer update requires frozen joint reference losses")
        outcomes = self._measure_transfer(
            net, args, validation, dta_tasks, dti_tasks, shared_names,
            grad_a, grad_i, global_step, probe_lr)
        report = self._transfer_rewards(
            outcomes[0], outcomes[1], outcomes[2], reference,
            args.transfer_cross_weight)
        log_a, log_i = self.selector_current_log_probs
        reward_a = report["selector_reward_dta"]
        reward_i = report["selector_reward_dti"]
        loss = -(reward_a * log_a + reward_i * log_i)
        selector_optimizer.zero_grad()
        loss.backward()
        selector_optimizer.step()
        report.update(
            selector_updated=1.0, selector_loss=float(loss.detach().cpu()),
            selector_reward=0.5 * (reward_a + reward_i),
            selector_pending_steps=1.0,
            transfer_probe_lr=float(probe_lr),
            transfer_cross_weight=float(args.transfer_cross_weight),
            transfer_base_loss_dta=outcomes[0][0],
            transfer_base_loss_dti=outcomes[0][1],
            transfer_dta_branch_loss_dta=outcomes[1][0],
            transfer_dta_branch_loss_dti=outcomes[1][1],
            transfer_dti_branch_loss_dta=outcomes[2][0],
            transfer_dti_branch_loss_dti=outcomes[2][1],
            transfer_probe_delta_norm_dta=float((probe_lr * grad_a.detach()).norm().cpu()),
            transfer_probe_delta_norm_dti=float((probe_lr * grad_i.detach()).norm().cpu()))
        self.selector_current_log_probs = None
        return report

    def train_step(self, net, args, dta_targets, dta_tasks, dti_targets,
                   dti_tasks, scheduler, model_optimizer, scheduler_optimizer,
                   validation, warmup=False, update_scheduler=True,
                   global_step=0):
        self.training = True
        self.transfer_validation_tasks = None
        self.selector_current_log_probs = None
        net.load_state_dict(self.init_params)
        named = dict(net.named_parameters())
        relation_ids = {id(p) for p in net.scheduler_shared_parameters()}
        shared_ids = {id(p) for p in net.shared_parameters()}
        dta_ids = {id(p) for p in net.dta_head_parameters()}
        dti_ids = {id(p) for p in net.dti_head_parameters()}
        relation_names = [name for name, p in named.items() if id(p) in relation_ids]

        dta_candidate_count = len(dta_targets)
        dti_candidate_count = len(dti_targets)
        if args.intra_task_weighting == "uniform":
            # sample_targets already shuffled the candidate pool; the first
            # eight are a random control with no discarded-episode cost.
            dta_targets = dta_targets[:args.meta_batch_size]
            dti_targets = dti_targets[:args.meta_batch_size]
        train_episode_rng = random.Random(args.seed + 1009 * int(global_step))
        scheduler_episode_rng = random.Random(
            args.seed + 1000003 + 1013 * int(global_step))
        dta_eps = [self._episode(net, x, dta_tasks, "dta", args, relation_names,
                                train_episode_rng)
                   for x in dta_targets]
        dti_eps = [self._episode(net, x, dti_tasks, "dti", args, relation_names,
                                train_episode_rng)
                   for x in dti_targets]
        # Record the full pool before top-k so selection benefits can be audited.
        candidate_gain_dta = torch.stack([
            item["relative_query_gain"] for item in dta_eps]).mean()
        candidate_gain_dti = torch.stack([
            item["relative_query_gain"] for item in dti_eps]).mean()
        learner_stats = {}
        if args.intra_task_weighting == "learned_gain_transfer":
            keep_policy_graph = (update_scheduler or getattr(
                args, "selector_reward_mode", "cross_transfer") == "temporal_joint")
            with torch.set_grad_enabled(keep_policy_graph):
                dta_eps, dti_eps, learner_stats = self._learned_select(
                    net, args, dta_eps, dti_eps, scheduler, scheduler_optimizer,
                    global_step)
        else:
            dta_eps, _ = self._select_candidates(dta_eps, args)
            dti_eps, _ = self._select_candidates(dti_eps, args)
        # Retain the scored episodes and their adapted-query gradients.
        # Fresh support/query sampling happens on the next training step,
        # not between selection and the current meta-update.
        dta_features, dta_cosines = self._features(dta_eps, dti_eps)
        dti_features, dti_cosines = self._features(dti_eps, dta_eps)

        zero = torch.zeros((), device=self.device)
        scheduler_stats = {
            "advantage_dta": zero, "advantage_dti": zero,
            "advantage_joint": zero,
            "candidate_alignment_dta": zero,
            "candidate_alignment_dti": zero,
            "candidate_alignment_joint": zero,
            "uniform_alignment_dta": zero,
            "uniform_alignment_dti": zero,
            "uniform_alignment_joint": zero,
        }
        scheduler_reliability_dta = zero
        scheduler_reliability_dti = zero
        requested_strength = float(getattr(args, "scheduler_strength", 0.40))
        effective_strength_dta = zero
        effective_strength_dti = zero

        # Selection and aggregation are separate: all selected tasks are equal.
        dta_weights = self._selected_episode_weights(dta_eps, self.device)
        dti_weights = self._selected_episode_weights(dti_eps, self.device)
        raw_dta_weights, raw_dti_weights = dta_weights, dti_weights
        scheduler_loss = learner_stats.get("selector_loss", zero)

        if abs(float(dta_weights.sum().detach().cpu()) - 1.0) > 1e-5:
            raise RuntimeError("DTA task weights do not sum to one")
        if abs(float(dti_weights.sum().detach().cpu()) - 1.0) > 1e-5:
            raise RuntimeError("DTI task weights do not sum to one")

        loss_dta = sum(w.detach() * x["loss"] for w, x in zip(dta_weights, dta_eps))
        loss_dti = sum(w.detach() * x["loss"] for w, x in zip(dti_weights, dti_eps))
        model_optimizer.zero_grad()
        if args.use_dynamic_task_weights:
            if hasattr(self.task_weights, "update_from_losses"):
                self.task_weights.update_from_losses(loss_dta, loss_dti)
            model_loss = self.task_weights.combine(loss_dta, loss_dti)
            # DWA and EMA GradNorm have no learned parameters. EMA GradNorm is
            # updated below after both shared gradients are available.
            if getattr(self.task_weights, "learnable_loss_weights", True):
                model_loss.backward()
        else:
            model_loss = loss_dta + loss_dti

        shared_names = [name for name, p in named.items() if id(p) in shared_ids]
        uniform_a = torch.full(
            (len(dta_eps),), 1 / len(dta_eps), device=self.device)
        uniform_i = torch.full(
            (len(dti_eps),), 1 / len(dti_eps), device=self.device)
        raw_a = torch.cat([self._aggregate(dta_eps, uniform_a, n).reshape(-1)
                           for n in shared_names])
        raw_i = torch.cat([self._aggregate(dti_eps, uniform_i, n).reshape(-1)
                           for n in shared_names])
        grad_a = torch.cat([self._aggregate(dta_eps, dta_weights, n).reshape(-1)
                            for n in shared_names])
        grad_i = torch.cat([self._aggregate(dti_eps, dti_weights, n).reshape(-1)
                            for n in shared_names])
        cosine_before_scheduler = self._cosine(raw_a, raw_i)
        cosine_after_scheduler = self._cosine(grad_a, grad_i)
        norm_a = grad_a.norm().detach()
        norm_i = grad_i.norm().detach()
        if (args.intra_task_weighting == "learned_gain_transfer" and
                getattr(args, "selector_reward_mode", "cross_transfer") == "cross_transfer" and
                update_scheduler):
            probe_lr = (args.transfer_probe_lr if args.transfer_probe_lr is not None
                        else model_optimizer.param_groups[0]["lr"])
            learner_stats.update(self._update_selector_cross_transfer(
                net, args, validation, dta_tasks, dti_tasks, shared_names,
                grad_a, grad_i, scheduler_optimizer, global_step, probe_lr))
            scheduler_loss = learner_stats["selector_loss"]
        # Policy credit never leaks to a later, unrelated candidate group.
        self.selector_current_log_probs = None
        if (args.use_dynamic_task_weights and
                hasattr(self.task_weights, "update_from_gradients")):
            norm_a, norm_i = self.task_weights.update_from_gradients(
                grad_a, grad_i)
        if args.use_dynamic_task_weights:
            scale_a = self.task_weights.weight_dta.detach()
            scale_i = self.task_weights.weight_dti.detach()
        else:
            scale_a = torch.ones((), device=self.device)
            scale_i = torch.ones((), device=self.device)
        scaled_a = scale_a * grad_a
        scaled_i = scale_i * grad_i
        dot = torch.dot(scaled_a, scaled_i)
        conflict = bool(dot < 0)
        projected_a, projected_i = scaled_a, scaled_i
        projection_ratio = dot.new_zeros(())
        if conflict and args.use_pcgrad:
            if args.pcgrad_mode == "hard":
                projection_ratio = dot.new_ones(())
            else:
                conflict_severity = (-self._cosine(
                    scaled_a, scaled_i)).clamp(0.0, 1.0)
                projection_ratio = (
                    float(args.pcgrad_strength)
                    * conflict_severity.pow(float(args.pcgrad_power))
                ).clamp(0.0, 1.0)

            # Symmetric two-task projection. Both sides use the original
            # gradients, so the result is independent of projection order.
            # In soft mode, projection_ratio grows smoothly with the
            # magnitude of the negative cosine instead of forcing full
            # orthogonalization for every negative dot product.
            projected_a = (scaled_a - projection_ratio * dot * scaled_i
                           / (scaled_i.square().sum() + EPS))
            projected_i = (scaled_i - projection_ratio * dot * scaled_a
                           / (scaled_a.square().sum() + EPS))
        cosine_after = self._cosine(projected_a, projected_i)
        retention_a = projected_a.norm() / (scaled_a.norm() + EPS)
        retention_i = projected_i.norm() / (scaled_i.norm() + EPS)

        # EMA balances shared parameters only; heads retain episode weighting.
        # Keep the existing behavior for other task-weighting modes.
        ema_shared_only = isinstance(self.task_weights, EMAGradientTaskWeights)
        head_scale_a = 1.0 if ema_shared_only else scale_a
        head_scale_i = 1.0 if ema_shared_only else scale_i
        offset = 0
        for name, parameter in named.items():
            if id(parameter) in shared_ids:
                size = parameter.numel()
                parameter.grad = (projected_a[offset:offset + size]
                                  + projected_i[offset:offset + size]
                                  ).view_as(parameter).clone()
                offset += size
            elif id(parameter) in dta_ids:
                parameter.grad = (head_scale_a * self._aggregate(
                    dta_eps, dta_weights, name)).clone()
            elif id(parameter) in dti_ids:
                parameter.grad = (head_scale_i * self._aggregate(
                    dti_eps, dti_weights, name)).clone()
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
        model_optimizer.step()
        if (args.use_dynamic_task_weights and
                hasattr(self.task_weights, "clamp_")):
            self.task_weights.clamp_()
        self.init_params = copy.deepcopy(net.state_dict())

        metrics = {
            "loss_dta": loss_dta, "loss_dti": loss_dti,
            "weighted_loss_dta": scale_a * loss_dta,
            "weighted_loss_dti": scale_i * loss_dti,
            "weight_dta": scale_a, "weight_dti": scale_i,
            "gradient_norm_dta": norm_a,
            "gradient_norm_dti": norm_i,
            "ema_gradient_norm_dta": getattr(
                self.task_weights, "ema_norm_dta", norm_a).detach(),
            "ema_gradient_norm_dti": getattr(
                self.task_weights, "ema_norm_dti", norm_i).detach(),
            "mean_task_weight_dta": dta_weights.mean(),
            "mean_task_weight_dti": dti_weights.mean(),
            "candidate_tasks_dta": dta_candidate_count,
            "candidate_tasks_dti": dti_candidate_count,
            "selected_tasks_dta": len(dta_eps),
            "selected_tasks_dti": len(dti_eps),
            "scheduler_entropy_dta": -(dta_weights * torch.log(
                dta_weights + EPS)).sum(),
            "scheduler_entropy_dti": -(dti_weights * torch.log(
                dti_weights + EPS)).sum(),
            "effective_tasks_dta": 1.0 / (dta_weights.square().sum() + EPS),
            "effective_tasks_dti": 1.0 / (dti_weights.square().sum() + EPS),
            "max_task_weight_dta": dta_weights.max(),
            "max_task_weight_dti": dti_weights.max(),
            "raw_effective_tasks_dta": 1.0 / (
                raw_dta_weights.square().sum() + EPS),
            "raw_effective_tasks_dti": 1.0 / (
                raw_dti_weights.square().sum() + EPS),
            "raw_max_task_weight_dta": raw_dta_weights.max(),
            "raw_max_task_weight_dti": raw_dti_weights.max(),
            "gradient_cosine_before_scheduler": cosine_before_scheduler,
            "gradient_cosine_after_scheduler": cosine_after_scheduler,
            "gradient_cosine_after_pcgrad": cosine_after,
            "pcgrad_retained_norm_dta": retention_a,
            "pcgrad_retained_norm_dti": retention_i,
            "pcgrad_projection_ratio": projection_ratio,
            "mean_task_cross_cosine": torch.cat(
                (dta_cosines, dti_cosines)).mean(),
            "mean_gradient_consistency_dta": torch.stack([
                item["gradient_consistency"] for item in dta_eps]).mean(),
            "mean_gradient_consistency_dti": torch.stack([
                item["gradient_consistency"] for item in dti_eps]).mean(),
            "min_gradient_consistency_dta": torch.stack([
                item["gradient_consistency"] for item in dta_eps]).min(),
            "min_gradient_consistency_dti": torch.stack([
                item["gradient_consistency"] for item in dti_eps]).min(),
            "max_gradient_consistency_dta": torch.stack([
                item["gradient_consistency"] for item in dta_eps]).max(),
            "max_gradient_consistency_dti": torch.stack([
                item["gradient_consistency"] for item in dti_eps]).max(),
            "mean_adaptation_query_consistency_dta": torch.stack([
                item["adaptation_query_consistency"]
                for item in dta_eps]).mean(),
            "mean_adaptation_query_consistency_dti": torch.stack([
                item["adaptation_query_consistency"]
                for item in dti_eps]).mean(),
            "min_adaptation_query_consistency_dta": torch.stack([
                item["adaptation_query_consistency"]
                for item in dta_eps]).min(),
            "min_adaptation_query_consistency_dti": torch.stack([
                item["adaptation_query_consistency"]
                for item in dti_eps]).min(),
            "max_adaptation_query_consistency_dta": torch.stack([
                item["adaptation_query_consistency"]
                for item in dta_eps]).max(),
            "max_adaptation_query_consistency_dti": torch.stack([
                item["adaptation_query_consistency"]
                for item in dti_eps]).max(),
            "mean_learning_progress_dta": torch.stack([
                item["improvement"] for item in dta_eps]).mean(),
            "mean_learning_progress_dti": torch.stack([
                item["improvement"] for item in dti_eps]).mean(),
            "mean_relative_query_gain_dta": torch.stack([
                item["relative_query_gain"] for item in dta_eps]).mean(),
            "mean_relative_query_gain_dti": torch.stack([
                item["relative_query_gain"] for item in dti_eps]).mean(),
            "candidate_mean_relative_query_gain_dta": candidate_gain_dta,
            "candidate_mean_relative_query_gain_dti": candidate_gain_dti,
            "gradient_conflict_rate": float(conflict),
            "pcgrad_trigger_rate": float(conflict and args.use_pcgrad),
            # Selector reports may already contain a Python float.
            "scheduler_loss": (scheduler_loss.detach()
                               if torch.is_tensor(scheduler_loss)
                               else float(scheduler_loss)),
            "scheduler_alignment_advantage_dta": scheduler_stats["advantage_dta"],
            "scheduler_alignment_advantage_dti": scheduler_stats["advantage_dti"],
            "scheduler_alignment_advantage_joint": scheduler_stats["advantage_joint"],
            "scheduler_candidate_alignment_dta": scheduler_stats["candidate_alignment_dta"],
            "scheduler_candidate_alignment_dti": scheduler_stats["candidate_alignment_dti"],
            "scheduler_candidate_alignment_joint": scheduler_stats["candidate_alignment_joint"],
            "scheduler_uniform_alignment_dta": scheduler_stats["uniform_alignment_dta"],
            "scheduler_uniform_alignment_dti": scheduler_stats["uniform_alignment_dti"],
            "scheduler_uniform_alignment_joint": scheduler_stats["uniform_alignment_joint"],
            "scheduler_reliability_dta": scheduler_reliability_dta,
            "scheduler_reliability_dti": scheduler_reliability_dti,
            "scheduler_requested_strength": requested_strength,
            "scheduler_effective_strength_dta": effective_strength_dta,
            "scheduler_effective_strength_dti": effective_strength_dti,
            "task_weight_sum_dta": dta_weights.sum(),
            "task_weight_sum_dti": dti_weights.sum(),
            "dta_head_has_gradient": float(any(
                p.grad is not None and torch.any(p.grad != 0) for p in net.dta_head_parameters())),
            "dti_head_has_gradient": float(any(
                p.grad is not None and torch.any(p.grad != 0) for p in net.dti_head_parameters())),
        }
        metrics.update(learner_stats)
        if not all(np.isfinite(float(v.detach().cpu()) if torch.is_tensor(v) else v)
                   for v in metrics.values()):
            raise FloatingPointError("Non-finite training metric")
        return metrics

    def train_step_dta_only(self, net, args, dta_targets, dta_tasks,
                            model_optimizer):
        """DTA-only FOMAML update with uniform target-task weighting."""
        self.training = True
        net.load_state_dict(self.init_params)
        named = dict(net.named_parameters())
        shared_ids = {id(p) for p in net.shared_parameters()}
        dta_ids = {id(p) for p in net.dta_head_parameters()}
        relation_names = [name for name, p in named.items()
                          if id(p) in shared_ids]
        episodes = [self._episode(
            net, target, dta_tasks, "dta", args, relation_names, random)
            for target in dta_targets]
        weights = torch.full(
            (len(episodes),), 1.0 / len(episodes), device=self.device)
        loss = sum(weight * item["loss"]
                   for weight, item in zip(weights, episodes))
        model_optimizer.zero_grad()
        for name, parameter in named.items():
            if id(parameter) in shared_ids or id(parameter) in dta_ids:
                parameter.grad = self._aggregate(
                    episodes, weights, name).clone()
            else:
                parameter.grad = None
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
        model_optimizer.step()
        self.init_params = copy.deepcopy(net.state_dict())
        return {
            "loss_dta": loss.detach(),
            "mean_task_weight_dta": weights.mean(),
            "effective_tasks_dta": 1.0 / weights.square().sum(),
            "max_task_weight_dta": weights.max(),
        }

    def predict_dta_only(self, net, args, dta_targets, dta_tasks,
                         fast_weights=None, return_outputs=False):
        self.training = False
        base = copy.deepcopy(
            fast_weights if fast_weights is not None else self.init_params)
        loss, labels, predictions = self._evaluate(
            net, list(dta_targets), dta_tasks, "dta", args, base)
        metrics = {
            "dta_loss": loss,
            "dta_mse": float(mean_squared_error(labels, predictions)),
            "dta_ci": float(ci(labels, predictions)),
            "dta_r2": float(r2_score(labels, predictions)),
        }
        metrics.update(regression_correlations(labels, predictions))
        if return_outputs:
            return metrics, {"dta_y": labels,
                             "dta_prediction": predictions}
        return metrics

    def train_step_dti_only(self, net, args, dti_targets, dti_tasks,
                            model_optimizer):
        """DTI-only FOMAML update with uniform target-task weighting."""
        self.training = True
        net.load_state_dict(self.init_params)
        named = dict(net.named_parameters())
        shared_ids = {id(p) for p in net.shared_parameters()}
        dti_ids = {id(p) for p in net.dti_head_parameters()}
        relation_names = [name for name, p in named.items()
                          if id(p) in shared_ids]
        episodes = [self._episode(
            net, target, dti_tasks, "dti", args, relation_names, random)
            for target in dti_targets]
        weights = torch.full(
            (len(episodes),), 1.0 / len(episodes), device=self.device)
        loss = sum(weight * item["loss"]
                   for weight, item in zip(weights, episodes))
        model_optimizer.zero_grad()
        for name, parameter in named.items():
            if id(parameter) in shared_ids or id(parameter) in dti_ids:
                parameter.grad = self._aggregate(
                    episodes, weights, name).clone()
            else:
                parameter.grad = None
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
        model_optimizer.step()
        self.init_params = copy.deepcopy(net.state_dict())
        return {
            "loss_dti": loss.detach(),
            "mean_task_weight_dti": weights.mean(),
            "effective_tasks_dti": 1.0 / weights.square().sum(),
            "max_task_weight_dti": weights.max(),
        }

    def predict_dti_only(self, net, args, dti_targets, dti_tasks,
                         fast_weights=None, return_outputs=False):
        self.training = False
        base = copy.deepcopy(
            fast_weights if fast_weights is not None else self.init_params)
        loss, labels, probabilities = self._evaluate(
            net, list(dti_targets), dti_tasks, "dti", args, base)
        predictions = (probabilities >= 0.5).astype(int)
        metrics = {
            "dti_loss": loss,
            "dti_roc_auc": float(roc_auc_score(labels, probabilities)),
            "dti_pr_auc": float(average_precision_score(
                labels, probabilities)),
            "dti_f1": float(f1_score(labels, predictions)),
        }
        if return_outputs:
            return metrics, {"dti_y": labels,
                             "dti_probability": probabilities}
        return metrics

    def _evaluate(self, net, targets, tasks, kind, args, base):
        losses, labels, outputs = [], [], []
        for target in targets:
            net.load_state_dict(base)
            task = self._sample_episode(tasks[target], kind, random)
            task = self._prepare_batches(task, args)
            adapted = self._adapt(net, task, kind, args, args.update_step_test)
            adapted.eval()
            for data in task["query_batches"]:
                data = data.to(self.device)
                with torch.no_grad():
                    if kind == "dta":
                        standardized = adapted(data)["dta"]
                        y = data.y[:, 0].view(-1, 1).float()
                        target_y = (y - args.affinity_mean) / (args.affinity_std + EPS)
                        loss = nn.functional.mse_loss(standardized, target_y)
                        prediction = standardized * (args.affinity_std + EPS) + args.affinity_mean
                        labels.extend(y.view(-1).cpu().tolist())
                        outputs.extend(prediction.view(-1).cpu().tolist())
                    else:
                        logits = adapted(data)["dti"]
                        y = data.y[:, 0].view(-1, 1).float()
                        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
                        labels.extend(y.view(-1).cpu().int().tolist())
                        outputs.extend(torch.sigmoid(logits).view(-1).cpu().tolist())
                losses.append((loss, int(data.y.size(0))))
        return self._mean(losses), np.asarray(labels), np.asarray(outputs)

    def predict(self, net, args, dta_targets, dta_tasks, dti_targets, dti_tasks,
                fast_weights=None, ct=True, return_outputs=False):
        self.training = False
        base = copy.deepcopy(fast_weights if fast_weights is not None else self.init_params)
        dta_loss, dta_y, dta_pred = self._evaluate(
            net, list(dta_targets), dta_tasks, "dta", args, base)
        dti_loss, dti_y, dti_prob = self._evaluate(
            net, list(dti_targets), dti_tasks, "dti", args, base)
        dti_pred = (dti_prob >= 0.5).astype(int)
        metrics = {
            "joint_loss": self.task_weights.combine(dta_loss, dti_loss),
            "dta_loss": dta_loss, "dti_loss": dti_loss,
            "dta_mse": float(mean_squared_error(dta_y, dta_pred)),
            "dta_ci": float(ci(dta_y, dta_pred)),
            "dta_r2": float(r2_score(dta_y, dta_pred)),
            "dti_roc_auc": float(roc_auc_score(dti_y, dti_prob)),
            "dti_pr_auc": float(average_precision_score(dti_y, dti_prob)),
            "dti_f1": float(f1_score(dti_y, dti_pred)),
            "dti_probability_mean": float(np.mean(dti_prob)),
            "dti_probability_std": float(np.std(dti_prob)),
            "dti_positive_probability_mean": float(np.mean(dti_prob[dti_y == 1])),
            "dti_negative_probability_mean": float(np.mean(dti_prob[dti_y == 0])),
            "weight_dta": self.task_weights.weight_dta.detach(),
            "weight_dti": self.task_weights.weight_dti.detach(),
        }
        metrics.update(regression_correlations(dta_y, dta_pred))
        if return_outputs:
            outputs = {
                "dta_y": dta_y,
                "dta_prediction": dta_pred,
                "dti_y": dti_y,
                "dti_probability": dti_prob,
            }
            return metrics, outputs
        return metrics

    def get_params(self):
        return self.init_params

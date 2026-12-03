"""Configurable-depth two-feature (post-adaptation loss, relative gain) task selector, compatible with Python 3.7 / Torch 1.10."""
import torch
from torch import nn


class TaskSelector(nn.Module):
    def __init__(self, hidden_dim=32, temperature=1.0, depth=2):
        super().__init__()
        if temperature <= 0:
            raise ValueError("selector_temperature must be positive")
        if hidden_dim < 1:
            raise ValueError("selector_hidden_dim must be positive")
        if depth not in (1, 2, 3):
            raise ValueError("selector_depth must be 1, 2 or 3")
        self.temperature = float(temperature)
        self.depth = int(depth)
        layers = [nn.Linear(2, hidden_dim), nn.Tanh()]
        for _ in range(self.depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        self.encoder = nn.Sequential(*layers)
        self.heads = nn.ModuleDict({
            "dta": nn.Linear(hidden_dim, 1),
            "dti": nn.Linear(hidden_dim, 1)})

    @staticmethod
    def standardize_features(features):
        # Features are observations, not a differentiable path into the model.
        values = features.detach()
        return (values - values.mean(0, keepdim=True)) / (
            values.std(0, unbiased=False, keepdim=True) + 1e-8)

    def forward(self, features, kind):
        values = self.standardize_features(features)
        return self.heads[kind](self.encoder(values)).view(-1) / self.temperature

    def sample(self, features, kind, count, generator=None, diagnostics=None):
        """Ordered sampling without replacement, with exact sequence log-prob."""
        logits = self(features, kind)
        if diagnostics is not None:
            diagnostics.update(
                logits=logits.detach(),
                sampling_probability=torch.softmax(logits.detach(), dim=0),
                standardized_features=self.standardize_features(features),
                draw_probability=[])
        if count < 1 or count > logits.numel():
            raise ValueError("Invalid number of selected episodes")
        remaining = torch.arange(logits.numel(), device=logits.device)
        actions, terms, entropies = [], [], []
        for _ in range(count):
            log_probs = torch.log_softmax(logits[remaining], dim=0)
            probs = log_probs.exp()
            local = int(torch.multinomial(
                probs.detach(), 1, generator=generator).item())
            if diagnostics is not None:
                diagnostics["draw_probability"].append(probs[local].detach())
            actions.append(int(remaining[local].item()))
            terms.append(log_probs[local])
            entropies.append(-(probs * log_probs).sum())
            remaining = torch.cat((remaining[:local], remaining[local + 1:]))
        return actions, torch.stack(terms).sum(), torch.stack(entropies).mean()

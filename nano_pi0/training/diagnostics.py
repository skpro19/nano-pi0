"""Optional epoch breakdowns of masked velocity MSE for either data split."""

import torch


TAU_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
COMPONENTS = {"translation": slice(0, 3), "rotation": slice(3, 6), "gripper": slice(6, 7)}
HORIZONS = {f"{start + 1:02}_to_{start + 10}": slice(start, start + 10) for start in range(0, 50, 10)}


def diagnostic_groups(settings):
    """Share enabled bucket names and ordering between accumulation and TensorBoard."""
    groups = {}
    if settings.get("loss_by_tau"):
        groups["tau"] = [f"{a:.1f}_to_{b:.1f}" for a, b in zip(TAU_EDGES, TAU_EDGES[1:])]
    if settings.get("loss_by_action_component"):
        groups["component"] = list(COMPONENTS)
    if settings.get("loss_by_horizon"):
        groups["horizon"] = list(HORIZONS)
    return groups


class EpochDiagnostics:
    """Accumulate sums and valid scalar counts on-device, never batch means."""

    def __init__(self, *, groups, device):
        self.groups = groups
        self.totals = {
            name: torch.zeros((2, len(labels)), device=device, dtype=torch.float64)
            for name, labels in groups.items()
        }
        if "tau" in groups:
            self.edges = torch.tensor(TAU_EDGES[1:-1], dtype=torch.float64, device=device)
        if "component" in groups:
            widths = [part.stop - part.start for part in COMPONENTS.values()]
            self.widths = torch.tensor(widths, device=device)

    @torch.no_grad()
    def update(self, *, squared_errors, tau, is_padded):
        """Reduce [batch, horizon, component] errors over each enabled partition."""
        valid = ~is_padded
        errors = squared_errors.masked_fill(is_padded.unsqueeze(-1), 0)
        width = errors.shape[-1]
        if "tau" in self.totals:
            # A boundary value belongs to the bucket starting at that value.
            buckets = torch.bucketize(tau, self.edges.to(tau), right=True)
            sums = errors.sum(dim=(1, 2))
            counts = valid.sum(dim=1) * width
            totals = self.totals["tau"]
            totals[0].scatter_add_(0, buckets, sums.double())
            totals[1].scatter_add_(0, buckets, counts.double())

        if "component" in self.totals:
            if width != 7:
                raise ValueError("Component diagnostics require 7 action dimensions")
            per_dim = errors.sum(dim=(0, 1))
            sums = torch.stack([per_dim[part].sum() for part in COMPONENTS.values()])
            self.totals["component"][0].add_(sums)
            self.totals["component"][1].add_(valid.sum() * self.widths)

        if "horizon" in self.totals:
            if errors.shape[1] > 50:
                raise ValueError("Horizon diagnostics support up to 50 action steps")
            per_step = errors.sum(dim=(0, 2))
            counts = valid.sum(dim=0) * width
            # Reduce both rows together, including shorter or entirely padded windows.
            rows = torch.stack((per_step.double(), counts.double()))
            windows = [rows[:, window].sum(dim=1) for window in HORIZONS.values()]
            self.totals["horizon"].add_(torch.stack(windows, dim=1))

    def compute(self):
        """Read back epoch means, omitting buckets without valid observations."""
        results = {}
        for group, totals in self.totals.items():
            sums, counts = totals.tolist()
            results[group] = {
                label: total / count
                for label, total, count in zip(self.groups[group], sums, counts, strict=True)
                if count
            }
        return results

"""Censor-aware objective and evaluation, with larger risk meaning earlier death."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import chi2


def survival_nll(logits, bins, censored, alpha=0.0):
    """-log S(y) if censored; -log S(y-1) - log h(y) otherwise."""
    if logits.ndim != 2 or bins.shape != logits.shape[:1] or censored.shape != bins.shape:
        raise ValueError("Expected logits [B,T] and labels [B]")
    if bins.dtype != torch.long or (bins < 0).any() or (bins >= logits.shape[1]).any():
        raise ValueError("Invalid time-bin labels")
    if not ((censored == 0) | (censored == 1)).all():
        raise ValueError("censored must be 0 (event) or 1 (censored)")
    log_survival = F.logsigmoid(-logits).cumsum(-1)
    before = F.pad(log_survival, (1, 0), value=0).gather(1, bins[:, None]).squeeze(1)
    through = log_survival.gather(1, bins[:, None]).squeeze(1)
    event = F.logsigmoid(logits).gather(1, bins[:, None]).squeeze(1)
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    return (-(1 - alpha) * censored * through - (1 - censored) * (before + event)).mean()


def concordance_index(times, censored, risks):
    """Harrell's C; tied risks score 0.5, equal-time event/censor pairs comparable."""
    t, c, r = (np.asarray(x) for x in (times, censored, risks))
    if not (t.shape == c.shape == r.shape) or t.ndim != 1:
        raise ValueError("Metric inputs must be equal-length vectors")
    if not all(np.isfinite(x).all() for x in (t, c, r)):
        raise ValueError("Metric inputs must be finite")
    score = count = 0
    for i in range(len(t)):
        if c[i] != 0:
            continue
        comparable = (t > t[i]) | ((t == t[i]) & (c == 1))
        differences = r[i] - r[comparable]
        score += (differences > 1e-8).sum() + 0.5 * (np.abs(differences) <= 1e-8).sum()
        count += comparable.sum()
    return float(score / count) if count else None


def kaplan_meier(times, censored):
    t, c = np.asarray(times), np.asarray(censored)
    xs, ys, probability = [0.0], [1.0], 1.0
    for time in np.unique(t):
        probability *= 1 - np.sum((t == time) & (c == 0)) / np.sum(t >= time)
        xs.append(float(time))
        ys.append(float(probability))
    return xs, ys


def logrank_test(times, censored, high_risk):
    t, c, group = np.asarray(times), np.asarray(censored), np.asarray(high_risk, dtype=bool)
    difference = variance = 0.0
    for time in np.unique(t[c == 0]):
        at_risk, deaths = t >= time, (t == time) & (c == 0)
        n, n1, d, d1 = at_risk.sum(), (at_risk & group).sum(), deaths.sum(), (deaths & group).sum()
        difference += d1 - d * n1 / n
        if n > 1:
            variance += n1 * (n - n1) * d * (n - d) / (float(n) ** 2 * (n - 1))
    return float(chi2.sf(difference ** 2 / variance, 1)) if variance > 0 else None

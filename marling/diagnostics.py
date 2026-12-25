import numpy as np
from scipy.stats import norm, rankdata


def split_chains(values):
    half = values.shape[1] // 2
    return np.concatenate([values[:, :half], values[:, -half:]], axis=0)


def rank_normalise(values):
    ranks = rankdata(values, method="average").reshape(values.shape)
    return norm.ppf((ranks - 0.375) / (values.size + 0.25))


def basic_rhat(values):
    count = values.shape[1]
    between = count * values.mean(axis=1).var(ddof=1)
    within = values.var(axis=1, ddof=1).mean()
    if within == 0:
        return np.nan
    return float(np.sqrt(((count - 1) / count * within + between / count) / within))


def rhat(values):
    split = split_chains(values)
    folded = np.abs(split - np.median(split))
    return max(basic_rhat(rank_normalise(split)), basic_rhat(rank_normalise(folded)))


def autocovariance(series):
    count = series.size
    size = 2 ** int(np.ceil(np.log2(2 * count)))
    transformed = np.fft.rfft(series - series.mean(), size)
    return np.fft.irfft(transformed * np.conj(transformed), size)[:count] / count


def effective_sample_size(values):
    chains, count = values.shape
    if np.allclose(values, values.flat[0]):
        return float("nan")
    covariance = np.array([autocovariance(chain) for chain in values])
    within = (covariance[:, 0] * count / (count - 1)).mean()
    total = within * (count - 1) / count
    if chains > 1:
        total += values.mean(axis=1).var(ddof=1)
    correlation = 1 - (within - covariance.mean(axis=0) * count / (count - 1)) / total
    correlation[0] = 1.0
    pairs = correlation[: count - count % 2].reshape(-1, 2).sum(axis=1)
    negative = np.flatnonzero(pairs < 0)
    pairs = pairs[: negative[0]] if negative.size else pairs
    pairs = np.minimum.accumulate(pairs)
    time = max(-1 + 2 * pairs.sum(), 1 / np.log10(chains * count))
    return float(chains * count / time)


def bulk_ess(values):
    return effective_sample_size(rank_normalise(split_chains(values)))


def tail_ess(values):
    split = split_chains(values)
    low, high = np.quantile(split, [0.05, 0.95])
    return min(
        effective_sample_size((split <= low).astype(float)),
        effective_sample_size((split <= high).astype(float)),
    )


def mcse_mean(values):
    return float(values.std(ddof=1) / np.sqrt(effective_sample_size(split_chains(values))))


def summarise(values):
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "q025": float(np.quantile(values, 0.025)),
        "median": float(np.median(values)),
        "q975": float(np.quantile(values, 0.975)),
        "rhat": rhat(values),
        "ess_bulk": bulk_ess(values),
        "ess_tail": tail_ess(values),
        "mcse_mean": mcse_mean(values),
    }

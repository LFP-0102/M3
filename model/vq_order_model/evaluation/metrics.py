from __future__ import annotations

import typing as tp

import numpy as np

from .matching_engine import ADD, BUY, SELL, MatchingEngine


def _finite(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)[np.isfinite(values)]


def compare_distributions(real: np.ndarray, generated: np.ndarray) -> dict[str, float]:
    x, y = np.sort(_finite(real)), np.sort(_finite(generated))
    if x.size == 0 or y.size == 0:
        raise ValueError("both distributions must contain finite values")
    grid = np.sort(np.concatenate([x, y]))
    cdf_x = np.searchsorted(x, grid, side="right") / x.size
    cdf_y = np.searchsorted(y, grid, side="right") / y.size
    quantiles = np.linspace(0.0, 1.0, max(x.size, y.size), endpoint=True)
    qx = np.quantile(x, quantiles)
    qy = np.quantile(y, quantiles)
    return {"ks": float(np.max(np.abs(cdf_x - cdf_y))), "wasserstein": float(np.mean(np.abs(qx - qy)))}


def _autocorrelation(values: np.ndarray, lag: int = 1) -> float:
    values = _finite(values)
    if values.size <= lag or np.std(values) == 0:
        return 0.0
    return float(np.corrcoef(values[:-lag], values[lag:])[0, 1])


def stylized_facts(mid_prices: np.ndarray, *, horizon: int = 1) -> dict[str, float]:
    prices = _finite(mid_prices)
    if prices.size <= horizon or np.any(prices <= 0):
        raise ValueError("mid_prices must contain positive finite values")
    returns = np.log(prices[int(horizon):] / prices[:-int(horizon)])
    centered = returns - returns.mean()
    variance = np.mean(centered**2)
    kurtosis = float(np.mean(centered**4) / variance**2) if variance > 0 else 0.0
    return {"kurtosis": kurtosis, "return_autocorrelation": _autocorrelation(returns), "absolute_return_autocorrelation": _autocorrelation(np.abs(returns))}


def evaluate_trajectories(real_mid: np.ndarray, generated_mid: np.ndarray, *, horizons: tp.Iterable[int] = (1, 3, 5)) -> dict[str, tp.Any]:
    report: dict[str, tp.Any] = {}
    for horizon in horizons:
        real_prices, generated_prices = _finite(real_mid), _finite(generated_mid)
        real_returns = np.log(real_prices[int(horizon):] / real_prices[:-int(horizon)])
        generated_returns = np.log(generated_prices[int(horizon):] / generated_prices[:-int(horizon)])
        report[str(horizon)] = {**compare_distributions(real_returns, generated_returns), "real": stylized_facts(real_mid, horizon=int(horizon)), "generated": stylized_facts(generated_mid, horizon=int(horizon))}
    return report


def stress_events(events: np.ndarray, *, side: int, intensity: float) -> np.ndarray:
    array = np.asarray(events, dtype=np.float64).copy()
    if intensity < 0:
        raise ValueError("intensity must be non-negative")
    mask = (np.rint(array[:, 3]).astype(int) == ADD) & (np.rint(array[:, 4]).astype(int) == int(side))
    volumes = np.expm1(array[mask, 1])
    array[mask, 1] = np.log1p(volumes * (1.0 + float(intensity)))
    return array.astype(np.float32)


def twap_impact(engine_factory: tp.Callable[[], MatchingEngine], events: np.ndarray, *, participation_rates: tp.Iterable[float] = (0.001, 0.002, 0.005, 0.01), side: int = BUY) -> dict[str, tp.Any]:
    baseline = engine_factory().replay(events).mid_prices
    baseline_mid = float(baseline[-1])
    impacts: list[float] = []
    rates: list[float] = []
    for rate in participation_rates:
        if rate <= 0:
            raise ValueError("participation rates must be positive")
        intervention = np.zeros((max(1, len(events) // 10), 5), dtype=np.float32)
        intervention[:, 0] = events[0, 0] if len(events) else 0.0
        intervention[:, 1] = np.log1p(float(rate) * 100.0)
        intervention[:, 2] = 1.0
        intervention[:, 3] = ADD
        intervention[:, 4] = side
        combined = np.concatenate([events, intervention], axis=0)
        final_mid = float(engine_factory().replay(combined).mid_prices[-1])
        impacts.append(abs(final_mid - baseline_mid) / max(abs(baseline_mid), 1e-8))
        rates.append(float(rate))
    slope = float(np.polyfit(np.log(rates), np.log(np.maximum(impacts, 1e-12)), 1)[0]) if len(rates) >= 2 else 0.0
    return {"participation_rates": rates, "impacts": impacts, "square_root_slope": slope}

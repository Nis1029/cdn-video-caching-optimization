"""Problem instances: real cities (population, coordinates) + synthetic video catalogue and demand.

Real data: `data/processed/cities.csv` (see `data/SOURCES.md`).
Synthetic, seeded: Zipf video popularity with regional preferences, video sizes, server capacities.
Latency model (an assumption, stated in the paper):

    RTT(a, b) = BASE_MS + 2 * PATH_FACTOR * great_circle_km(a, b) / FIBER_KM_PER_MS
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CITIES_CSV = ROOT / "data" / "processed" / "cities.csv"

BASE_MS = 5.0            # access network + server processing, added to every request
PATH_FACTOR = 1.5        # fiber route length / great-circle distance
FIBER_KM_PER_MS = 200.0  # speed of light in fiber, ~2/3 c
ORIGIN_NAME = "Frankfurt (origin)"
ORIGIN_LATLON = (50.1109, 8.6821)

# Server sites in the order they are opened: the five cities of the brief (spread over the country), then cities
# that cover the east/north, then the remaining cities by population.
SERVER_ORDER = [
    "Istanbul", "Ankara", "Izmir", "Antalya", "Adana",
    "Diyarbakir", "Samsun", "Gaziantep", "Konya", "Van",
    "Bursa", "Sanliurfa", "Kocaeli", "Mersin", "Hatay",
    "Manisa", "Kayseri", "Balikesir", "Tekirdag", "Aydin",
]


def load_cities(path: Path = CITIES_CSV) -> pd.DataFrame:
    """Real city table: city, lat, lon, population, region (sorted by population, descending)."""
    return pd.read_csv(path).sort_values("population", ascending=False, ignore_index=True)


def great_circle_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Haversine distance in km (inputs in degrees, broadcastable)."""
    r_earth = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r_earth * np.arcsin(np.sqrt(a))


def rtt_ms(km) -> np.ndarray:
    """Round-trip latency (ms) for a great-circle distance (km)."""
    return BASE_MS + 2.0 * PATH_FACTOR * np.asarray(km, dtype=float) / FIBER_KM_PER_MS


@dataclass
class Instance:
    """One problem instance. Demand is normalized (sum = 1), so the objective is mean latency per request (ms)."""

    regions: list[str]            # R user regions (cities)
    servers: list[str]            # N edge server sites (cities)
    size: np.ndarray              # (F,) video size, GB
    capacity: np.ndarray          # (N,) disk capacity, GB
    demand: np.ndarray            # (R, F) request share lambda_{r,f}, sums to 1
    d: np.ndarray                 # (R, N) RTT region -> server, ms
    d0: np.ndarray                # (R,) RTT region -> origin, ms
    meta: dict = field(default_factory=dict)

    @property
    def n_videos(self) -> int:
        return len(self.size)

    @property
    def n_servers(self) -> int:
        return len(self.servers)

    @property
    def n_regions(self) -> int:
        return len(self.regions)

    def with_capacity(self, capacity) -> "Instance":
        """Copy with another capacity vector (demand, sizes and latencies are shared, not copied)."""
        return Instance(self.regions, self.servers, self.size, np.asarray(capacity, dtype=float), self.demand,
                        self.d, self.d0, dict(self.meta))

    def with_demand(self, demand) -> "Instance":
        """Copy with another demand matrix (normalized to sum 1)."""
        demand = np.asarray(demand, dtype=float)
        return Instance(self.regions, self.servers, self.size, self.capacity, demand / demand.sum(),
                        self.d, self.d0, dict(self.meta))


def zipf_weights(n: int, alpha: float) -> np.ndarray:
    """p_k proportional to k^-alpha, k = 1..n (normalized)."""
    w = np.arange(1, n + 1, dtype=float) ** (-alpha)
    return w / w.sum()


def regional_popularity(region_of_city: np.ndarray, n_videos: int, alpha: float, regional_share: float,
                        off_region_weight: float, rng: np.random.Generator) -> np.ndarray:
    """(R, F) popularity per region, each row sums to 1.

    Every video gets a global Zipf weight (random rank). A share of videos is *regional*: it keeps its weight in one
    home region and is multiplied by `off_region_weight` everywhere else.
    """
    p = zipf_weights(n_videos, alpha)[rng.permutation(n_videos)]
    regions = np.unique(region_of_city)
    is_regional = rng.random(n_videos) < regional_share
    home = rng.choice(regions, size=n_videos)
    w = np.ones((len(region_of_city), n_videos))
    off = is_regional[None, :] & (region_of_city[:, None] != home[None, :])
    w[off] = off_region_weight
    q = p[None, :] * w
    return q / q.sum(axis=1, keepdims=True)


def generate_instance(n_videos: int = 500, n_servers: int = 5, n_regions: int = 25, alpha: float = 0.8,
                      cap_frac: float = 0.05, regional_share: float = 0.3, off_region_weight: float = 0.1,
                      size_range: tuple[float, float] = (0.5, 4.0), seed: int = 0,
                      cities: pd.DataFrame | None = None) -> Instance:
    """Build an instance on the real cities with synthetic, seeded videos and demand.

    n_regions: the n most populous cities are the user regions. Servers are the first n_servers of SERVER_ORDER
    (they need not be among the regions). cap_frac: each server can store this fraction of the total catalogue size.
    """
    rng = np.random.default_rng(seed)
    cities = load_cities() if cities is None else cities
    reg = cities.iloc[:n_regions]
    by_name = cities.set_index("city")
    srv = by_name.loc[SERVER_ORDER[:n_servers]]

    dist = great_circle_km(reg["lat"].to_numpy()[:, None], reg["lon"].to_numpy()[:, None],
                           srv["lat"].to_numpy()[None, :], srv["lon"].to_numpy()[None, :])
    d = rtt_ms(dist)
    d0 = rtt_ms(great_circle_km(reg["lat"].to_numpy(), reg["lon"].to_numpy(), *ORIGIN_LATLON))

    size = np.round(rng.uniform(*size_range, n_videos), 1)
    capacity = np.full(n_servers, cap_frac * size.sum())

    q = regional_popularity(reg["region"].to_numpy(), n_videos, alpha, regional_share, off_region_weight, rng)
    share = reg["population"].to_numpy(dtype=float)
    demand = share[:, None] / share.sum() * q

    meta = dict(n_videos=n_videos, n_servers=n_servers, n_regions=n_regions, alpha=alpha, cap_frac=cap_frac,
                regional_share=regional_share, off_region_weight=off_region_weight, seed=seed)
    return Instance(reg["city"].tolist(), srv.index.tolist(), size, capacity, demand, d, d0, meta)


def sample_demand(inst: Instance, n_requests: int, rng: np.random.Generator) -> np.ndarray:
    """Empirical demand from a finite request log: multinomial sample of n_requests from the true demand."""
    counts = rng.multinomial(n_requests, inst.demand.ravel()).reshape(inst.demand.shape).astype(float)
    return counts / counts.sum()

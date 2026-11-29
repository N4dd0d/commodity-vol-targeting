import numpy as np
import pandas as pd
import pytest

from voltarget.forecasts import FORECASTERS, HORIZONS


def make_forecasts(n=900, markets=("AA1 Comdty", "BB1 Comdty", "CC1 Comdty"), seed=0, vols=(0.2, 0.3, 0.4)):
    rng = np.random.default_rng(seed)
    out = {}
    for i, (m, v) in enumerate(zip(markets, vols)):
        idx = pd.bdate_range("2000-01-03", periods=n + 5 * i)[5 * i :]
        d = v / np.sqrt(252)
        r = d * rng.standard_normal(n) + 0.0003 * (i - 1)
        f = pd.DataFrame({"r": r}, index=idx)
        for name in FORECASTERS:
            for h in HORIZONS:
                f[f"{name}_{h}"] = d * d * (1.0 + 0.1 * FORECASTERS.index(name))
        f["w_jump"] = 0.0
        out[m] = f
    return out


@pytest.fixture
def fc():
    return make_forecasts()

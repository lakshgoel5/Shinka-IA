import math
from math import comb
import numpy as np
from scipy import stats

print("min two-sided exact MWU p: 3v3", 2 / comb(6, 3), "4v4", 2 / comb(8, 4), "5v5", 2 / comb(10, 5))


def power(d, n, alpha=0.05):
    df = 2 * n - 2
    nc = d * math.sqrt(n / 2)
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    return 1 - stats.nct.cdf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc)


for n in (3, 5, 10):
    print("n", n, [(d, round(power(d, n), 2)) for d in (1, 2, 3, 4)])

for n in (3, 4, 5, 8, 10):
    lo, hi = 0.1, 12
    for _ in range(80):
        mid = (lo + hi) / 2
        if power(mid, n) < 0.8:
            lo = mid
        else:
            hi = mid
    print("n=", n, "d for 80% power =", round(hi, 2))

rng = np.random.default_rng(0)
for K in (5, 10, 50, 100, 500):
    m = rng.standard_normal((20000, K)).max(1).mean()
    print("K", K, "E[max z]", round(m, 2), "sqrt(2 ln K)", round(math.sqrt(2 * math.log(K)), 2))
print("t crit 95% df=2:", round(stats.t.ppf(0.975, 2), 3), " df=4:", round(stats.t.ppf(0.975, 4), 3))
# CI half-width in units of sd for n=3: t*sd/sqrt(n)
print("95% CI half-width / sd for n=3:", round(stats.t.ppf(0.975, 2) / math.sqrt(3), 2))
# prob a 3-seed sample std underestimates sigma by factor 2 or more
# s^2*(n-1)/sigma^2 ~ chi2(2)
print("P(s < 0.5 sigma), n=3:", round(stats.chi2.cdf(0.25 * 2, 2), 3), " P(s > 2 sigma):", round(1 - stats.chi2.cdf(4 * 2, 2), 3))

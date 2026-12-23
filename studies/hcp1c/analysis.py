"""Sampling units are assignments of one texture. Keep point and sampling variances apart."""
import numpy as np
import pandas as pd
from scipy.stats import t

from model import LABELS, S_NAMES, population, rotation
from moments import check, pool
from study import SETTINGS

TRI = np.triu_indices(6)
METRICS = ["C33_GPa", "energy", *S_NAMES, "sd", "between", "within"]


def pack(prefix, matrix):
    return {f"{prefix}_{LABELS[i]}_{LABELS[j]}": matrix[i, j] for i, j in zip(*TRI)}


def distributions(scores):
    """Mean, range and sample SD include identity. MC error uses random draws 1..N-1."""
    a = scores.query("method == 'FE' and load == 'E33' and family == 'ti'")
    rows = []

    def add(group, what, m, K, r):
        for metric in METRICS:
            x = group[metric].to_numpy()
            random = x[1:]
            n = len(random)
            se = random.std(ddof=1)/np.sqrt(n)
            q = t.ppf(.975, n-1)*se
            rows.append(dict(contrast=what, K=K, r=r, m=m, metric=metric, count=len(x),
                             mean=x.mean(), sample_sd=x.std(ddof=1), minimum=x.min(), maximum=x.max(),
                             q05=np.quantile(x, .05), median=np.median(x), q95=np.quantile(x, .95),
                             n_random=n, random_mean=random.mean(), mc_se=se,
                             ci_low=random.mean()-q, ci_high=random.mean()+q))

    for m in (2, 4, 8):
        def group(K, r):
            return a[(a.K == K) & (a.r == r) & (a.m == m)].set_index("perm")[METRICS].sort_index()
        for K, r in SETTINGS:
            x = group(K, r)
            add(x, "level", m, K, r)
            if r == .2:
                add(x-group(K, 1.), "flat_minus_cube", m, K, r)
            if K == 773:
                add(x-group(298, r), "hot_minus_cold", m, K, r)
            if m != 4:
                y = a[(a.K == K) & (a.r == r) & (a.m == 4)].set_index("perm")[METRICS]
                add(x-y.loc[x.index], "mesh_minus_m4", m, K, r)
    return pd.DataFrame(rows)


def positions():
    x, y, z = np.unravel_index(np.arange(64), (4, 4, 4))
    return np.isin(x, [1, 2]) & np.isin(y, [1, 2]) & np.isin(z, [1, 2])


def neighborhoods(sample, reference, errors):
    """Two nested partitions of each orientation over positions and assignments.

    Within a class, decompose IP variance into within-grain, grain-mean
    variation within a realization, and variation of realization means.
    Also condition on interior vs boundary. Each record is one physical grain.
    """
    rows = []
    for (family, K, r), realizations in sample.items():
        hcp = reference[family, K, r, "E33"]["class"]
        grains = population(family == "classes")
        pid, ids, vols, means, raw, cov = map(np.concatenate, zip(*realizations))
        interior = np.tile(positions(), len(realizations))
        expected = len(realizations)*grains[:, 0]*64
        np.testing.assert_array_equal(np.bincount(ids), expected)
        for j, q in enumerate(grains[:, 1:]):
            for region, mask in (("all", ids == j), ("inside", (ids == j) & interior),
                                 ("surface", (ids == j) & ~interior)):
                if not mask.any():
                    continue
                weight = vols[mask]/vols[mask].sum()
                mu, second, within, among = pool(weight, means[mask], raw[mask], cov[mask])
                # Conditional assignment means use occupancy weight in each stratum.
                _, indices = np.unique(pid[mask], return_inverse=True)
                mass = np.bincount(indices, weights=weight)
                parts = np.zeros((len(mass), 6))
                np.add.at(parts, indices, means[mask]*weight[:, None])
                parts /= mass[:, None]
                across = ((parts-mu).T*mass)@(parts-mu)
                local = means[mask]-parts[indices]
                same_run = (local.T*weight)@local
                total = within+among
                check(errors, "nested", within+same_run+across-total, mu@mu)
                check(errors, "pooled_raw", second-np.outer(mu, mu)-total, mu@mu)
                check(errors, "pooled_psd", min(0, np.linalg.eigvalsh(total).min()), mu@mu, 1e-12)
                rows.append(dict(family=family, K=K, r=r, orientation=j+1, region=region,
                                 realizations=len(mass), occurrences=int(mask.sum()),
                                 fraction=grains[j, 0], alignment=abs(rotation(q)[2, 2]),
                                 hcp_mean=hcp["mean"][j, 2], hcp_var=hcp["cov"][j, 2, 2],
                                 **dict(zip(S_NAMES, mu)), **pack("raw", second), **pack("cov", total),
                                 **pack("within_grain", within), **pack("same_run", same_run),
                                 **pack("across", across)))
    return pd.DataFrame(rows)

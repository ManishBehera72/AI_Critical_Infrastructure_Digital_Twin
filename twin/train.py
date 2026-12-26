"""Train the twin's models on a simulated fleet:  python -m twin.train

Labels come from separate training units (seeds 1000-3999). Evaluation uses
seeds from 20000 up, so no evaluated unit is ever seen here.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .asset import COMPONENTS, SENSOR_NAMES
from .physics import N_MOD, NominalModel
from .pipeline import CLASSES, EMA_A, MODEL_DIR, Model, Twin, _median3, fingerprint_terms, fit_damage
from .plant import Plant, run
from .trees import IsolationScorer

COMMISSION_DAYS = 21
NC, NS = len(COMPONENTS), len(SENSOR_NAMES)


def healthy_unit(seed):
    rng = np.random.default_rng(seed)
    p = Plant(seed)
    X, Y = [], []
    nominal = NominalModel()
    for day in range(36):
        if day % 3 == 0:                    # load tests and weather extremes
            p.load_mult = rng.uniform(.4, 1.75)
            p.ambient_offset = rng.uniform(-8, 9)
            p.force_rain = rng.random() < .15
        for rd in run(p, 1):
            x, _ = nominal.step(rd.context)
            if day >= 6:
                X.append(x), Y.append(rd.sensors)
    return np.array(X)[::3], np.array(Y)[::3]


def _commissioned(seed, model, **kw):
    p = Plant(seed)
    return p, Twin(model, use_forest=False, use_classifier=False, **kw).commission(run(p, COMMISSION_DAYS))


def _excite(p, rng):
    p.load_mult, p.ambient_offset = rng.uniform(.75, 1.35), rng.uniform(-4, 6)


def residual_run(args):
    """Residuals, smoothed residuals, context terms and training labels for one unit."""
    seed, comp, model = args
    rng = np.random.default_rng(seed)
    p, tw = _commissioned(seed, model)
    if comp:
        p.degrade(comp, rng.uniform(15, 80))
        if rng.random() < .3:
            p.degrade(rng.choice(COMPONENTS), rng.uniform(30, 90))
    r, e, m, d = [], [], [], []
    ema, buf = np.zeros(NS), []
    for t in range(96 * (90 if comp else 40)):
        if t % (96 * 5) == 0:
            _excite(p, rng)
        rd = p.step()
        x, mod = tw.nominal.step(rd.context)
        z = (x - model.mu) / model.sd
        z[0] = 1
        res = rd.sensors - z @ (model.B + tw.C)
        buf = (buf + [res])[-3:]
        ema = ema + EMA_A * (_median3(buf) - ema)
        if t > 96 and t % 4 == 0:
            r.append(res), e.append(ema.copy()), m.append(mod), d.append(p.d.copy())
        if p.failed:
            break
    return tuple(np.array(a) for a in (r, e, m, d))


def healthy_floor(seed):
    """Highest lower-bound damage the filter reports on a healthy unit: its false-damage floor."""
    rng = np.random.default_rng(seed)
    p, tw = _commissioned(seed, Model())
    out = []
    for t in range(96 * 40):
        if t % (96 * 5) == 0:
            _excite(p, rng)
        tw.step(p.step())
        if t % 8 == 0:
            out.append(tw.damage - 1.64 * tw.damage_sd)
    return np.array(out)


def fit_spread(mod, e):
    """Log-linear variance model (gamma regression by Newton steps), one per sensor."""
    e2 = e ** 2 / (e ** 2).mean(0)
    G = np.zeros((mod.shape[1], e.shape[1]))
    XtX = np.linalg.inv(mod.T @ mod + np.eye(mod.shape[1]) * len(mod) * 1e-3)
    for _ in range(60):
        G += .5 * XtX @ mod.T @ (np.minimum(e2 * np.exp(-mod @ G), 25) - 1)
    return G


def fit_forest(z):
    from sklearn.ensemble import IsolationForest
    return IsolationForest(n_estimators=64, max_samples=256, random_state=0).fit(z)


def save(**arrays):
    np.savez_compressed(MODEL_DIR / "model.npz", **arrays)


def main():
    t0 = time.time()
    MODEL_DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool:
        # 1. Healthy baseline: ridge regression on physics-model features
        fleet = list(pool.map(healthy_unit, range(1000, 1060)))
        X, Y = np.concatenate([f[0] for f in fleet]), np.concatenate([f[1] for f in fleet])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        mu[0], sd[0] = 0, 1
        Z = (X - mu) / sd
        B = np.linalg.solve(Z.T @ Z + np.diag([1e-6] + [len(Z) * 1e-5] * (Z.shape[1] - 1)), Z.T @ Y)
        noise = np.median([np.sqrt(np.mean(np.diff(f[1], n=2, axis=0) ** 2, 0) / 6) for f in fleet], 0)
        a = dict(mu=mu, sd=sd, B=B, noise=noise, sigma=noise, sigma_e=noise, inflation=np.ones(NS),
                 W=np.zeros((2, NC, N_MOD, NS)), G=np.zeros((N_MOD, NS)), healthy_z=np.zeros((300, NS)), damage_floor=np.full(NC, .03),
                 gain_spread=np.full(NS, .15), **IsolationScorer.export(fit_forest(np.zeros((300, NS)))))
        meta = dict(score_thr=1., forest_thr=1., consistency_thr=1e9, commission_ridge=.3)
        (MODEL_DIR / "meta.json").write_text(json.dumps(meta))
        save(**a)
        print(f"baseline fitted on {len(Z)} samples, {time.time()-t0:.0f}s")

        # 2. Residual statistics on held-out healthy units, after commissioning
        H = list(pool.map(residual_run, [(s, None, Model()) for s in range(1100, 1140)]))
        r0, e0 = np.concatenate([h[0] for h in H]), np.concatenate([h[1] for h in H])
        m0 = np.concatenate([h[2] for h in H])
        a["G"] = fit_spread(m0, e0)
        rel = np.exp(.5 * np.clip(m0 @ a["G"], -1.5, 5))
        r0, e0 = r0 / rel, e0 / rel
        a["sigma"] = np.sqrt((r0 ** 2).mean(0))
        a["sigma_e"] = np.sqrt((e0 ** 2).mean(0))
        # correlated errors: how much less a day of samples averages out than white noise would
        daily = np.array([(h[0] / np.exp(.5 * np.clip(h[2] @ a["G"], -1.5, 5)))[:len(h[0]) // 24 * 24].reshape(-1, 24, NS).mean(1) for h in H]).reshape(-1, NS)
        a["inflation"] = np.maximum((daily ** 2).mean(0) * 96 / a["sigma"] ** 2, 1)
        z0 = e0 / a["sigma_e"]
        a["healthy_z"] = z0[np.random.default_rng(0).choice(len(z0), 3000, replace=False)]

        # 3. Fault fingerprints: residual = f(damage, damage², context)
        jobs = [(2000 + i, COMPONENTS[i % NC], Model()) for i in range(100)]
        D = list(pool.map(residual_run, jobs))
        E, M, DD = (np.concatenate([x[i] for x in D]) for i in (1, 2, 3))
        base = .01                              # commissioning absorbs the initial damage
        dd = np.maximum(DD - base, 0)
        F = np.concatenate([(dd[:, :, None] * M[:, None]).reshape(len(dd), -1),
                            (dd[:, :, None] ** 2 * M[:, None]).reshape(len(dd), -1)], 1)
        W = np.linalg.solve(F.T @ F + np.eye(F.shape[1]) * len(F) * 1e-6, F.T @ E)
        a["W"] = W.reshape(2, NC, N_MOD, NS)
        pred = F @ W
        strong = np.abs(pred) > 4 * a["sigma_e"]    # relative error where the effect is clearly visible
        a["gain_spread"] = np.clip([np.sqrt(np.mean((E[k, j] / pred[k, j] - 1) ** 2)) for j, k in enumerate(strong.T)],
                                   .12, .6)
        print("fingerprint R²:", dict(zip(SENSOR_NAMES, np.round(1 - ((E - pred) ** 2).mean(0) / E.var(0), 2).tolist())))

        # 4. Thresholds
        score = np.sqrt((z0 ** 2).mean(1))
        meta["score_thr"] = float(np.quantile(score, .995))
        forest = fit_forest(a["healthy_z"])
        a.update(IsolationScorer.export(forest))
        meta["forest_thr"] = float(np.quantile(-forest.score_samples(z0), .998))
        one = np.ones((1, NS))
        var = lambda mod: (a["sigma_e"] * np.exp(.5 * np.clip(mod @ a["G"], -1.5, 5))) ** 2
        chis = [fit_damage(fingerprint_terms(a["W"], M[i]), E[i], var(M[i]), one, a["gain_spread"])[1][0] for i in range(0, len(E), 11)]
        chi0 = [fit_damage(fingerprint_terms(a["W"], h[2][i]), h[1][i], var(h[2][i]), one, a["gain_spread"])[1][0]
                for h in H for i in range(0, len(h[1]), 11)]
        meta["consistency_thr"] = float(max(np.quantile(chis, .99), np.quantile(chi0, .995)))

        # 5. Diagnosis classifier. Randomly masked sensors teach it to work with gaps.
        import xgboost as xgb
        rng = np.random.default_rng(1)
        rows, labels = [], []
        for h in H:
            rows.append(np.c_[h[1] / np.sqrt(var(h[2])), h[2][:, 1:]][::6]), labels.append(np.zeros(len(rows[-1]), int))
        for x in D:
            top = x[3].argmax(1)
            keep = x[3].max(1) > .08
            rows.append(np.c_[x[1] / np.sqrt(var(x[2])), x[2][:, 1:]][keep][::3]), labels.append(top[keep][::3] + 1)
        Xc, yc = np.concatenate(rows).astype(np.float32), np.concatenate(labels)
        mask = rng.random((len(Xc), NS)) < np.where(rng.random((len(Xc), 1)) < .4, .15, 0)
        Xc[:, :NS][mask] = np.nan
        freq = np.bincount(yc, minlength=len(CLASSES))
        clf = xgb.train(dict(objective="multi:softprob", num_class=len(CLASSES), max_depth=4, eta=.15,
                             subsample=.8, colsample_bytree=.7, seed=0, nthread=4),
                        xgb.DMatrix(Xc, yc, weight=(len(yc) / freq / len(CLASSES))[yc]), 80)
        clf.save_model(MODEL_DIR / "diagnosis.json")

        # 6. How much damage does the filter "see" on healthy units? Alerts must exceed that.
        (MODEL_DIR / "meta.json").write_text(json.dumps(meta))
        save(**a)
        lows = np.concatenate(list(pool.map(healthy_floor, range(1200, 1240))))
        a["damage_floor"] = np.maximum(np.quantile(lows, .998, axis=0), .025)
        meta.update(train_units=dict(baseline=60, healthy=80, degradation=100),
                    train_seeds="1000-1059, 1100-1139, 1200-1239, 2000-2099", classes=CLASSES)
        (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
        save(**a)
    np.set_printoptions(precision=2, suppress=True, linewidth=180)
    print("sigma ", a["sigma"], "\nsig_e ", a["sigma_e"], "\nspread", a["gain_spread"], "\nfloor ", a["damage_floor"], "\n", meta)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

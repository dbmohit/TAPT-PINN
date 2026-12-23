#!/usr/bin/env python3
"""TableS3_all_diagnostics (data only, no figure): for every Supplement configuration,
mean and sample SD (ddof = 1) over seeds, with n, of
  l2, linf, l_min, l_max at T          dm.run_diagnostics(pred_fixed[12:13], h0)
  max|E| over the 13 times and E(T)     mass_per_run.csv (analytic M0), as FigS01 / Fig12
  mean l_f over tau <= 0.95             dm.filament(pred_fixed, h0, t_half_idx=6), 18 of 19 tau
                                        (G: max h0 = 0.956, so 17 of 19)
  largest hand-off jump / range of h0   max over 1.25, 2.5, 3.75 of max|h_end - h_start|
                                        (common.jumps), divided by max h0 - min h0;
                                        not defined for a single network (no hand-off)
Also checks the seed-mean l2 at T against the expected values (3 decimals) and against the
re-prediction tables (1e-10, where the run is in one)."""
import sys
sys.dont_write_bytecode = True
import os
import numpy as np
import pandas as pd
import supp_common as s

c = s.c
NAME = "TableS3_all_diagnostics"
tl = lambda t: f"t{t:g}".replace(".", "p")
ECOL = [f"E_{tl(t)}" for t in c.TIMES]
PER = os.path.join(c.MC, "mass_per_run.csv")

# (configuration key, row, label in words, expected seed-mean l2 at T or None)
CONFS = [("scratch", "G", "From scratch, G", "0.1347"),
         ("scratch", "GC", "From scratch, C", "0.2340"),
         ("scratch", "CS", "From scratch, S", "0.4632"),
         ("tapt", "GC", "TAPT-PINN, G to C", "0.0931"),
         ("tapt", "GS", "TAPT-PINN, G to S", "0.4014"),
         ("tapt", "CS", "TAPT-PINN, C to S", "0.3444"),
         ("mis", "GC", "Misaligned, G to C", "0.2049"),
         ("mis", "CS", "Misaligned, C to S", "0.4446"),
         ("fwo", "GC", "First-window-only, G to C", "0.1942"),
         ("fwo", "GS", "First-window-only, G to S", "0.4761"),
         ("fwo", "CS", "First-window-only, C to S", "0.4694"),
         ("nopc", "GC", "No projection (PCGrad off), G to C", "0.1053"),
         ("nopc", "GS", "No projection (PCGrad off), G to S", "0.4031"),
         ("nopc", "CS", "No projection (PCGrad off), C to S", "0.3412"),
         ("scratch_k1", "G", "Single network, from scratch, G", "0.0460"),
         ("scratch_k1", "GC", "Single network, from scratch, C", "0.2628"),
         ("scratch_k1", "CS", "Single network, from scratch, S", "0.7604"),
         ("tapt_k1", "GC", "Single network, TAPT-PINN, G to C", "0.0713"),
         ("tapt_k1", "GS", "Single network, TAPT-PINN, G to S", "0.4637"),
         ("tapt_k1", "CS", "Single network, TAPT-PINN, C to S", "0.5036"),
         ("none", "CS", "No bound, C to S", "0.3437"),
         ("soft", "CS", "Soft, C to S", "0.3610"),
         ("hard", "CS", "Hard, C to S", "0.2480"),
         ("rm_none", "CS", "From scratch, no bound, S", "0.4643"),
         ("rm_soft", "CS", "From scratch, soft, S", None),
         ("rm_hard", "CS", "From scratch, hard, S", None)]
if s.INCLUDE_CHAIN:
    CONFS.append(("chain", "CS", "Chained (C from G, then S)", None))


def main():
    per = pd.read_csv(PER).set_index("run_id")
    used, out, seeds = [], [], []
    for conf, row, lab, exp in CONFS:
        tc = s.ROW_TC[row]
        h0 = c.h0(tc)
        rng = c.h0_range(tc)
        V = {k: [] for k in ("l2", "linf", "l_min", "l_max", "max_abs_E", "E_T",
                             "mean_lf_tau_le_0.95", "largest_jump_frac_range")}
        I = s.ids(conf, row)
        for rid, f in I:
            p = c.pred(rid, f)
            d = c.dm.run_diagnostics(p[12:13], h0)
            t = c.table_l2(rid, f)
            assert t != t or abs(t - d["l2"]) < 1e-10, rid
            E = per.loc[rid, ECOL].to_numpy(float)
            M0 = s.mass(h0)
            assert np.allclose(E, [s.mass(x) / M0 - 1 for x in p], atol=1e-12, rtol=0), rid
            r = c.dm.filament(p, h0, t_half_idx=c.IDX[2.5])
            tau, lf = np.array(r["tau_vals"]), np.array(r["lf_vals"])
            sel = tau <= 0.95 + 1e-12
            jump = (c.jumps(rid, f, tc).max() / rng) if s.has_end(rid, f) else np.nan
            vals = dict(l2=d["l2"], linf=d["linf"], l_min=d["l_min"], l_max=d["l_max"],
                        max_abs_E=np.abs(E).max(), E_T=E[-1],
                        **{"mean_lf_tau_le_0.95": lf[sel].mean(),
                           "largest_jump_frac_range": jump})
            for k, v in vals.items():
                V[k].append(v)
            seeds.append(dict(configuration=lab, seed=c.seed_of(rid), run_id=rid,
                              n_tau_le_0p95=int(sel.sum()), **vals))
            used.append(dict(figure=NAME, conf=lab, run_id=rid, seed=c.seed_of(rid),
                             file=f"{f}/{rid}/pred_fixed.npy" +
                             (", pred_boundary_end.npy" if s.has_end(rid, f) else "") +
                             f"; {PER}"))
        rec = dict(configuration=lab, n_seeds=len(I),
                   seeds=" ".join(str(c.seed_of(r)) for r, _ in I))
        for k, v in V.items():
            v = np.asarray(v, float)
            if np.isnan(v).all():
                rec[f"{k}_mean"], rec[f"{k}_sd"] = np.nan, np.nan
            else:
                rec[f"{k}_mean"], rec[f"{k}_sd"] = c.mean_sd(v)
        rec["note"] = ("single network: one network over [0, 5], no hand-off"
                       if conf in ("scratch_k1", "tapt_k1") else "")
        out.append(rec)
        if exp is not None:
            c.check(NAME, f"seed-mean l2 at T, {lab}", rec["l2_mean"], exp, "l2")
        else:
            c.CHECKS.append(dict(figure=NAME, item=f"seed-mean l2 at T, {lab}",
                                 plotted=round(rec["l2_mean"], 6), expected="(none given)",
                                 tolerance=np.nan, status="REPORTED", note=""))
    c.write_csv(NAME, pd.DataFrame(out))
    c.write_csv(NAME + "_per_seed", pd.DataFrame(seeds))
    c.finish(NAME, used)


if __name__ == "__main__":
    main()

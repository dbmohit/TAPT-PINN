#!/usr/bin/env python3
"""Fig13_design_checks (former panel (a), PCGrad, is the SI figure FigS_pcgrad):
(a) l2 at T, four windows (K = 4) vs single network (K = 1, noSplit runs, with PCGrad):
    from scratch G, C, S (Stage A vs RA_PT-TC*_noSplit) and the three TAPT-PINN routes
    (RB full vs RB noSplit). K = 1 fields: mass_conservation_v1/repredict_mc (one network
    over [0, 5]).
(b) wall-clock training time (min), same groups, order and runs, from
    S2_verify/V5_wallclock_per_run.csv: wall_min = last "Total training time: X minutes"
    (scratch) or "Complete in X min" (transfer) line of the run's newest log; node_s and
    pbs_jobid = the PBS job whose .o contains the log's first line and the run folder
    (S2_verify/scripts/scan_logs.py:49-58); empty node = no matching PBS log.
Optimiser steps: K = 4 trains each window on N_pde/4 points in batches of N_pde//10
(3 steps per epoch); K = 1 trains on all N_pde points (10 steps per epoch), for the same
number of epochs: From scratch 6000 epochs = 18,000 vs 60,000 steps, TAPT-PINN 5000 epochs
= 15,000 vs 50,000 steps (written above each pair in (b)).
Flagged in (b) (drawn, not dropped; seed dot crossed): A_PT-TC3_seed43 (30.2 min on scai03,
the other Stage A runs on aice011) and A_PT-TC1_seed43/44 (no PBS log, node unknown)."""
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
import common as c

NAME = "Fig13_design_checks"
ROUTES = ["GC", "GS", "CS"]


def l2s(conf, route, tc=None):
    tc = tc or c.TARGET[route]
    ids = c.run_ids(conf, route, "stageA")
    v = [c.l2_T(rid, f, tc) for rid, f in ids]
    for (rid, f), x in zip(ids, v):
        t = c.table_l2(rid, f)
        assert t != t or abs(t - x) < 1e-10, rid
    return v, ids


STEPS = {"scratch": ("18,000", "60,000"), "tapt": ("15,000", "50,000")}
FLAG = {"A_PT-TC3_seed43": "30.2 min on scai03 (other Stage A runs on aice011)",
        "A_PT-TC1_seed43": "no PBS log, node unknown",
        "A_PT-TC1_seed44": "no PBS log, node unknown"}
FIG_H = 3.7                    # in; Fonts v3: 9 pt bold two-line step labels + 2-column legend
KNAMES = ("Four windows", "Single network")


def pair_axes(ax, groups, ylabel, ylim):
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups])
    ax.axvline(2.5, color="0.6", lw=0.6)
    for x, t in ((1.0, "From scratch"), (4.0, "TAPT-PINN")):
        ax.annotate(t, (x, 0), xycoords=ax.get_xaxis_transform(), xytext=(0, -17),
                    textcoords="offset points", ha="center", va="top", fontsize=8)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.9", lw=0.5)


BAR = 0.9                      # bar width as a fraction of the pair spacing w
JIT = 0.08                     # requested seed-dot offsets: -JIT, 0, +JIT of the bar width;
                               # widened in place_dots() to the smallest value that keeps the
                               # three dots one dot diameter apart (else they merge)
DOT_S = 7                      # scatter size (pt^2) of a seed dot
DOTS = []                      # (axes, group, configuration, PathCollection) for the layout check


def draw_pair(ax, gi, fam, j, v, w, tag=""):
    """One bar: mean, sample SD, seed dots (no bar-base marker in this figure)."""
    m, sd = c.mean_sd(v)
    x = gi + (j - 0.5) * w
    c.draw_bar(ax, x, m, w * BAR, fam, hatch=(None, "/////")[j])
    ax.errorbar(x, m, yerr=sd, color="black", lw=0.8, capsize=2, zorder=3)
    xs = x + np.array([-JIT, 0, JIT]) * w * BAR
    sc = ax.scatter(xs, v, s=DOT_S, color="white", edgecolor="black", lw=0.5, zorder=6)
    DOTS.append((ax, tag, KNAMES[j], sc, x, w * BAR))
    return x, m, sd


def place_dots(fig):
    """Seed-dot offsets -k, 0, +k of the bar width: k = JIT unless that puts two dots less
    than one dot diameter apart for equal values; then the smallest such k (rounded up to
    0.01). Same k for every bar."""
    fig.draw_without_rendering()
    pt = fig.dpi / 72
    diam = (np.sqrt(DOT_S) + 0.5) * pt
    bw_px = min(abs(ax.transData.transform((x + bw, 0))[0] - ax.transData.transform((x, 0))[0])
                for ax, _, _, _, x, bw in DOTS)
    k = max(JIT, np.ceil(100 * diam / bw_px) / 100)
    for ax, _, _, sc, x, bw in DOTS:
        o = sc.get_offsets()
        o[:, 0] = x + np.array([-k, 0, k]) * bw
        sc.set_offsets(o)
    return k


def layout_check(fig, axes, step_txt, k_used):
    """Bounding-box check of the saved layout: every pair of text artists (tick labels,
    axis labels, panel tags, group and step labels, legend texts) must not overlap; no text
    of one panel may enter the other panel's axes box; the (b) y-label must clear panel (a)
    by a visible margin; the step labels must clear the (b) tag; the three seed dots of each
    bar must be distinguishable (centre distance >= one dot diameter). Writes
    data/_layout_<NAME>.csv."""
    r = fig._get_renderer()
    fig.draw_without_rendering()
    pt = fig.dpi / 72
    T = []
    for i, ax in enumerate(axes):
        p = "ab"[i]
        T += [(p, f"x tick {t.get_text()}", t) for t in ax.get_xticklabels() if t.get_text()]
        T += [(p, f"y tick {t.get_text()}", t) for t in ax.get_yticklabels()
              if t.get_text() and t.get_visible()]
        T += [(p, "y label", ax.yaxis.label)]
        T += [(p, f"text {t.get_text()!r}", t) for t in ax.texts]
    T += [("legend", f"legend {t.get_text()}", t) for t in fig.legends[0].get_texts()]
    bb = [(p, n, t.get_window_extent(r)) for p, n, t in T]
    # keep only ticks inside the view
    rows = []
    for k1 in range(len(bb)):
        for k2 in range(k1 + 1, len(bb)):
            (p1, n1, b1), (p2, n2, b2) = bb[k1], bb[k2]
            if b1.overlaps(b2):
                rows.append(dict(test="text overlaps text", a=f"{p1}: {n1}", b=f"{p2}: {n2}",
                                 result="FAIL"))
    axb = [ax.get_window_extent(r) for ax in axes]
    for p, n, b in bb:
        if p in "ab":
            other = axb[1 - "ab".index(p)]
            if b.overlaps(other):
                rows.append(dict(test="text enters other panel", a=f"{p}: {n}", b="other axes",
                                 result="FAIL"))
    ylab = axes[1].yaxis.label.get_window_extent(r)
    a_right = max(axb[0].x1, *(t.get_window_extent(r).x1 for t in axes[0].texts))
    gap_mm = (ylab.x0 - a_right) / pt * 25.4 / 72
    rows.append(dict(test="(b) y-label clears panel (a)", a="gap (mm)", b=round(gap_mm, 2),
                     result="PASS" if gap_mm >= 1.5 else "FAIL"))
    tag = [t for t in axes[1].texts if t.get_text() == "(b)"][0].get_window_extent(r)
    g = tag.y0 - max(s_.get_window_extent(r).y1 for s_ in step_txt)
    rows.append(dict(test="step labels clear the (b) tag", a="vertical gap below tag (mm)",
                     b=round(g / pt * 25.4 / 72, 2),
                     result="PASS" if not any(s_.get_window_extent(r).overlaps(tag)
                                              for s_ in step_txt) else "FAIL"))
    diam = (np.sqrt(DOT_S) + 0.5) * pt                 # marker diameter incl. edge, pixels
    worst = None
    for ax, grp, conf, sc, _, _ in DOTS:
        xy = ax.transData.transform(sc.get_offsets())
        d = min(np.hypot(*(xy[a_] - xy[b_])) for a_, b_ in ((0, 1), (0, 2), (1, 2)))
        if worst is None or d < worst[0]:
            worst = (d, grp, conf)
    rows.append(dict(test="seed dots distinguishable (min centre distance / dot diameter)",
                     a=f"{worst[1]}, {worst[2]}".replace("$\\rightarrow$", " to "),
                     b=round(worst[0] / diam, 2),
                     result="PASS" if worst[0] >= diam else "FAIL"))
    rows.append(dict(test="seed-dot offset used (fraction of bar width)", a=f"requested {JIT}",
                     b=k_used, result="WIDENED" if k_used > JIT else "AS REQUESTED"))
    # step labels must not cover bars, error bars or dots of panel (b)
    hit = []
    for s_ in step_txt:
        sb = s_.get_window_extent(r)
        for art in list(axes[1].patches) + list(axes[1].collections) + list(axes[1].lines):
            if art.get_gid() == "skip" or not art.get_visible():
                continue
            if hasattr(art, "get_segments"):           # error-bar LineCollection
                P = np.concatenate(art.get_segments())
                ab = Bbox.from_extents(*axes[1].transData.transform(P).min(0),
                                       *axes[1].transData.transform(P).max(0))
            elif hasattr(art, "get_offsets") and not hasattr(art, "get_width"):  # seed dots
                P = axes[1].transData.transform(art.get_offsets())
                rad = (np.sqrt(DOT_S) + 0.5) * pt / 2
                ab = Bbox.from_extents(*(P.min(0) - rad), *(P.max(0) + rad))
            else:
                ab = art.get_window_extent(r)
            if not np.all(np.isfinite(ab.bounds)):
                raise RuntimeError(f"no finite extent for {art}")
            if ab.width > 0.9 * axb[1].width:       # grid lines, separator, full-width artists
                continue
            if sb.overlaps(ab):
                hit.append(f"{s_.get_text()} / {type(art).__name__}")
    rows.append(dict(test="step labels clear bars, error bars and dots", a="; ".join(hit) or "none",
                     b="", result="FAIL" if hit else "PASS"))
    n_txt = len(bb)
    rows.insert(0, dict(test="text artists checked", a=n_txt, b="",
                        result="PASS" if not any(x["result"] == "FAIL" and "text" in x["test"]
                                                 for x in rows) else "FAIL"))
    pd.DataFrame(rows).to_csv(os.path.join(c.DATA, f"_layout_{NAME}.csv"), index=False)
    for x in rows:
        print(x)


def main():
    used, out = [], []
    v5 = pd.read_csv(c.V5)
    groups = [("G", "scratch_G", "scratch_k1", "GC", 1), ("C", "scratch", "scratch_k1", "GC", 2),
              ("S", "scratch", "scratch_k1", "CS", 3)] + \
             [(c.sx.ROUTE_LABEL[r], "tapt", "tapt_k1", r, None) for r in ROUTES]
    fig, axes = plt.subplots(1, 2, figsize=(c.sx.WIDTH, FIG_H), constrained_layout=True)
    w = 0.38
    res, wall, nodes = {}, {}, {}
    for gi, (lab, c4, c1, route, tc) in enumerate(groups):
        fam = "scratch" if c4.startswith("scratch") else "tapt"
        gname = f"{'From scratch' if fam == 'scratch' else 'TAPT-PINN'} {lab}"
        tops = []
        for j, (cf, kname) in enumerate(zip((c4, c1), KNAMES)):
            if cf == "scratch_k1":
                ids = [(f"RA_PT-TC{tc}_noSplit_seed{s}", c.MCR) for s in c.SEEDS]
                v = [c.l2_T(r, f, tc) for r, f in ids]
            else:
                v, ids = l2s(cf, route, tc)
            rids = [r for r, _ in ids]
            # the runs named in the task for (b)
            pat = {("scratch", 0): rf"A_PT-TC{tc}_seed4[234]",
                   ("scratch", 1): rf"RA_PT-TC{tc}_noSplit_seed4[234]",
                   ("tapt", 0): r"RB_TC\dto\d_full_seed4[234]",
                   ("tapt", 1): r"RB_TC\dto\d_noSplit_seed4[234]"}[(fam, j)]
            assert all(re.fullmatch(pat, r) for r in rids), rids
            W = [v5.loc[v5.run_id == r] for r in rids]
            assert all(len(x) == 1 for x in W), rids
            wm = [float(x.wall_min.iloc[0]) for x in W]
            nd = [x.node_s.iloc[0] if isinstance(x.node_s.iloc[0], str) else "" for x in W]
            jb = ["" if x.pbs_jobid.isna().iloc[0] else str(int(x.pbs_jobid.iloc[0])) for x in W]
            res[(lab, kname)], wall[(lab, kname)] = v, wm
            nodes[(gname, kname)] = set(nd)
            for (r, f), x, t, n_, jb_ in zip(ids, v, wm, nd, jb):
                used.append(dict(figure=NAME, route=route if fam == "tapt" else
                                 f"from scratch {lab}", conf=cf, run_id=r, seed=c.seed_of(r),
                                 file=f"{f}/{r}/pred_fixed.npy; {c.V5}", l2_T=x, wall_min=t,
                                 node=n_ or "no PBS log", pbs_jobid=jb_,
                                 flag=FLAG.get(r, "")))
            m, sd = draw_pair(axes[0], gi, fam, j, v, w, f"(a) {gname}")[1:]
            out.append(dict(panel="a", group=gname, configuration=kname, quantity="l2_T",
                            mean=m, sd_ddof1=sd, **{f"seed{k}": x for k, x in zip(c.SEEDS, v)}))
            x, m, sd = draw_pair(axes[1], gi, fam, j, wm, w, f"(b) {gname}")
            tops.append(m + (sd if sd == sd else 0))
            out.append(dict(panel="b", group=gname, configuration=kname,
                            quantity="wall_min", mean=m, sd_ddof1=sd,
                            **{f"seed{k}": x for k, x in zip(c.SEEDS, wm)},
                            **{f"run_seed{k}": r for k, r in zip(c.SEEDS, rids)},
                            **{f"node_seed{k}": n_ or "no PBS log" for k, n_ in zip(c.SEEDS, nd)},
                            **{f"pbs_jobid_seed{k}": jb_ for k, jb_ in zip(c.SEEDS, jb)},
                            optimiser_steps=STEPS[fam][j].replace(",", ""),
                            flag="; ".join(f"{r}: {FLAG[r]}" for r in rids if r in FLAG)))
    pair_axes(axes[0], groups, r"$\ell_2$ error at $T$", (0, 1.0))
    pair_axes(axes[1], groups, "Wall-clock training time (min)", (0, 100))   # headroom for step labels
    for i, ax in enumerate(axes):
        c.sx.panel_letter(ax, i)
    # one optimiser-step label per group, centred over the group, just below the top of
    # the axes and below the (b) tag (whose bottom edge sets y_top)
    c.sx.bold_all(fig)                  # Fonts v3: final sizes before measuring
    fig.draw_without_rendering()
    r_ = fig._get_renderer()
    tag_bb = [t for t in axes[1].texts if t.get_text() == "(b)"][0].get_window_extent(r_).transformed(axes[1].transAxes.inverted())
    y_top = tag_bb.y0 - 0.015
    step_txt = [axes[1].text(x, y_top, f"{STEPS[fam][0]} vs\n{STEPS[fam][1]} steps",
                             transform=axes[1].get_xaxis_transform(), ha="center", va="top",
                             fontsize=8)
                for x, fam in ((1.0, "scratch"), (4.0, "tapt"))]
    h = [Patch(fc=c.sx.COLOR["scratch"], ec="none"), Patch(fc=c.sx.COLOR["tapt"], ec="none"),
         Patch(fc="0.5", ec="0.5"), Patch(fc="white", ec="0.3", hatch="/////")]
    l = ["From scratch", "TAPT-PINN", "Four windows (filled)", "Single network (hatched)"]
    fig.legend(h, l, loc="outside lower center", ncol=2, framealpha=0.92, fontsize=8)
    fig.get_layout_engine().set(wspace=0.06)
    c.sx.bold_all(fig)
    k_used = place_dots(fig)
    layout_check(fig, axes, step_txt, k_used)
    c.save(fig, NAME)

    E = [("G", "Four windows", "0.135"), ("G", "Single network", "0.046"),
         ("S", "Four windows", "0.463"), ("S", "Single network", "0.760")]
    E += [(c.sx.ROUTE_LABEL[r], k, e) for r, (e4, e1) in
          zip(ROUTES, [("0.093", "0.071"), ("0.401", "0.464"), ("0.344", "0.504")])
          for k, e in (("Four windows", e4), ("Single network", e1))]
    for lab, k, e in E:
        name = lab.replace(r"$\rightarrow$", " to ")
        c.check(NAME, f"l2 {name} {k}", np.mean(res[(lab, k)]), e, "l2")
    EW = {"G": ("20.0", "62.1"), "C": ("21.1", "63.9"), "S": ("24.4", "70.7"),
          "GC": ("16.5", "51.2"), "GS": ("16.4", "51.5"), "CS": ("16.3", "51.7")}
    for key, ev in EW.items():
        lab = c.sx.ROUTE_LABEL.get(key, key) if len(key) == 2 else key
        name = lab.replace(r"$\rightarrow$", " to ")
        for k, e in zip(KNAMES, ev):
            c.check(NAME, f"wall-clock (min) {name} {k}", np.mean(wall[(lab, k)]), e)
    for g in sorted({g for g, _ in nodes}):
        n4, n1 = nodes[(g, KNAMES[0])], nodes[(g, KNAMES[1])]
        out.append(dict(panel="b", group=g, quantity="nodes four windows | single network",
                        configuration=f"{', '.join(sorted(x or 'no PBS log' for x in n4))} | "
                                      f"{', '.join(sorted(n1))}",
                        flag="different nodes" if not (n4 - {""}) & n1 else "SHARED NODE"))
    c.write_csv(NAME, pd.DataFrame(out))
    c.finish(NAME, used)


if __name__ == "__main__":
    main()

# for Optical Engineering: Comparative parametric ray-tracing and optical path difference analysis of polarization-dependent focus splitting in birefringent gradient-index lenses
import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def setup_style(dpi=200):
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })


def effective_index_2d(x, y, n0=1.50, R0=1.0, dn_avg=0.15, kappa=0.05, axis_mode="fixed_x"):
    """
    Compute effective refractive index fields n_s(x,y) and n_p(x,y) for:
      - axis_mode == 'fixed_x': fixed principal axis along x with cos^2(phi) modulation
      - axis_mode == 'radial_azimuthal': local radial/azimuthal principal axes
    """
    r2 = x * x + y * y
    r = np.sqrt(r2)
    norm_r2 = r2 / (R0 * R0)

    if axis_mode == "fixed_x":
        cos2_phi = np.where(r > 1e-12, (x * x) / np.maximum(r2, 1e-24), 0.5)
        mod = 1.0 - 0.5 * kappa * cos2_phi
        n_s = n0 - dn_avg * mod * norm_r2
        n_p = n0 - dn_avg * (2.0 - mod) * norm_r2
    elif axis_mode == "radial_azimuthal":
        n_s = n0 - dn_avg * (1.0 - 0.5 * kappa) * norm_r2
        n_p = n0 - dn_avg * (1.0 + 0.5 * kappa) * norm_r2
    else:
        raise ValueError(f"Unsupported axis_mode: {axis_mode}")

    return n_s, n_p


def grad_n_2d(x, y, n0=1.50, R0=1.0, dn_avg=0.15, kappa=0.05, pol="s", axis_mode="fixed_x"):
    """
    Central-difference transverse gradient (dn/dx, dn/dy) for s or p eigen-polarization.
    """
    eps = 1e-7
    ns_px, np_px = effective_index_2d(x + eps, y, n0, R0, dn_avg, kappa, axis_mode)
    ns_mx, np_mx = effective_index_2d(x - eps, y, n0, R0, dn_avg, kappa, axis_mode)
    ns_py, np_py = effective_index_2d(x, y + eps, n0, R0, dn_avg, kappa, axis_mode)
    ns_my, np_my = effective_index_2d(x, y - eps, n0, R0, dn_avg, kappa, axis_mode)

    if pol == "s":
        dndx = (ns_px - ns_mx) / (2.0 * eps)
        dndy = (ns_py - ns_my) / (2.0 * eps)
    elif pol == "p":
        dndx = (np_px - np_mx) / (2.0 * eps)
        dndy = (np_py - np_my) / (2.0 * eps)
    else:
        raise ValueError("pol must be 's' or 'p'")
    return dndx, dndy


def trace_bundle_rk4(
    n_grid=32,
    r_pupil=0.80,
    L=1.50,
    z_max=1.7211,
    ds=0.010,
    n0=1.50,
    R0=1.0,
    dn_avg=0.15,
    kappa=0.05,
    axis_mode="fixed_x",
    wavelength=1.55,
):
    """
    Trace collimated rays across [-r_pupil, r_pupil]^2 through z in [0, L] (GRIN, n_eff)
    and z in (L, z_max] (free space, n = 1.0) using 4th-order Runge-Kutta (RK4).
    """
    lin = np.linspace(-r_pupil, r_pupil, n_grid)
    xx, yy = np.meshgrid(lin, lin)
    x0 = xx.ravel()
    y0 = yy.ravel()

    def step_pol(pol):
        x = x0.copy()
        y = y0.copy()
        tx = np.zeros_like(x)
        ty = np.zeros_like(y)

        z = 0.0
        opd = np.zeros_like(x)
        xs_hist = [x.copy()]
        zs_hist = [0.0]

        while z < z_max - 1e-12:
            h = min(ds, z_max - z)
            in_lens = (z + 0.5 * h) <= L

            def rhs(px, py, ptx, pty):
                if not in_lens:
                    return ptx, pty, np.zeros_like(px), np.zeros_like(py)
                n_loc, _ = effective_index_2d(px, py, n0, R0, dn_avg, kappa, axis_mode)
                n_loc = np.maximum(n_loc, 1e-6)
                gx, gy = grad_n_2d(px, py, n0, R0, dn_avg, kappa, pol, axis_mode)
                ax = (gx - ptx * (ptx * gx + pty * gy)) / n_loc
                ay = (gy - pty * (ptx * gx + pty * gy)) / n_loc
                return ptx, pty, ax, ay

            k1_x, k1_y, k1_tx, k1_ty = rhs(x, y, tx, ty)
            k2_x, k2_y, k2_tx, k2_ty = rhs(
                x + 0.5 * h * k1_x, y + 0.5 * h * k1_y, tx + 0.5 * h * k1_tx, ty + 0.5 * h * k1_ty
            )
            k3_x, k3_y, k3_tx, k3_ty = rhs(
                x + 0.5 * h * k2_x, y + 0.5 * h * k2_y, tx + 0.5 * h * k2_tx, ty + 0.5 * h * k2_ty
            )
            k4_x, k4_y, k4_tx, k4_ty = rhs(
                x + h * k3_x, y + h * k3_y, tx + h * k3_tx, ty + h * k3_ty
            )

            x_next = x + (h / 6.0) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x)
            y_next = y + (h / 6.0) * (k1_y + 2 * k2_y + 2 * k3_y + k4_y)
            tx_next = tx + (h / 6.0) * (k1_tx + 2 * k2_tx + 2 * k3_tx + k4_tx)
            ty_next = ty + (h / 6.0) * (k1_ty + 2 * k2_ty + 2 * k3_ty + k4_ty)

            t_norm = np.sqrt(
                tx_next**2 + ty_next**2 + np.maximum(1.0 - (tx_next**2 + ty_next**2), 1e-12)
            )
            tx_next /= t_norm
            ty_next /= t_norm

            ds_step = h * np.sqrt(1.0 + 0.5 * (tx**2 + ty**2 + tx_next**2 + ty_next**2))
            if in_lens:
                n_mid, _ = effective_index_2d(
                    0.5 * (x + x_next), 0.5 * (y + y_next), n0, R0, dn_avg, kappa, axis_mode
                )
                opd += n_mid * ds_step
            else:
                opd += 1.0 * ds_step

            x, y, tx, ty = x_next, y_next, tx_next, ty_next
            z += h
            xs_hist.append(x.copy())
            zs_hist.append(z)

        return x, y, opd, np.array(xs_hist), np.array(zs_hist)

    xs, ys, opd_s, xs_hist, zs_hist = step_pol("s")
    xp, yp, opd_p, xp_hist, _ = step_pol("p")

    sep = np.hypot(xs - xp, ys - yp)
    split_val = float(np.max(sep))
    std_val = float(np.std(sep))
    delta_opd = np.abs(opd_s - opd_p)
    opd_rms = float(np.sqrt(np.mean(delta_opd**2)))
    retardance_rad = float(2.0 * np.pi * opd_rms / max(wavelength, 1e-9))

    return {
        "split": split_val,
        "std": std_val,
        "opd_rms": opd_rms,
        "retardance_rad": retardance_rad,
        "xs_hist": xs_hist,
        "xp_hist": xp_hist,
        "zs_hist": zs_hist,
        "x0": x0,
        "y0": y0,
    }


def analytical_paraxial_check(ds_list=(0.020, 0.010, 0.005), n0=1.50, R0=1.0, dn_avg=0.15, L=1.5, x_init=0.40):
    """
    Compare RK4 step sizes against analytical paraxial cosine trajectory in a parabolic GRIN lens:
      x_analytic(z) = x_init * cos(g * z), where g = sqrt(2 * dn_avg / (n0 * R0^2)).
    """
    g = np.sqrt(2.0 * dn_avg / (n0 * R0 * R0))
    rows = []
    for ds in ds_list:
        zs = np.arange(0.0, L + 1e-12, ds)
        x = x_init
        v = 0.0
        x_num = [x]
        for i in range(len(zs) - 1):
            h = zs[i + 1] - zs[i]
            k1_x, k1_v = v, -(g * g) * x
            k2_x, k2_v = v + 0.5 * h * k1_v, -(g * g) * (x + 0.5 * h * k1_x)
            k3_x, k3_v = v + 0.5 * h * k2_v, -(g * g) * (x + 0.5 * h * k2_x)
            k4_x, k4_v = v + h * k3_v, -(g * g) * (x + h * k3_x)
            x = x + (h / 6.0) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x)
            v = v + (h / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
            x_num.append(x)
        x_ref = x_init * np.cos(g * zs)
        rmse = float(np.sqrt(np.mean((np.array(x_num) - x_ref) ** 2)))
        rows.append({"ds": float(ds), "rmse_vs_analytic": rmse})
    return rows


def run_simulation(out_dir="results_oe_reconstructed"):
    """
    Run convergence checks, 2D parameter sweep, aperture scaling, and save CSV/JSON outputs.
    """
    os.makedirs(out_dir, exist_ok=True)
    setup_style(dpi=200)

    # 1. Step-size convergence & analytical verification
    ds_list = [0.020, 0.010, 0.005]
    conv_rows = []
    for ds in ds_list:
        res = trace_bundle_rk4(n_grid=32, r_pupil=0.80, ds=ds, dn_avg=0.15, kappa=0.05, axis_mode="fixed_x")
        conv_rows.append({
            "ds": ds,
            "split": res["split"],
            "std": res["std"],
            "opd_rms": res["opd_rms"],
        })
    conv_df = pd.DataFrame(conv_rows)
    finest_split = conv_df.loc[conv_df["ds"] == min(ds_list), "split"].iloc[0]
    conv_df["rel_diff_vs_finest"] = np.abs(conv_df["split"] - finest_split) / max(finest_split, 1e-30)
    conv_df.to_csv(os.path.join(out_dir, "convergence_comparison.csv"), index=False)

    analytic_df = pd.DataFrame(analytical_paraxial_check(ds_list=ds_list))
    analytic_df.to_csv(os.path.join(out_dir, "analytical_benchmark.csv"), index=False)

    # 2. 2D parameter sweep across both axis modes
    dn_vals = np.linspace(0.05, 0.20, 4)
    kappa_vals = np.linspace(0.00, 0.08, 9)
    sweep_records = []

    for mode in ["fixed_x", "radial_azimuthal"]:
        for dn in dn_vals:
            for kap in kappa_vals:
                out = trace_bundle_rk4(
                    n_grid=28, r_pupil=0.80, ds=0.010, dn_avg=float(dn), kappa=float(kap), axis_mode=mode
                )
                sweep_records.append({
                    "axis_mode": mode,
                    "dn_avg": float(dn),
                    "kappa": float(kap),
                    "split": out["split"],
                    "std": out["std"],
                    "opd_rms": out["opd_rms"],
                    "retardance_rad": out["retardance_rad"],
                })

    sweep_df = pd.DataFrame(sweep_records)
    sweep_df.to_csv(os.path.join(out_dir, "sweep_comparison.csv"), index=False)

    fits_summary = {}
    for mode in ["fixed_x", "radial_azimuthal"]:
        sub = sweep_df[(sweep_df["axis_mode"] == mode) & (sweep_df["kappa"] > 0) & (sweep_df["split"] > 1e-12)].copy()
        X = np.column_stack([np.ones(len(sub)), np.log(sub["dn_avg"]), np.log(sub["kappa"])])
        y = np.log(sub["split"])
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

        slope, intercept = np.polyfit(sub["split"], sub["std"], 1)
        pred_std = slope * sub["split"] + intercept
        ss_res = np.sum((sub["std"] - pred_std) ** 2)
        ss_tot = np.sum((sub["std"] - np.mean(sub["std"])) ** 2)
        r2_std = float(1.0 - ss_res / max(ss_tot, 1e-30))

        fits_summary[mode] = {
            "active_points": int(len(sub)),
            "excluded_zero_points": int((sweep_df["axis_mode"] == mode).sum() - len(sub)),
            "prefactor": float(np.exp(beta[0])),
            "exp_dn": float(beta[1]),
            "exp_kappa": float(beta[2]),
            "std_slope": float(slope),
            "std_intercept": float(intercept),
            "std_r2": r2_std,
        }

    # 3. Pupil radius dependence across both modes
    r_list = [0.20, 0.40, 0.60, 0.80, 1.00]
    ap_rows = []
    for mode in ["fixed_x", "radial_azimuthal"]:
        for rp in r_list:
            out = trace_bundle_rk4(n_grid=32, r_pupil=rp, ds=0.010, dn_avg=0.15, kappa=0.05, axis_mode=mode)
            ap_rows.append({
                "axis_mode": mode,
                "r_pupil": rp,
                "split": out["split"],
                "std": out["std"],
                "opd_rms": out["opd_rms"],
            })
    ap_df = pd.DataFrame(ap_rows)
    ap_df.to_csv(os.path.join(out_dir, "aperture_comparison.csv"), index=False)

    for mode in ["fixed_x", "radial_azimuthal"]:
        sub_ap = ap_df[ap_df["axis_mode"] == mode]
        r_arr = sub_ap["r_pupil"].values
        s_arr = sub_ap["split"].values
        A = np.column_stack([r_arr, r_arr**3])
        coef, _, _, _ = np.linalg.lstsq(A, s_arr, rcond=None)
        fits_summary[mode]["cubic_C"] = float(coef[0])
        fits_summary[mode]["cubic_alpha"] = float(coef[1] / max(coef[0], 1e-15))

    summary_path = os.path.join(out_dir, "reconstruction_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(fits_summary, f, indent=2)

    print("Simulation finished. Summary saved to:", summary_path)


def generate_figures(data_dir="results_oe_reconstructed", fig_dir="figs_replot", dpi=300):
    """
    Generate publication-quality figures from saved simulation CSVs.
    """
    os.makedirs(fig_dir, exist_ok=True)
    setup_style(dpi=dpi)

    conv_path = os.path.join(data_dir, "convergence_comparison.csv")
    analytic_path = os.path.join(data_dir, "analytical_benchmark.csv")
    sweep_df = pd.read_csv(os.path.join(data_dir, "sweep_comparison.csv"))
    ap_df = pd.read_csv(os.path.join(data_dir, "aperture_comparison.csv"))

    # --- Fig. 1: Step-size convergence & analytical benchmark ---
    if os.path.exists(conv_path):
        conv_df = pd.read_csv(conv_path).sort_values("ds", ascending=False)
        ds_vals = conv_df["ds"].values
        rel_err_ds = conv_df["rel_diff_vs_finest"].values
    else:
        ds_vals = np.array([0.020, 0.010, 0.005])
        splits_ds = np.array([
            trace_bundle_rk4(n_grid=32, r_pupil=0.80, ds=float(d), dn_avg=0.15, kappa=0.05, axis_mode="fixed_x")["split"]
            for d in ds_vals
        ])
        rel_err_ds = np.abs(splits_ds - splits_ds[-1]) / max(splits_ds[-1], 1e-30)

    if os.path.exists(analytic_path):
        analytic_df = pd.read_csv(analytic_path).sort_values("ds", ascending=False)
        rmse_analytic = analytic_df["rmse_vs_analytic"].values
    else:
        rmse_analytic = [row["rmse_vs_analytic"] for row in analytical_paraxial_check(ds_list=ds_vals)]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    axes[0].loglog(ds_vals, np.maximum(rel_err_ds, 1e-16), "o-", label="Relative split diff vs. ds=0.005")
    axes[0].set_xlabel("Step size ds")
    axes[0].set_ylabel("Relative difference")
    axes[0].set_title("Step-size stability (fixed_x, dn=0.15, kappa=0.05)")
    axes[0].legend()

    axes[1].loglog(ds_vals, rmse_analytic, "s--", color="tab:orange", label="Trajectory RMSE vs. analytic")
    axes[1].set_xlabel("Step size ds")
    axes[1].set_ylabel("Trajectory RMSE")
    axes[1].set_title("Paraxial analytical benchmark error")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig1_convergence_and_benchmark.png"))
    plt.close()

    # --- Fig. 2 & Fig. 3: Heatmaps for split and opd_rms ---
    for fname, col, cmap_name, cbar_label, title_prefix in [
        ("fig2_mode_heatmaps.png", "split", "viridis", "Max split", "Max split"),
        ("fig3_opd_landscape.png", "opd_rms", "magma", "RMS OPD", "RMS OPD"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))
        for idx, mode in enumerate(["fixed_x", "radial_azimuthal"]):
            sub = sweep_df[sweep_df["axis_mode"] == mode]
            piv = sub.pivot(index="dn_avg", columns="kappa", values=col).sort_index(ascending=False)
            im = axes[idx].imshow(piv.values, aspect="auto", cmap=cmap_name)
            axes[idx].set_xticks(range(len(piv.columns)))
            axes[idx].set_xticklabels([f"{v:.2f}" for v in piv.columns], rotation=35, ha="right")
            axes[idx].set_yticks(range(len(piv.index)))
            axes[idx].set_yticklabels([f"{v:.2f}" for v in piv.index])
            axes[idx].set_xlabel("Relative birefringence kappa")
            axes[idx].set_ylabel("Average index contrast dn_avg")
            axes[idx].set_title(f"{title_prefix} ({mode})")
            plt.colorbar(im, ax=axes[idx], label=cbar_label)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, fname))
        plt.close()

    # --- Fig. 4: std vs split ---
    plt.figure(figsize=(6.6, 4.7))
    for mode, marker in [("fixed_x", "o"), ("radial_azimuthal", "^")]:
        sub = sweep_df[(sweep_df["axis_mode"] == mode) & (sweep_df["kappa"] > 0)]
        slope, _ = np.polyfit(sub["split"], sub["std"], 1)
        plt.loglog(sub["split"], sub["std"], marker, label=f"{mode} (slope={slope:.4f})")
    plt.xlabel("Maximum focus split")
    plt.ylabel("Transverse spread std")
    plt.title("Transverse spread vs. maximum focus split")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig4_std_vs_split_modes.png"))
    plt.close()

    # --- Fig. 5: Aperture scaling ---
    plt.figure(figsize=(6.8, 4.7))
    for mode, fmt in [("fixed_x", "o-"), ("radial_azimuthal", "s--")]:
        sub_ap = ap_df[ap_df["axis_mode"] == mode].sort_values("r_pupil")
        r_arr = sub_ap["r_pupil"].values
        s_arr = sub_ap["split"].values
        A = np.column_stack([r_arr, r_arr**3])
        coef, _, _, _ = np.linalg.lstsq(A, s_arr, rcond=None)
        alpha_est = coef[1] / max(coef[0], 1e-15)
        plt.plot(r_arr, s_arr, fmt, label=f"{mode} (alpha={alpha_est:.4f})")
    plt.xlabel("Entrance pupil half-width R_pupil")
    plt.ylabel("Maximum focus split")
    plt.title("Aperture scaling comparison (dn=0.15, kappa=0.05)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig5_aperture_modes.png"))
    plt.close()

    # --- Fig. 6: Engineering tolerance boundary with shaded feasible zone ---
    threshold_split = 0.020
    plt.figure(figsize=(6.8, 4.7))
    dn_sorted = sorted(sweep_df["dn_avg"].unique())
    curves = {}
    for mode, fmt in [("fixed_x", "o-"), ("radial_azimuthal", "s--")]:
        sub = sweep_df[(sweep_df["axis_mode"] == mode) & (sweep_df["kappa"] > 0)]
        allowed_kappas = []
        for dn_val in dn_sorted:
            grp = sub[np.isclose(sub["dn_avg"], dn_val)].sort_values("kappa")
            valid = grp[grp["split"] <= threshold_split]["kappa"]
            allowed_kappas.append(float(valid.max()) if len(valid) > 0 else 0.0)
        curves[mode] = np.array(allowed_kappas)
        plt.plot(dn_sorted, curves[mode], fmt, label=f"{mode} (split <= {threshold_split:.3f})")

    lower_bound = np.minimum(curves["fixed_x"], curves["radial_azimuthal"])
    plt.fill_between(dn_sorted, 0.0, lower_bound, color="tab:green", alpha=0.12, label="Conservative feasible region")
    plt.xlabel("Average index contrast dn_avg")
    plt.ylabel("Max allowable birefringence ratio kappa")
    plt.title(f"Engineering tolerance boundary (split <= {threshold_split:.3f}, R_pupil=0.80)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig6_tolerance_boundary.png"))
    plt.close()

    print("Figures saved to:", fig_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Parametric RK4 ray tracing and OPD analysis for birefringent GRIN lenses."
    )
    parser.add_argument(
        "--mode",
        choices=["all", "simulate", "plot"],
        default="all",
        help="Run simulation, figure generation, or both (default: all).",
    )
    parser.add_argument(
        "--data-dir",
        default="results_oe_reconstructed",
        help="Directory for simulation CSV/JSON outputs (default: results_oe_reconstructed).",
    )
    parser.add_argument(
        "--fig-dir",
        default="figs_replot",
        help="Directory for output figures (default: figs_replot).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output figure DPI (default: 300).",
    )
    args = parser.parse_args()

    if args.mode in ("all", "simulate"):
        run_simulation(out_dir=args.data_dir)
    if args.mode in ("all", "plot"):
        generate_figures(data_dir=args.data_dir, fig_dir=args.fig_dir, dpi=args.dpi)


if __name__ == "__main__":
    main()

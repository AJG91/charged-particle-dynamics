import numpy as np
import torch as tc
from math_utils import fit_log
import matplotlib.pyplot as plt

def plot_trajectory(t, x, v, fig_path=None, dpi=None, close=True):
    x_num, x_exact = x
    v_num, v_exact = v

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax1, ax2, ax3, ax4 = axes.flatten()

    ax1.plot(t, x_exact[0], c="b", label="x exact", lw=2)
    ax1.scatter(t, x_num[0], c="r", label="x num")
    ax1.plot(t, x_exact[1], c="k", label="y exact", lw=2)
    ax1.scatter(t, x_num[1], c="g", label="y num")
    ax1.set_xlabel(r"$t \; [\mathrm{s}]$", fontsize=14)
    ax1.set_ylabel("Position [m]", fontsize=14)
    ax1.legend(fontsize=14)

    ax2.plot(x_exact[0], x_exact[1], c="k", label="exact", lw=2)
    ax2.scatter(x_num[0], x_num[1], c="m", label="numerical")
    ax2.set_xlabel(r"$x \; [\mathrm{m}]$", fontsize=14)
    ax2.set_ylabel(r"$y \; [\mathrm{m}]$", fontsize=14)
    ax2.legend(fontsize=14)

    ax3.plot(t, v_exact[0], c="b", label=r"$v_x$ exact", lw=2)
    ax3.scatter(t, v_num[0], c="r", label=r"$v_x$ num")
    ax3.plot(t, v_exact[1], c="k", label=r"$v_y$ exact", lw=2)
    ax3.scatter(t, v_num[1], c="g", label=r"$v_y$ num")
    ax3.set_xlabel(r"$t \; [\mathrm{s}]$", fontsize=14)
    ax3.set_ylabel("Velocity [m/s]", fontsize=14)
    ax3.legend(fontsize=14)

    ax4.plot(v_exact[0], v_exact[1], c="k", label="exact", lw=2)
    ax4.scatter(v_num[0], v_num[1], c="m", label="numerical")
    ax4.set_xlabel(r"$v_x \; [\mathrm{m/s}]$", fontsize=14)
    ax4.set_ylabel(r"$v_y \; [\mathrm{m/s}]$", fontsize=14)
    ax4.legend(fontsize=14)

    fig.tight_layout()
    if fig_path:
        if dpi:
            fig.savefig(fig_path + ".png", dpi=dpi)
        else:
            fig.savefig(fig_path + ".pdf", bbox_inches="tight")
    if close:
        plt.close()

def plot_kinematic_errors(t, abs_err_pos, abs_err_vel, fig_path=None, dpi=None, close=True):
    pos_labels = [r"$x$", r"$y$", r"$z$"]
    vel_labels = [r"$v_x$", r"$v_y$", r"$v_z$"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    for i, (abs_err_pos_i, abs_err_vel_i) in enumerate(zip(abs_err_pos, abs_err_vel)):
        ax1.plot(t, abs_err_pos_i, ls="-", lw=2, label=pos_labels[i])
        ax1.set_xlabel(r"$t \; [\mathrm{s}]$", fontsize=14)
        ax1.set_ylabel("Abs. error [m]", fontsize=14)
        ax1.legend(fontsize=14)

        ax2.plot(t, abs_err_vel_i, ls="-", lw=2, label=vel_labels[i])
        ax2.set_xlabel(r"$t \; [\mathrm{s}]$", fontsize=14)
        ax2.set_ylabel("Abs. error [m/s]", fontsize=14)
        ax2.legend(fontsize=14)

    fig.tight_layout()
    if fig_path:
        if dpi:
            fig.savefig(fig_path + ".png", dpi=dpi)
        else:
            fig.savefig(fig_path + ".pdf", bbox_inches="tight")
    if close:
        plt.close()

def plot_energy_errors(t, error, fig_path=None, dpi=None, close=True):
    abs_err, rel_err, res = error

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4))

    ax1.plot(t, abs_err, c="k", ls="-", lw=2)
    ax1.set_xlabel(r"$t \; [\mathrm{s}]$", fontsize=14)
    ax1.set_ylabel("Abs. error", fontsize=14)

    ax2.plot(t, rel_err, c="r", ls="-", lw=2)
    ax2.set_xlabel(r"$t \; [\mathrm{s}]$", fontsize=14)
    ax2.set_ylabel("Rel. error", fontsize=14)

    ax3.plot(t, res, c="r", ls="-", lw=2)
    ax3.set_xlabel(r"$t \; [\mathrm{s}]$", fontsize=14)
    ax3.set_ylabel("Residual", fontsize=14)

    fig.tight_layout()
    if fig_path:
        if dpi:
            fig.savefig(fig_path + ".png", dpi=dpi)
        else:
            fig.savefig(fig_path + ".pdf", bbox_inches="tight")
    if close:
        plt.close()

def plot_convergence(dt, convergence, methods, fig_path=None, dpi=None, close=True):
    fig, ax = plt.subplots(convergence.shape[0], 1, figsize=(8, 12))
    ax = np.atleast_1d(ax)

    for i, (conv_i, (key, _)) in enumerate(zip(convergence, methods.items())):
        p, fit = fit_log(dt, conv_i)

        ax[i].loglog(dt, conv_i, "o", label=f"{key}, p={p:.2f}")
        ax[i].loglog(fit[0], fit[1], "--", label="best-fit line", lw=2)

        ax[i].set_xlabel(r"$\log_{10}(t) \; [\mathrm{s}]$", fontsize=14)
        ax[i].set_ylabel(r"$\log_{10}(x_{\mathrm{num.}} - x_{\mathrm{exact}})$", fontsize=14)
        ax[i].legend(fontsize=14)

    fig.tight_layout()
    if fig_path:
        if dpi:
            fig.savefig(fig_path + ".png", dpi=dpi)
        else:
            fig.savefig(fig_path + ".pdf", bbox_inches="tight")
    if close:
        plt.close()
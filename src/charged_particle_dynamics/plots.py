import matplotlib.pyplot as plt

def plot_trajectory(t, sol, fig_path=None, dpi=400):
    t = t.cpu()
    sol = sol.cpu()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    ax1.plot(t, sol[0], c="r", ls=":", label="x")
    ax1.plot(t, sol[1], c="b", ls="--", label="y")
    ax1.set_xlabel("t [s]", fontsize=14)
    ax1.set_ylabel("position [m]", fontsize=14)
    ax1.legend(fontsize=14)

    ax2.plot(sol[0], sol[1], c="k", ls="-.")
    ax2.set_xlabel("x [m]", fontsize=14)
    ax2.set_ylabel("y [m]", fontsize=14)

    fig.tight_layout()
    if fig_path:
        fig.savefig(fig_path + ".png", dpi=dpi)

def plot_energy(t, ke, error, error_label="Rel. error", fig_path=None, dpi=400):
    t = t.cpu()
    ke = ke.cpu()
    error = error.cpu()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    ax1.plot(t, ke.cpu(), c="k", ls="-")
    ax1.set_xlabel("t [s]", fontsize=14)
    ax1.set_ylabel("KE", fontsize=14)

    ax2.plot(t, error.cpu(), c="r", ls="-")
    ax2.set_xlabel("t [s]", fontsize=14)
    ax2.set_ylabel(error_label, fontsize=14)

    fig.tight_layout()
    if fig_path:
        fig.savefig(fig_path + ".png", dpi=dpi)
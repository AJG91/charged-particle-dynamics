import numpy as np
import torch as tc
from integrators import integrate
from math_utils import compute_errors
from charged_particle_dynamics.plots import *

def simulate_lorentz(y, E, B, dt, methods, cycles, plot=True, fig_path=None, dpi=None, close=True):
    if isinstance(dt, float):
        dt = [dt]

    x0, v0 = y[:3], y[3:]
    
    wc = cyclotron_frequency(tc.norm(B))
    Tc = 2*tc.pi/wc

    x_convergence_error = tc.zeros((len(dt), len(methods)), dtype=y.dtype, device=y.device)
    dt_mesh = tc.zeros(len(dt), dtype=y.dtype, device=y.device)

    for i, dt_i in enumerate(dt):
        N = tc.round(cycles*Tc / dt_i).to(tc.int64)
        t = tc.linspace(0, cycles*Tc, N+1, dtype=y.dtype, device=y.device)
        dt_mesh[i] = (t[1] - t[0]).item()
        print(f"Iteration {i}: N={N.item()}, t.shape={t.shape}")
            
        v_exact = analytical_velocity_only_B(v0, t, wc)
        x_exact = analytical_position_only_B(x0, v0, t, wc)

        for k, (key, value) in enumerate(methods.items()):
            sol = integrate(lorentz_rhs, t, y, E, B, method=value)
            x_num, v_num = sol[:3], sol[3:]
            x = [x_num, x_exact]
            v = [v_num, v_exact]

            abs_err_pos, _, res_err_pos = compute_errors(x_exact, x_num)
            abs_err_vel, _, res_err_vel = compute_errors(v_exact, v_num)
            
            ke0 = kinetic_energy(v0)
            ke = kinetic_energy(v_num)
            ke_error = compute_errors(ke0, ke)

            x_convergence_error[i][k] = tc.max(
                tc.linalg.vector_norm(
                    x_num - x_exact, dim=0
                )
            )
        
            if plot:
                if fig_path:
                    fig_trajectory = f"{fig_path}/trajectory_{key}_dt_{str(dt_i)}"
                    fig_kinematics_err = f"{fig_path}/kinematics_err_{key}_dt_{str(dt_i)}"
                    fig_energy_err = f"{fig_path}/energy_err_{key}_dt_{str(dt_i)}"
                else:
                    fig_trajectory = None
                    fig_kinematics_err = None
                    fig_energy_err = None
                
                plot_trajectory(t, x, v, fig_path=fig_trajectory, dpi=dpi, close=close)
                plot_kinematic_errors(t, res_err_pos, res_err_vel, fig_path=fig_kinematics_err, dpi=dpi, close=close)
                plot_energy_errors(t, ke_error, fig_path=fig_energy_err, dpi=dpi, close=close)

    if plot:
        if fig_path:
            fig_convergence = f"{fig_path}/pos_convergence"
        else:
            fig_convergence = None

        plot_convergence(
            np.asarray(dt_mesh.detach().cpu()), 
            np.swapaxes(x_convergence_error.detach().cpu().numpy(), 0, 1), 
            methods, fig_path=fig_convergence, dpi=dpi, close=close
        )

def lorentz_force(q, v, E, B):
    return q * (E + tc.cross(v, B, dim=-1))

def lorentz_rhs(t, y, E, B, q=1, m=1):
    v = y[3:]

    return tc.cat((
        v,
        (q/m) * (E + tc.cross(v, B, dim=-1))
    ))

def cyclotron_frequency(B_magnitude, q=1, m=1):
    return abs(q) * B_magnitude / m

def cyclotron_period(B_magnitude, q=1, m=1):
    return 2 * tc.pi / cyclotron_frequency(B_magnitude, q, m)

def larmor_radius(v_perp, B_magnitude, q=1, m=1):
    return v_perp / cyclotron_frequency(B_magnitude, q, m)

def kinetic_energy(v, m=1, dim=0):
    return 0.5*m*tc.norm(v, dim=dim)

def analytical_velocity_only_B(v0, t, wc):
    ones = tc.ones_like(t, dtype=t.dtype, device=t.device)
    zeros = tc.zeros_like(t, dtype=t.dtype, device=t.device)
    cosine = tc.cos(wc*t)
    sine = tc.sin(wc*t)

    L = tc.stack((
        tc.stack((cosine, sine, zeros), dim=-1),
        tc.stack((-sine, cosine, zeros), dim=-1),
        tc.stack((zeros, zeros, ones), dim=-1),
    ), dim=-2)

    return tc.swapaxes(L @ v0, -2, -1)

def analytical_position_only_B(x0, v0, t, wc):
    ones = tc.ones_like(t, dtype=t.dtype, device=t.device)
    zeros = tc.zeros_like(t, dtype=t.dtype, device=t.device)
    cosine = tc.cos(wc*t)
    sine = tc.sin(wc*t)

    L = tc.stack((
        tc.stack((sine, (1-cosine), zeros), dim=-1)/wc,
        tc.stack((-(1-cosine), sine, zeros), dim=-1)/wc,
        tc.stack((zeros, zeros, ones), dim=-1)*t[:, None],
    ), dim=-2)

    return tc.swapaxes(L @ v0 + x0, -2, -1)
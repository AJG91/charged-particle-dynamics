import torch as tc
import warnings

def integrate(f, t, y, *args, method=None):
    if method is None:
        warnings.warn(
            "Method not chosen. Defaulted to RK4.", 
            UserWarning, 
            stacklevel=2
        )
        method = rk4_step

    sol = tc.empty((len(t), *y.shape), dtype=y.dtype, device=y.device)
    
    sol[0] = y
    for i in range(len(t) - 1):
        dt = t[i+1] - t[i]
        y = method(f, t[i], y, dt, *args)
        sol[i+1] = y

    return tc.swapaxes(sol, -2, -1)

def euler_step(f, t, y, dt, *args):
    return y + dt * f(t, y, *args)

def heun_step(f, t, y, dt, *args):
    k1 = f(t, y, *args)
    k2 = f(t + dt, y + dt*k1, *args)
    return y + dt/2 * (k1 + k2)

def rk4_step(f, t, y, dt, *args):
    k1 = f(t, y, *args)
    k2 = f(t + dt/2, y + dt*k1/2, *args)
    k3 = f(t + dt/2, y + dt*k2/2, *args)
    k4 = f(t + dt, y + dt*k3, *args)
    return y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
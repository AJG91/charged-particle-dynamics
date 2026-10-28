import torch as tc

def lorentz_force(q, v, E, B):
    return q * (E + tc.cross(v, B, dim=-1))

def lorentz_rhs(x, v, q, m, E, B):
    a = q * (E + tc.cross(v, B, dim=-1)) / m
    return v, a

def cyclotron_frequency(q, m, B_magnitude):
    return abs(q) * B_magnitude / m

def cyclotron_period(q, m, B_magnitude):
    return 2 * tc.pi / cyclotron_frequency(q, m, B_magnitude)

def larmor_radius(v_perp, q, m, B_magnitude):
    return v_perp / cyclotron_frequency(q, m, B_magnitude)
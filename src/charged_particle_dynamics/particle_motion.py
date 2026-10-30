import torch as tc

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
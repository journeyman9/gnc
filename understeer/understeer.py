import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Params
L = 2.525 # [m]
tf = 1.47 # [m]
tr = 1.46 # [m]
tw = 0.5 * (tf + tr)

h = 0.514 # [m]
MR_f = 0.92
MR_r = 1.1

g = 9.81 
'''
kf = 8000 * g # [kg/m] * m/s2
kr = 6000 * g # [kg/m]
kf_arb = 1575 * 180 / np.pi # [N-m/deg] to radians
kr_arb = 977 * 180 / np.pi # [N-m/deg] to radians
'''
kf = 8000 * g # [kg/m] * m/s2
kr = 6000 * g # [kg/m]
kf_arb = 0 * 180 / np.pi # [N-m/deg] to radians
kr_arb = 0 * 180 / np.pi # [N-m/deg] to radians

mf = 719 # [kg]
mr = 595.6 # [kg]
m = mf + mr
Wf = mf * g
Wr = mr * g
#C_alpha = 867 * 180 / np.pi # [N/deg] to radians

# Right turn 
ay = -0.3 * g
vx = 20 # [m/s]
R = vx ** 2 / np.abs(ay)
delta = np.sign(ay) * np.arctan(L / R)
print(f"{delta * 180 / np.pi:.1f} deg steer")

# Yaw rate steady state (ay = psid * vx)
psid = ay / vx
print(f"psid = {psid * 180 / np.pi:.4f} deg/s")

# Side slip typically 2 to 5 degrees
beta = -3 * np.pi / 180 # [rad]
vy = vx * beta

# Lateral Load Transfer
LLT = m * ay * h / tw

# Roll Stiffness Springs
kf_phi_spring = (1/2) * kf * (MR_f ** 2) * (tf ** 2)
kr_phi_spring = (1/2) * kr * (MR_r ** 2) * (tr ** 2)

# Roll Stiffness ARB
kf_phi_arb = (1/2) * kf_arb * (tf ** 2)
kr_phi_arb = (1/2) * kr_arb * (tr ** 2)

# Roll stiffness
kf_phi = kf_phi_spring + kf_phi_arb
kr_phi = kr_phi_spring + kr_phi_arb

# Front and Rear LLT Distribution
Fzf = (kf_phi / (kf_phi + kr_phi)) * LLT
Fzr = (kr_phi / (kf_phi + kr_phi)) * LLT

# Only valid for right turn
Fz_fl = 0.5 * Wf + 0.5 * Fzf
Fz_fr = 0.5 * Wf - 0.5 * Fzf
Fz_rl = 0.5 * Wr + 0.5 * Fzr
Fz_rr = 0.5 * Wr - 0.5 * Fzr

# Pacejka Magic Formula
'''
Fy(alpha) = D * sin(C * atan(B * alpha - E * (B * alpha - atan(B * alpha)))
B = stiffness at the slip angle where slip stiffness is maximum
C = shape of the slip angle curve at slip stiffness maximum
D = slip angle where slip stiffness is maximum
E = curvature at the slip angle where slip stiffness is maximum

C_alpha = Fy / alpha
'''
B = 10
C = 1.3
E = 0.1

n = -0.2
mu_fl = 0.9 * (Fz_fl / (0.5 * Wf)) ** n
mu_fr = 0.9 * (Fz_fr / (0.5 * Wf)) ** n
mu_rl = 0.9 * (Fz_rl / (0.5 * Wr)) ** n
mu_rr = 0.9 * (Fz_rr / (0.5 * Wr)) ** n

D_fl = mu_fl * Fz_fl
D_fr = mu_fr * Fz_fr
D_rl = mu_rl * Fz_rl
D_rr = mu_rr * Fz_rr

a = (mf / m) * L
b = (mr / m) * L

alpha_fl = delta - np.arctan2((vy + a*psid), (vx - psid*tf/2))
alpha_fr = delta - np.arctan2((vy + a*psid), (vx + psid*tf/2))
alpha_rl = -np.arctan2((vy - b*psid), (vx - psid*tr/2))
alpha_rr = -np.arctan2((vy - b*psid), (vx + psid*tr/2))

print(f"alpha_fl = {alpha_fl * 180 / np.pi:.4f} deg")
print(f"alpha_fr = {alpha_fr * 180 / np.pi:.4f} deg")
print(f"alpha_rl = {alpha_rl * 180 / np.pi:.4f} deg")
print(f"alpha_rr = {alpha_rr * 180 / np.pi:.4f} deg")

def pacejka(alpha, B, C, D, E):
    return D * np.sin(C * np.arctan(B * alpha - E * (B * alpha - np.arctan(B * alpha))))

# SAE to ISO
Fy_fl = -1*pacejka(alpha_fl, B, C, D_fl, E)
Fy_fr = -1*pacejka(alpha_fr, B, C, D_fr, E)
Fy_rl = -1*pacejka(alpha_rl, B, C, D_rl, E)
Fy_rr = -1*pacejka(alpha_rr, B, C, D_rr, E)

C_alpha_fl = Fy_fl / alpha_fl
C_alpha_fr = Fy_fr / alpha_fr
C_alpha_rl = Fy_rl / alpha_rl
C_alpha_rr = Fy_rr / alpha_rr

Cf_alpha = np.abs(C_alpha_fl) + np.abs(C_alpha_fr)
Cr_alpha = np.abs(C_alpha_rl) + np.abs(C_alpha_rr)

# Linear Tire Model
'''
n = 0.8
Cf_alpha = C_alpha * ((Fz_fl) / (0.5 * Wf)) ** n + C_alpha * ((Fz_fr) / (0.5 * Wf)) ** n
Cr_alpha = C_alpha * ((Fz_rl) / (0.5 * Wr)) ** n + C_alpha * ((Fz_rr) / (0.5 * Wr)) ** n
'''

# Understeer Gradient
Ku = (Wf / Cf_alpha) - (Wr / Cr_alpha)

## Results
print(f"Wf / Cf_alpha = {Wf:.2f} / {Cf_alpha:.2f}")
print(f"Wr / Cr_alpha = {Wr:.2f} / {Cr_alpha:.2f}")
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
print(f"Ku = {Ku:.4f}")
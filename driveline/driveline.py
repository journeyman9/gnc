import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import control as ct

bm = 0.1 # N-m / rad-s
Jm = 0.25 # kg-m2
k_hs = 21600 # N-m / rad
c_hs = 200 # N-m / rad-s
i = 7.8
bt = 0.1
Jt = 4 # kg-m2

A = np.array(
    [
        [(-bm/Jm), 0, -(k_hs/(Jm*i))],
        [0, -bt/Jt, (k_hs/Jt)],
        [(1/i), -1, 0],
    ]
)

B = np.array([[1/Jm], [0], [0]])
C = np.eye(3)
D = np.zeros((3, 1))

sys = ct.ss(A, B, C, D)

print("A matrix:")
print(np.array2string(sys.A, precision=8, suppress_small=True))
print("B matrix:")
print(np.array2string(sys.B, precision=8, suppress_small=True))

print("Controllable? ", np.linalg.matrix_rank(ct.ctrb(A, B)) == 3)

# Print poles and zeros before pole placement  
poles_before = ct.poles(sys)  
zeros_before = ct.zeros(sys)  
print("Zeros before pole placement:", zeros_before)

# Plot Pole-Zero Map
'''
plt.figure()
ct.pzmap(sys, title='Pole-Zero Map Before Pole Placement')
plt.show()
'''

for p in poles_before:
    wn = np.abs(p)
    # Check if complex
    if np.iscomplex(p):
        zeta = -np.real(p) / wn
    else:
        zeta = 0
    print(f"Pole: {p:.4f}, Natural Frequency (wn): {wn:.4f}, Damping Ratio (zeta): {zeta:.4f}")

PO = 0.1
tr = 0.003
zeta = -np.log(PO) / np.sqrt(np.pi**2 + np.log(PO) ** 2)
wn = 1.8 / tr
print(f"Desired Damping Ratio (zeta): {zeta:.4f}, Desired Natural Frequency (wn): {wn:.4f}")

p1 = -zeta*wn + 1j*wn*np.sqrt(1-zeta**2)
p2 = -zeta*wn - 1j*wn*np.sqrt(1-zeta**2)
p3 = 5 * p1.real

# Pole Placement
K = ct.place(A, B, [p1, p2, p3])
print("K: ", K)

# New A matrix after pole placement
A_cl = A - B @ K

# Create new state space system with new A matrix
sys_cl = ct.ss(A_cl, B, C, D)

# Plot Pole-Zero Map After Pole Placement
'''
plt.figure()
ct.pzmap(sys_cl, title='Pole-Zero Map After Pole Placement')
plt.show()
'''

# step response and robust shape handling
t = np.linspace(0, 0.05, 1000)
t, y = ct.step_response(sys_cl, T=t)

y = np.asarray(y).squeeze()
if y.ndim == 1:
    y = y[np.newaxis__, :]  # make (outputs, timesteps)
if y.shape[0] == len(t):   # (timesteps, outputs) -> transpose
    y = y.T

# now y is (outputs, timesteps)
n_out = y.shape[0]
fig, axs = plt.subplots(n_out, 1, sharex=True, figsize=(6, 3*n_out))
for i, ax in enumerate(np.atleast_1d(axs)):
    ax.plot(t, y[i, :])
    ax.set_ylabel(f'State {i+1}')
    ax.grid(True)
axs[-1].set_xlabel('Time (s)')
plt.tight_layout()

u = (-K @ y) + 1
u = np.asarray(u).squeeze() # shape (N,) or (,) if single sample
u_max = np.max(np.abs(u))
print(f"Max |motor torque| = {u_max:.3f} N-m")

# optional plot
plt.figure()
plt.plot(t, u, label='u(t) = -K x + r')
plt.xlabel('Time (s)')
plt.ylabel('Motor torque (N-m)')
plt.legend()
plt.grid(True)
plt.show()
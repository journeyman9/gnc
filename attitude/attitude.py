import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Orbit in ECI
# ============================================================
mu = 398600.4418  # km^3/s^2
R_earth = 6371.0  # km
altitude = 35786.0  # km
a = R_earth + altitude
n = np.sqrt(mu / a**3)  # rad/s

dt = 1.0
t_final = 6 * 3600
t = np.arange(0.0, t_final + dt, dt)
N = len(t)

# ============================================================
# Spacecraft inertia (principal axes)
# ============================================================
Ix = 120.0
Iy = 100.0
Iz = 80.0

# ============================================================
# Controller gains
# ============================================================
Kp = np.diag([0.05, 0.05, 0.05])
Kd = np.diag([1.5, 1.5, 1.5])

# ============================================================
# Storage
# ============================================================
r_eci = np.zeros((N, 3))
v_eci = np.zeros((N, 3))
C_RI = np.zeros((N, 3, 3))

ref_euler = np.zeros((N, 3))       # [phi_r, theta_r, psi_r]
ref_euler_dot = np.zeros((N, 3))
ref_omega = np.zeros((N, 3))       # desired body rates

x_hist = np.zeros((N, 6))          # [phi, theta, psi, wx, wy, wz]
u_hist = np.zeros((N, 3))
euler_dot_hist = np.zeros((N, 3))
angle_err_hist = np.zeros((N, 3))
omega_err_hist = np.zeros((N, 3))

# Initial body state
x_hist[0, 0:3] = np.deg2rad([2.0, -1.5, 1.0])    # initial Euler angles
x_hist[0, 3:6] = np.deg2rad([0.02, -0.03, 0.01]) # initial body rates

# ============================================================
# Helpers
# ============================================================
def unit(v):
    nrm = np.linalg.norm(v)
    if nrm < 1e-12:
        return v
    return v / nrm

def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def wrap_array(a):
    return np.array([wrap_angle(x) for x in a])

def euler321_to_dcm(phi, theta, psi):
    """
    Returns DCM C_BI mapping inertial -> body
    for 3-2-1 Euler angles.
    """
    cphi, sphi = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cpsi, spsi = np.cos(psi), np.sin(psi)

    C1 = np.array([
        [1, 0, 0],
        [0, cphi, sphi],
        [0, -sphi, cphi]
    ])

    C2 = np.array([
        [cth, 0, -sth],
        [0, 1, 0],
        [sth, 0, cth]
    ])

    C3 = np.array([
        [cpsi, spsi, 0],
        [-spsi, cpsi, 0],
        [0, 0, 1]
    ])

    return C1 @ C2 @ C3

def dcm_to_euler321(C):
    """
    Extract 3-2-1 Euler angles [phi, theta, psi]
    from DCM C mapping inertial -> frame.
    """
    theta = np.arcsin(np.clip(C[2, 0], -1.0, 1.0))
    phi = np.arctan2(-C[2, 1], C[2, 2])
    psi = np.arctan2(-C[1, 0], C[0, 0])
    return np.array([phi, theta, psi])

def euler_rates_to_body_rates(phi, theta, euler_dot):
    """
    Implements the book equation:
    omega = W(phi, theta) * [phi_dot, theta_dot, psi_dot]
    """
    phi_dot, theta_dot, psi_dot = euler_dot

    W = np.array([
        [1.0, 0.0, -np.sin(theta)],
        [0.0, np.cos(phi), np.sin(phi) * np.cos(theta)],
        [0.0, -np.sin(phi), np.cos(phi) * np.cos(theta)]
    ])

    return W @ np.array([phi_dot, theta_dot, psi_dot])

def body_rates_to_euler_rates(phi, theta, omega):
    """
    Inverse kinematics:
    [phi_dot, theta_dot, psi_dot] from [wx, wy, wz]
    """
    wx, wy, wz = omega

    cphi = np.cos(phi)
    sphi = np.sin(phi)
    cth = np.cos(theta)
    tth = np.tan(theta)

    # Avoid divide-by-zero at theta = +/- 90 deg
    if abs(cth) < 1e-6:
        cth = np.sign(cth) * 1e-6 if cth != 0 else 1e-6

    phi_dot = wx + sphi * tth * wy + cphi * tth * wz
    theta_dot = cphi * wy - sphi * wz
    psi_dot = (sphi / cth) * wy + (cphi / cth) * wz

    return np.array([phi_dot, theta_dot, psi_dot])

def spacecraft_dynamics(x, u):
    """
    Nonlinear spacecraft model with Td = 0.
    x = [phi, theta, psi, wx, wy, wz]
    u = [Txc, Tyc, Tzc]
    """
    phi, theta, psi, wx, wy, wz = x
    Txc, Tyc, Tzc = u

    # Kinematics
    euler_dot = body_rates_to_euler_rates(phi, theta, np.array([wx, wy, wz]))
    phi_dot, theta_dot, psi_dot = euler_dot

    # Dynamics
    wx_dot = (Txc - (Iz - Iy) * wy * wz) / Ix
    wy_dot = (Tyc - (Ix - Iz) * wz * wx) / Iy
    wz_dot = (Tzc - (Iy - Ix) * wx * wy) / Iz

    return np.array([phi_dot, theta_dot, psi_dot, wx_dot, wy_dot, wz_dot])

# ============================================================
# Build orbit and desired reference frame
# ============================================================
for k, tk in enumerate(t):
    nu = n * tk

    # Circular equatorial GEO orbit in ECI
    r = np.array([a * np.cos(nu), a * np.sin(nu), 0.0])
    v = np.array([-a * n * np.sin(nu), a * n * np.cos(nu), 0.0])

    r_eci[k] = r
    v_eci[k] = v

    r_hat = unit(r)
    h_hat = unit(np.cross(r, v))

    # Desired GEO nadir-pointing frame
    z_R = -r_hat
    y_R = -h_hat
    x_R = unit(np.cross(y_R, z_R))

    C_RI[k] = np.vstack((x_R, y_R, z_R))

    # Convert desired DCM to desired Euler angles
    ref_euler[k] = dcm_to_euler321(C_RI[k])

# ============================================================
# Desired Euler rates from finite differences
# ============================================================
for k in range(1, N):
    delta = wrap_array(ref_euler[k] - ref_euler[k - 1])
    ref_euler_dot[k] = delta / dt

ref_euler_dot[0] = ref_euler_dot[1]

# Convert desired Euler rates to desired body rates
for k in range(N):
    phi_r, theta_r, psi_r = ref_euler[k]
    ref_omega[k] = euler_rates_to_body_rates(phi_r, theta_r, ref_euler_dot[k])

# ============================================================
# Simulate nonlinear attitude dynamics
# ============================================================
for k in range(N - 1):
    x = x_hist[k]
    phi, theta, psi, wx, wy, wz = x
    omega = np.array([wx, wy, wz])

    # Desired reference
    phi_r, theta_r, psi_r = ref_euler[k]
    omega_r = ref_omega[k]

    # Errors
    e_angle = wrap_array(np.array([phi - phi_r, theta - theta_r, psi - psi_r]))
    e_omega = omega - omega_r

    angle_err_hist[k] = e_angle
    omega_err_hist[k] = e_omega

    # Control torque, Td = 0
    u = -Kp @ e_angle - Kd @ e_omega
    u_hist[k] = u

    # RK4 integration
    k1 = spacecraft_dynamics(x, u)
    k2 = spacecraft_dynamics(x + 0.5 * dt * k1, u)
    k3 = spacecraft_dynamics(x + 0.5 * dt * k2, u)
    k4 = spacecraft_dynamics(x + dt * k3, u)

    x_next = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    # Wrap only Euler angles
    x_next[0:3] = wrap_array(x_next[0:3])
    x_hist[k + 1] = x_next
    euler_dot_hist[k] = body_rates_to_euler_rates(phi, theta, omega)

# final sample
phi, theta, psi, wx, wy, wz = x_hist[-1]
omega = np.array([wx, wy, wz])
e_angle = wrap_array(x_hist[-1, 0:3] - ref_euler[-1])
e_omega = omega - ref_omega[-1]
angle_err_hist[-1] = e_angle
omega_err_hist[-1] = e_omega
u_hist[-1] = -Kp @ e_angle - Kd @ e_omega
euler_dot_hist[-1] = body_rates_to_euler_rates(phi, theta, omega)

# ============================================================
# Plots
# ============================================================
time_hr = t / 3600.0

plt.figure(figsize=(9, 5))
plt.plot(time_hr, np.rad2deg(ref_euler[:, 0]), label='phi_ref')
plt.plot(time_hr, np.rad2deg(ref_euler[:, 1]), label='theta_ref')
plt.plot(time_hr, np.rad2deg(ref_euler[:, 2]), label='psi_ref')
plt.xlabel('Time [hr]')
plt.ylabel('Reference Euler Angles [deg]')
plt.title('Desired GEO Attitude from Orbit')
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.figure(figsize=(9, 5))
plt.plot(time_hr, np.rad2deg(x_hist[:, 0]), label='phi')
plt.plot(time_hr, np.rad2deg(x_hist[:, 1]), label='theta')
plt.plot(time_hr, np.rad2deg(x_hist[:, 2]), label='psi')
plt.xlabel('Time [hr]')
plt.ylabel('Body Euler Angles [deg]')
plt.title('Body Attitude')
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.figure(figsize=(9, 5))
plt.plot(time_hr, u_hist[:, 0], label='Txc')
plt.plot(time_hr, u_hist[:, 1], label='Tyc')
plt.plot(time_hr, u_hist[:, 2], label='Tzc')
plt.xlabel('Time [hr]')
plt.ylabel('Torque [N·m]')
plt.title('Control Torque (Td = 0)')
plt.grid(True)
plt.legend()
plt.tight_layout()

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.plot(r_eci[:, 0], r_eci[:, 1], r_eci[:, 2], label='GEO orbit')
ax.scatter([0], [0], [0], s=100, label='Earth center')
ax.set_xlabel('x ECI [km]')
ax.set_ylabel('y ECI [km]')
ax.set_zlabel('z ECI [km]')
ax.set_title('Circular GEO Orbit in ECI')
ax.legend()
ax.set_box_aspect([1, 1, 0.3])
plt.tight_layout()

fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Attitude error
axs[0].plot(time_hr, np.rad2deg(angle_err_hist[:, 0]), label='phi error')
axs[0].plot(time_hr, np.rad2deg(angle_err_hist[:, 1]), label='theta error')
axs[0].plot(time_hr, np.rad2deg(angle_err_hist[:, 2]), label='psi error')
axs[0].set_ylabel('Angle Error [deg]')
axs[0].set_title('Body Attitude and Rate Tracking Error')
axs[0].grid(True)
axs[0].legend()

# Body-rate error
axs[1].plot(time_hr, np.rad2deg(omega_err_hist[:, 0]), label='wx error')
axs[1].plot(time_hr, np.rad2deg(omega_err_hist[:, 1]), label='wy error')
axs[1].plot(time_hr, np.rad2deg(omega_err_hist[:, 2]), label='wz error')
axs[1].set_xlabel('Time [hr]')
axs[1].set_ylabel('Rate Error [deg/s]')
axs[1].grid(True)
axs[1].legend()

plt.show()
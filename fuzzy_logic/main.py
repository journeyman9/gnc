import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import control as ct
from sugeno import FuzzyLogicSugeno
from mamdani import FuzzyLogicMamdani

"""
time, vx, delta, ax, r_true, r_gyro, omega_fl, omega_fr, omega_rl, omega_rr

IF braking is low AND front/rear/gyro agree, THEN trust all
IF braking is high, THEN trust gyro more and wheel-speed estimates less
IF steering angle is large, THEN reduce trust in front wheel estimate
IF rear estimate disagrees strongly with gyro during acceleration, THEN reduce rear trust
IF front estimate disagrees strongly with gyro during heavy steer, THEN reduce front trust
"""

df = pd.read_csv('vehicle_data.csv')
time = df['time'].values
vx = df['vx'].values
delta = df['delta'].values
ax = df['ax'].values
r_true = df['r_true'].values
omega_fl = df['omega_fl'].values
omega_fr = df['omega_fr'].values
omega_rl = df['omega_rl'].values
omega_rr = df['omega_rr'].values

radius = 0.2159
tf = 1.47
tr = 1.46

r_gyro = df['r_gyro'].values
    
def main():
    stestim = FuzzyLogicMamdani()
    
    r_hat = np.zeros_like(time)
    r_f = np.zeros_like(time)
    r_r = np.zeros_like(time)
    
    for i in range(len(time)):
        r_f[i] = (omega_fr[i] - omega_fl[i]) * radius / (tf * np.cos(delta[i]))
        r_r[i] = (omega_rr[i] - omega_rl[i]) * radius / tr
        r_hat[i] = stestim.estimate(r_gyro[i], r_f[i], r_r[i], ax[i], delta[i])

    fig, axes = plt.subplots(3, 1, sharex=True) 
    axes[0].plot(time, r_true, label="True yaw rate", linewidth=2)
    axes[0].plot(time, r_hat, label="Fuzzy fused estimate", linewidth=2)
    axes[1].plot(time, r_true, label="True yaw rate", linewidth=2)
    axes[1].plot(time, r_gyro, label="Gyro", alpha=0.7)
    axes[1].plot(time, r_f, label="Front wheel-based", alpha=0.7)
    axes[1].plot(time, r_r, label="Rear wheel-based", alpha=0.7)
    axes[2].plot(time, ax, label="accel", alpha=0.7)
    axes[2].set_xlabel("Time [s]")
    axes[0].set_ylabel("Yaw rate [rad/s]")
    axes[0].legend()
    axes[1].set_ylabel("Yaw rate [rad/s]")
    axes[1].legend()
    axes[2].set_ylabel("accel [m/s2]")
    plt.show()
    
if __name__ == "__main__":
    main()
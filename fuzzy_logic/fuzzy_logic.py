import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import control as ct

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
r_f = (omega_fr - omega_fl) * radius / (tf * np.cos(delta))
r_r = (omega_rr - omega_rl) * radius / tr
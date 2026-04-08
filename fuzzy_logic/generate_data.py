import numpy as np
import pandas as pd

def simulate_vehicle_signals(t, tf=1.6, tr=1.6, Rw=0.31):
    # true vehicle speed
    vx = 15.0 + 3.0 * np.sin(0.2 * t)

    # steering
    delta = np.deg2rad(6.0) * np.sin(0.5 * t)

    # true yaw rate
    r_true = 0.25 * np.sin(0.5 * t) + 0.05 * np.sin(1.7 * t)

    # longitudinal acceleration
    ax = 0.8 * np.sin(0.3 * t)

    # gyro with bias + noise
    gyro_bias = 0.03
    r_gyro = r_true + gyro_bias + 0.02 * np.random.randn(len(t))

    # wheel linear speeds from yaw rate
    v_fl = vx - 0.5 * tf * r_true
    v_fr = vx + 0.5 * tf * r_true
    v_rl = vx - 0.5 * tr * r_true
    v_rr = vx + 0.5 * tr * r_true

    # add corruption to front under large steering
    v_fl += 0.15 * np.sin(2.0 * t) * (np.abs(delta) > np.deg2rad(4))
    v_fr -= 0.15 * np.sin(2.0 * t) * (np.abs(delta) > np.deg2rad(4))

    # add corruption to rear under stronger accel/brake
    slip_flag = np.abs(ax) > 0.6
    v_rl += 0.10 * np.sin(1.3 * t) * slip_flag
    v_rr -= 0.10 * np.sin(1.3 * t) * slip_flag

    # convert to angular speeds
    omega_fl = v_fl / Rw
    omega_fr = v_fr / Rw
    omega_rl = v_rl / Rw
    omega_rr = v_rr / Rw

    return vx, delta, ax, r_true, r_gyro, omega_fl, omega_fr, omega_rl, omega_rr

if __name__ == "__main__":
    t = np.linspace(0, 100, 1000)
    data = simulate_vehicle_signals(t)

    df = pd.DataFrame({
        'time': t,
        'vx': data[0],
        'delta': data[1],
        'ax': data[2],
        'r_true': data[3],
        'r_gyro': data[4],
        'omega_fl': data[5],
        'omega_fr': data[6],
        'omega_rl': data[7],
        'omega_rr': data[8]
    })

    df.to_csv('vehicle_data.csv', index=False)
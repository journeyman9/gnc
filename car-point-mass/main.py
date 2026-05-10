import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

v1 = 70 * 1000 / 3600 # m/s
v2 = 0
mu = 0.8
g = 9.81
dt = 0.01
t_final = 100.0
t = np.linspace(0.0, t_final, int(t_final / dt) + 1)
x_hist = np.zeros((len(t), 3))

"""
def main():
    time_to_stop = v1 / (mu * g)
    print(f"Time to stop: {time_to_stop:.2f} seconds")
    return time_to_stop
"""

m = 1200 # kg
rho = 1.225 # kg/m3
A = 0.85 * 1.695 * 1.285 # m2
Cd = 0.25

def eom(x, u):
    xd = np.zeros_like(x)
    xd[0] = - ( 1 / m) * 0.5 * rho * A * Cd * x[0] ** 2 - mu * g # acceleration
    #xd[0] = - mu * g
    return xd

def main() -> float:
    i = 0
    done = False
    x = np.array([v1])
    while not done:
        u = 0
        xd = eom(x, u)
        x += xd * dt
        x_hist[i, :] = [t[i], x[0], xd[0]]
        
        if i >= len(t) - 1:
            done = True
            
        if x[0] <= 0:
            time_to_stop = t[i]
            print(f"Time to stop: {time_to_stop:.2f} seconds")
            break

        i += 1
        
    df = pd.DataFrame(x_hist, columns=['time', 'velocity', 'acceleration'])
    
    df = df[(df['velocity'] > 0) | (df['time'] == time_to_stop)]
    print(df)
    
    # Plot x, xd, xdd, xdd
    df["x"] = np.cumsum(df["velocity"] * dt)
    df["jerk"] = np.gradient(df["acceleration"], dt)
    fig, axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True)

    # Position
    axs[0].plot(df["time"], df["x"])
    axs[0].set_ylabel("x [m]")
    axs[0].set_title("Position")

    # Velocity
    axs[1].plot(df["time"], df["velocity"])
    axs[1].set_ylabel("xd [m/s]")
    axs[1].set_title("Velocity")

    # Acceleration
    axs[2].plot(df["time"], df["acceleration"])
    axs[2].set_ylabel("xdd [m/s²]")
    axs[2].set_title("Acceleration")

    # Jerk
    axs[3].plot(df["time"], df["jerk"])
    axs[3].set_ylabel("jerk [m/s³]")
    axs[3].set_xlabel("Time [s]")
    axs[3].set_title("Jerk")

    plt.tight_layout()
    plt.show()
    
    # --- Velocity @ 100 Hz (already at dt = 0.01) ---
    df_vel = df[["time", "velocity"]].copy()

    # --- Acceleration @ 10 Hz ---
    # 10 Hz → every 0.1 s → every 10 samples (since dt = 0.01)
    df_acc = df[["time", "acceleration"]].iloc[::10].copy()

    # --- Export to CSV ---
    df_vel.to_csv("velocity_100hz.csv", index=False)
    df_acc.to_csv("acceleration_10hz.csv", index=False)

    print("Exported velocity_100hz.csv and acceleration_10hz.csv")
    
    return time_to_stop
    

if __name__ == "__main__":
    time_to_stop = main() 
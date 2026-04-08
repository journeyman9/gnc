import numpy as np
import matplotlib.pyplot as plt

m = 3 # [kg]
k = 2 # [N/m]
c = 0.1 # [N-s/m]
F = 4
dt = 1
t_final = 100.0
t = np.linspace(0.0, t_final, int(t_final / dt) + 1)
x_hist = np.zeros((len(t), 2)) # [x, xdot]

def eom(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    xd = np.zeros(2)
    xd[0] = x[1]
    xd[1] = (-k / m) * x[0] - (c / m) * x[1] + (1 / m) * u
    return xd

def ss_eom(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    A = np.array([[0, 1], [-k / m, -c / m]])
    B = np.array([[0], [1 / m]])
    xd = A @ x + B * u
    return xd.flatten()

def main():
    
    i = 0
    done = False
    x = np.array([0.0, 0.0]) # [x, xdot]
    while not done:
        x_r = 0
        u = F
        
        xd = eom(x, u)
        x += xd * dt
        
        x_hist[i, :] = x
        
        if i >= len(t) - 1:
            done = True
        
        i += 1
        
    print(x_hist)
    print("Simulation finished!")

if __name__ == "__main__":
    main()
        
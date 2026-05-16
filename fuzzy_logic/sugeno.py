import numpy as np

class FuzzyLogicSugeno:
    def __init__(self):
        '''
        Seguno
        '''

    def triangular(self, x, a, b, c):
        if x < a or x >= c:
            return 0.0
        elif x == b:
            return 1.0
        elif x < b:
            return (x - a) / (b - a)
        else:
            return (c - x) / (c - b)
        

    def trapezoidal(self, x, a, b, c, d):
        if x < a or x >= d:
            return 0.0
        elif b < x <= c:
            return 1.0
        elif a < x < b:
            return (x - a) / (b - a)
        else:
            return (d - x) / (d - c)
        
    def memberships(self, ax_abs, delta_abs, err_f, err_r):
        mu = {}
        mu["brake_low"] = self.trapezoidal(ax_abs, 0.0, 0.0, 0.5, 1.5)
        mu["brake_high"] = self.trapezoidal(ax_abs, 1.0, 2.5, 8.0, 8.0)
        
        mu["steer_small"] = self.trapezoidal(delta_abs, 0.0, 0.0, np.deg2rad(2), np.deg2rad(6))
        mu["steer_large"] = self.trapezoidal(delta_abs, np.deg2rad(4), np.deg2rad(10), np.deg2rad(35), np.deg2rad(35))
        
        mu["err_f_small"] = self.trapezoidal(err_f, 0.0, 0.0, 0.03, 10.0)
        mu["err_f_large"] = self.trapezoidal(err_f, 0.05, 0.15, 1.0, 1.0)
        
        mu["err_r_small"] = self.trapezoidal(err_r, 0.0, 0.0, 0.03, 10.0)
        mu["err_r_large"] = self.trapezoidal(err_r, 0.05, 0.15, 1.0, 1.0)
        return mu

    def estimate(self, r_gyro, r_f, r_r, ax, delta):
        mu = self.memberships(abs(ax), abs(delta), abs(r_f - r_gyro), abs(r_r - r_gyro))
        
        # initialize weights
        wg = 0.0
        wf = 0.0
        wr = 0.0
        
        # Rule 1:
        # IF braking is low AND front agrees AND rear agrees THEN trust all
        a1 = min(mu["brake_low"], mu["err_f_small"], mu["err_r_small"])
        wg += 0.5 * a1
        wf += 0.25 * a1
        wr += 0.25 * a1
        
        # Rule 2:
        # IF braking is high THEN trust gyro more
        a2 = mu["brake_high"]
        wg += 1.0 * a2
        wf += 0.2 * a2
        wr += 0.2 * a2
        
        # Rule 3:
        # IF steering is large THEN reduce trust in front estimate
        a3 = mu["steer_large"]
        wg += 0.5 * a3
        wf += 0.1 * a3
        wr += 0.6 * a3
        
        # Rule 4:
        # IF front disagrees strongly with gyro THEN reduce front trust
        a4 = mu["err_f_large"]
        wg += 0.7 * a4
        wf += 0.05 * a4
        wr += 0.4 * a4
        
        # Rule 5:
        # IF rear disagrees strongly with gyro THEN reduce rear trust
        a5 = mu["err_r_large"]
        wg += 0.7 * a5
        wf += 0.4 * a5
        wr += 0.05 * a5
        
        # Rule 6:
        # IF steering is small AND braking is low, rear and front can both help
        a6 = min(mu["steer_small"], mu["brake_low"])
        wg += 0.3 * a6
        wf += 0.35 * a6
        wr += 0.35 * a6
        
        wsum = wg + wf + wr
        if wsum < 1e-9:
            r_hat = r_gyro
        else:
            r_hat = (wg * r_gyro + wf * r_f + wr * r_r) / wsum
        return r_hat   
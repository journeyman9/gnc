import numpy as np

class FuzzyLogicMamdani:
    def __init__(self):
        '''
        Mamdani
        '''
        # Output universe
        self.trust_x = np.linspace(0, 1, 1000)
        
        # Output membership functions
        self.trust_low = self.trapezoidal(
            self.trust_x, 0, 0, 0.2, 0.5
        )

        self.trust_medium = self.triangular(
            self.trust_x, 0.2, 0.5, 0.8
        )

        self.trust_high = self.trapezoidal(
            self.trust_x, 0.5, 0.8, 1.0, 1.0
        )
        
    def triangular(self, x, a, b, c):
        return np.maximum(
            np.minimum((x - a) / (b - a), (c - x) / (c - b)),
            0.0
        )

    def trapezoidal(self, x, a, b, c, d):
        left = (x - a) / (b - a) if b != a else np.ones_like(x)
        right = (d - x) / (d - c) if d != c else np.ones_like(x)

        return np.maximum(
            np.minimum(np.minimum(left, 1.0), right),
            0.0
        )
       
    def fuzzify_inputs(self, ax_abs, delta_abs, err_f, err_r):
        mu = {}

        # braking
        mu["brake_low"] = self.trapezoidal(
            np.array([ax_abs]), 0, 0, 0.5, 1.5
        )[0]

        mu["brake_high"] = self.trapezoidal(
            np.array([ax_abs]), 1.0, 2.5, 8.0, 8.0
        )[0]
        
        # Steering
        mu["steer_small"] = self.trapezoidal(
            np.array([delta_abs]), 0.0, 0.0, np.deg2rad(2), np.deg2rad(6)
        )
        mu["steer_large"] = self.trapezoidal(
            np.array([delta_abs]), np.deg2rad(4), np.deg2rad(10), np.deg2rad(35), np.deg2rad(35)
        )
        
        # front disagreement
        mu["err_f_small"] = self.trapezoidal(
            np.array([err_f]), 0, 0, 0.03, 10.0
        )[0]

        mu["err_f_large"] = self.trapezoidal(
            np.array([err_f]), 0.05, 0.15, 1.0, 1.0
        )[0]

        # rear disagreement
        mu["err_r_small"] = self.trapezoidal(
            np.array([err_r]), 0, 0, 0.03, 10.0
        )[0]

        mu["err_r_large"] = self.trapezoidal(
            np.array([err_r]), 0.05, 0.15, 1.0, 1.0
        )[0]

        return mu
    
    def defuzzify(self, aggregated):
        denominator = np.sum(aggregated)

        if denominator < 1e-9:
            return 0.0

        return np.sum(self.trust_x * aggregated) / denominator

    
    def infer(self, ax_abs, delta_abs, err_f, err_r):
        mu = self.fuzzify_inputs(ax_abs, delta_abs, err_f, err_r)

        # ====================================================
        # Rule evaluation
        # ====================================================

        # Rule 1:
        # IF braking is low AND front agrees AND rear agrees THEN trust all
        alpha1 = min(mu["brake_low"], mu["err_f_small"], mu["err_r_small"])
        
        # Rule 2:
        # IF braking is high THEN trust gyro more
        alpha2 = mu["brake_high"]
        
        # Rule 3:
        # IF steering is large THEN reduce trust in front estimate
        alpha3 = mu["steer_large"]
        
        # Rule 4:
        # IF front disagrees strongly with gyro THEN reduce front trust
        alpha4 = mu["err_f_large"]
        
        # Rule 5:
        # IF rear disagrees strongly with gyro THEN reduce rear trust
        alpha5 = mu["err_r_large"]
        
        # Rule 6:
        # IF steering is small AND braking is low, rear and front can both help
        alpha6 = min(mu["steer_small"], mu["brake_low"])

        # ====================================================
        # Implication (clip output sets) and Aggregation
        # ====================================================
        
        trust_g = np.zeros_like(self.trust_x)
        trust_f = np.zeros_like(self.trust_x)
        trust_r = np.zeros_like(self.trust_x)

        # Rule 1
        trust_g = np.maximum(trust_g, np.minimum(alpha1, self.trust_medium))
        trust_f = np.maximum(trust_f, np.minimum(alpha1, self.trust_medium))
        trust_r = np.maximum(trust_r, np.minimum(alpha1, self.trust_medium))

        # Rule 2
        trust_g = np.maximum(trust_g, np.minimum(alpha2, self.trust_high))
        trust_f = np.maximum(trust_f, np.minimum(alpha2, self.trust_low))
        trust_r = np.maximum(trust_r, np.minimum(alpha2, self.trust_low))
        
        # Rule 3
        trust_g = np.maximum(trust_g, np.minimum(alpha3, self.trust_high))
        trust_f = np.maximum(trust_f, np.minimum(alpha3, self.trust_low))
        trust_r = np.maximum(trust_r, np.minimum(alpha3, self.trust_medium))
        
        # Rule 4
        trust_g = np.maximum(trust_g, np.minimum(alpha4, self.trust_medium))
        trust_f = np.maximum(trust_f, np.minimum(alpha4, self.trust_low))
        trust_r = np.maximum(trust_r, np.minimum(alpha4, self.trust_medium))
        
        # Rule 5
        trust_g = np.maximum(trust_g, np.minimum(alpha5, self.trust_medium))
        trust_f = np.maximum(trust_f, np.minimum(alpha5, self.trust_medium))
        trust_r = np.maximum(trust_r, np.minimum(alpha5, self.trust_low))
        
        # Rule 5
        trust_g = np.maximum(trust_g, np.minimum(alpha5, self.trust_medium))
        trust_f = np.maximum(trust_f, np.minimum(alpha5, self.trust_medium))
        trust_r = np.maximum(trust_r, np.minimum(alpha5, self.trust_low))
        
        # Rule 6
        trust_g = np.maximum(trust_g, np.minimum(alpha6, self.trust_medium))
        trust_f = np.maximum(trust_f, np.minimum(alpha6, self.trust_high))
        trust_r = np.maximum(trust_r, np.minimum(alpha6, self.trust_high))

        # ====================================================
        # Defuzzification (centroid)
        # ====================================================

        wg = self.defuzzify(trust_g)
        wf = self.defuzzify(trust_f)
        wr = self.defuzzify(trust_r)
        
        return wg, wf, wr

    def estimate(self, r_gyro, r_f, r_r, ax, delta):
        wg, wf, wr = self.infer(abs(ax), abs(delta), abs(r_f-r_gyro), abs(r_r-r_gyro))
        wsum = wg + wf + wr
        
        crisp = (wg * r_gyro + wf * r_f + wr * r_r) / wsum
        return crisp  

import numpy as np


class Kalman2D:

    def __init__(self):

        self.x = np.zeros((4, 1))

        self.P = np.eye(4) * 100

        self.F = np.array([
            [1,0,1,0],
            [0,1,0,1],
            [0,0,1,0],
            [0,0,0,1]
        ])

        self.H = np.array([
            [1,0,0,0],
            [0,1,0,0]
        ])

        # Higher R = trust measurements less → smoother, less jitter
        self.R = np.eye(2) * 25
        self.Q = np.eye(4) * 0.02


    def update(self, measurement):

        z = np.array(measurement).reshape(2,1)

        # prediction
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        # update
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

        return int(self.x[0, 0]), int(self.x[1, 0])
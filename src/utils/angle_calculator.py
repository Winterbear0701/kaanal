import numpy as np

class AngleCalculator:
    @staticmethod
    def calculate(a, b, c):
        a, b, c = map(np.array, (a, b, c))
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        return angle if angle <= 180 else 360 - angle

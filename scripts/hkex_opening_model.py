"""A common European price surface for asynchronous PHS opening trades."""
from dataclasses import dataclass
from itertools import product
import numpy as np
from scipy.special import ndtr
from .hkex_phs import mixture

# A 5-by-5 tensor of valid European price surfaces. Bilinear interpolation is a
# convex mixture and preserves strike monotonicity, convexity and put–call parity
# at the common effective future. The two axes are in half-percent futures moves
# and 12.5% parallel changes in diffusion volatility.
MOVES = np.arange(-2, 3) * .005 + 1
VOLATILITIES = np.arange(-2, 3) * .125 + 1
CENTER = 2


@dataclass(frozen=True, order=True)
class Policy:
    previous_weight: float
    smile_weight: float
    shift_fraction: float
    volatility_fraction: float


def candidates():
    return [Policy(*p) for p in product((0., .25, .5, .75, 1.), (0., .25, .5, .75, 1.),
                                        (0., .5, 1.), (0., .5, 1.))]


def prices(future, years, theta, strikes, signs, smile):
    """Independently integrate the native law at all strikes in each scenario."""
    branches = np.array(mixture(future, years, *theta, int(smile)))
    w = branches[:, 0]
    means = branches[:, 1][None, None, :, None] * MOVES[:, None, None, None]
    sd = branches[:, 2][None, None, :, None] * VOLATILITIES[None, :, None, None]
    d1 = np.log(means / strikes) / sd + .5 * sd
    values = signs * (means * ndtr(signs * d1) - strikes * ndtr(signs * (d1 - sd)))
    return np.einsum("ijbn,b->ijn", np.maximum(values, 0.), w, optimize=False)


class Surface:
    def __init__(self, rows, theta, prior):
        q = rows[0]
        f, t = q.future.opening, (q.expiry - q.day).days / 365
        k = np.array([p.strike for p in rows])
        s = np.array([1 if p.side == "C" else -1 for p in rows])
        self.test = np.array([p.test for p in rows], dtype=bool)
        self.training = ~self.test
        self.targets = np.array([p.option.opening for p in rows if not p.test])
        tr_sign = s[self.training]
        self.weights = np.where(tr_sign > 0, .5 / (tr_sign > 0).sum(), .5 / (tr_sign < 0).sum())
        self.current = [prices(f, t, theta, k, s, smile) for smile in (False, True)]
        self.previous = (self.current if prior is None else
                         [prices(f, t, prior, k, s, smile) for smile in (False, True)])

    def components(self, policy):
        a, w = policy.previous_weight, policy.smile_weight
        current = (1 - w) * self.current[0] + w * self.current[1]
        previous = (1 - w) * self.previous[0] + w * self.previous[1]
        return (1 - a) * current + a * previous

    def fit_shifts(self, cube, shift_fraction, volatility_fraction):
        mask, weights = self.training, self.weights
        base = cube[CENTER, CENTER, mask]
        residual = self.targets - base
        x = (cube[3, CENTER, mask] - cube[1, CENTER, mask]) / 2
        y = (cube[CENTER, 3, mask] - cube[CENTER, 1, mask]) / 2
        # Ridge penalty = 5% of each sensitivity's weighted squared norm.
        xx = 1.05 * np.dot(weights, x*x) + 1.e-12
        yy = 1.05 * np.dot(weights, y*y) + 1.e-12
        xy = np.dot(weights, x*y)
        dx, dy = np.dot(weights*x, residual), np.dot(weights*y, residual)
        if shift_fraction and volatility_fraction:
            det = xx * yy - xy * xy
            a, b = (yy*dx - xy*dy) / det, (xx*dy - xy*dx) / det
        else:
            a, b = dx / xx, dy / yy
        return (float(np.clip(a, -2, 2)) * shift_fraction,
                float(np.clip(b, -2, 2)) * volatility_fraction)

    def predict(self, policy, cube=None):
        if cube is None:
            cube = self.components(policy)
        if not (policy.shift_fraction or policy.volatility_fraction):
            return cube[CENTER, CENTER, self.test]
        a, b = self.fit_shifts(cube, policy.shift_fraction, policy.volatility_fraction)
        return self.at(cube, a, b, self.test)

    @staticmethod
    def at(cube, shift, vol, mask):
        x, y = shift + CENTER, vol + CENTER
        i, j = min(int(x), 3), min(int(y), 3)
        x, y = x - i, y - j
        return ((1-x)*(1-y)*cube[i, j, mask] + x*(1-y)*cube[i+1, j, mask] +
                (1-x)*y*cube[i, j+1, mask] + x*y*cube[i+1, j+1, mask])

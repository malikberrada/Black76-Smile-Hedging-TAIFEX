"""A regularized mean-preserving mixture for an existing opening smile."""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.optimize import nnls

from .hkex_opening_model import MOVES, VOLATILITIES, Policy, Surface
from .hkex_svi import surfaces
from .svi import option_price

POLICY = Policy(.25, .5, 1., .5)
BLACK_POLICY = Policy(.25, 0., 1., .5)
DISTANCES = np.array([.35, 1., 2., 4.])


@dataclass(frozen=True, order=True)
class Settings:
    width: float
    itm_weight: float
    ridge: float
    fraction: float


IDENTITY = Settings(0., 1., 0., 0.)
GRID = (IDENTITY, *(Settings(*p) for p in product(
    (.3, .65), (.1, .4, 1.), (.005, .1, 1.), (.35, .6, .8))))


def node_prices(f, sd, strikes, signs, width):
    """Each column is a positive mixture of lognormals with expected value f."""
    down = np.exp(-DISTANCES*sd)
    up = np.exp(DISTANCES*sd)
    left = option_price(f*down, strikes[:,None], signs[:,None], width*sd)
    right = option_price(f*up, strikes[:,None], signs[:,None], width*sd)
    w_low = (up[None,:]-1.)/(up[None,:]-down[:,None])
    pair = left[:,:,None]*w_low + right[:,None,:]*(1.-w_low)
    center = option_price(f, strikes, signs, width*sd)
    return np.column_stack((center, pair.reshape(len(strikes), -1)))


def coordinates(shift, vol):
    x, y = shift+2, vol+2
    i, j = min(3, int(x)), min(3, int(y))
    for ix, wx in ((i,1-x+i),(i+1,x-i)):
        for iy, wy in ((j,1-y+j),(j+1,y-j)):
            if wx*wy:
                yield MOVES[ix], VOLATILITIES[iy], wx*wy


class OpeningSlice:
    def __init__(self, rows, current, previous):
        v3, svi = surfaces(rows, current, previous)
        self.f = rows[0].future.opening
        years = (rows[0].expiry-rows[0].day).days/365
        self.sd = np.sqrt(years)*np.array([current[0][0], (previous or current)[0][0]])
        self.k = np.array([q.strike for q in rows], dtype=float)
        self.sign = np.array([1 if q.side == "C" else -1 for q in rows])
        self.training = v3.training
        self.test = v3.test
        self.targets = v3.targets
        black_cube = v3.components(BLACK_POLICY)
        a, b = v3.fit_shifts(black_cube, POLICY.shift_fraction, POLICY.volatility_fraction)
        self.nodes = tuple(coordinates(a,b))
        self.effective_future = self.f*(1+.005*a)
        self.vol_multiplier = 1+.125*b
        full = np.ones(len(rows), dtype=bool)
        self.black = Surface.at(black_cube, a, b, full)
        self.base = {name: Surface.at(curve.components(POLICY),a,b,full)
                     for name,curve in (("v3",v3),("svi",svi))}
        self.unit = max(1., .05*self.f*self.sd[0])
        self.banks = {}

    def bank(self, width):
        if width not in self.banks:
            total = np.zeros((len(self.k), 1+len(DISTANCES)**2))
            for move, vol, node_weight in self.nodes:
                for sd, time_weight in zip(self.sd,(.75,.25)):
                    total += time_weight*node_weight*node_prices(
                        self.f*move,sd*vol,self.k,self.sign,width)
            self.banks[width] = (self.black[:,None]+total)*.5
        return self.banks[width]

    def weights(self, itm_weight):
        s, k = self.sign[self.training], self.k[self.training]
        reliability = np.where(s*(self.effective_future-k)>0, itm_weight, 1.)
        return np.where(s>0, .5*reliability/reliability[s>0].sum(),
                        .5*reliability/reliability[s<0].sum())

    def extension(self, anchor, width, itm_weight, ridge):
        base = self.base[anchor]
        changes = (self.bank(width)-base[:,None])/self.unit
        idx = self.training
        w = np.sqrt(self.weights(itm_weight))
        design = changes[idx]*w[:,None]
        target = (self.targets-base[idx])*w/self.unit
        count = design.shape[1]
        # A sum <= 1 leaves the unused probability on the original smile.
        # First solve the nonnegative ridge problem, then impose a binding sum
        # constraint using its one-dimensional nonnegative Lagrange multiplier.
        hessian = design.T@design + ridge*np.eye(count)
        chol = np.linalg.cholesky(hessian)
        rhs = design.T@target
        transformed = np.linalg.solve(chol, np.column_stack((rhs, np.ones(count))))
        def fit(multiplier):
            return nnls(chol.T,transformed[:,0]-multiplier*transformed[:,1])[0]
        weights = fit(0.)
        if weights.sum() > 1.:
            lo, hi = 0., max(0.,float(rhs.max()))
            for _ in range(30):
                mid = (lo+hi)*.5
                if fit(mid).sum() > 1.:
                    lo = mid
                else:
                    hi = mid
            weights = fit(hi)
        if weights.min() < -1e-12 or weights.sum() > 1+1e-8:
            raise ArithmeticError("Invalid terminal probabilities")
        return (self.bank(width)-base[:,None])@weights

    def prices(self, anchor, settings):
        base = self.base[anchor]
        fits = {}
        result = []
        for p in settings:
            if p.fraction == 0:
                result.append(base)
                continue
            key = (p.width,p.itm_weight,p.ridge)
            if key not in fits:
                fits[key] = self.extension(anchor,*key)
            result.append(base + p.fraction*fits[key])
        return np.array(result)

"""Price-loss calibration of a raw, five-parameter SVI total-variance slice."""
from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.optimize import least_squares, minimize, minimize_scalar
from scipy.special import ndtr

from .hkex_opening_model import MOVES, VOLATILITIES

MAX_SCALE = float(max(VOLATILITIES)**2)
FIXED_LOG_GRID = np.unique(np.r_[np.linspace(-.4, .4, 321), [-8., -4., -2., -1., -.6, .6, 1., 2., 4., 8.]])
LOCAL_GRID = np.r_[-np.geomspace(.01, 48., 60), 0., np.geomspace(.01, 48., 60)]


def option_price(f, k, sign, sd):
    d1 = np.log(f/k)/sd + .5*sd
    return np.maximum(0., sign * (f*ndtr(sign*d1) - k*ndtr(sign*(d1-sd))))


@dataclass(frozen=True)
class Slice:
    a: float
    b: float
    rho: float
    m: float
    width: float
    years: float

    def variance(self, k):
        diff = k - self.m
        return self.a + self.b * (self.rho*diff + np.hypot(diff, self.width))

    def density(self, k):
        diff = k - self.m
        length = np.hypot(diff, self.width)
        variance = self.variance(k)
        first = self.b * (self.rho + diff/length)
        second = self.b * self.width**2 / length**3
        # g(c*w) is concave in c and g(0+) is a square; checking the largest
        # scenario multiplier also covers the smaller maturity/volatility scales.
        return ((1 - k*first/(2*variance))**2 +
                MAX_SCALE*(second/2 - first**2/(4*variance)) - (MAX_SCALE*first)**2/16)

    def wing_margin(self):
        return 2 - MAX_SCALE*self.b*(1+abs(self.rho))

    def grid(self):
        return np.r_[FIXED_LOG_GRID, self.m + self.width*LOCAL_GRID]

    def valid(self, grid=None, margin=1.e-9):
        points = self.grid() if grid is None else grid
        return self.wing_margin() >= 1.e-6 and self.density(points).min() >= margin

    def regularize(self, flat_total, grid=None, margin=1.e-9):
        points = self.grid() if grid is None else grid
        if self.valid(points, margin):
            return self, 1.
        def blend(w):
            return replace(self, a=(1-w)*flat_total+w*self.a, b=w*self.b)
        lo, hi = 0., 1.
        for _ in range(28):
            mid = (lo+hi)/2
            if blend(mid).valid(points, margin):
                lo = mid
            else:
                hi = mid
        return blend(lo), lo

    def dense_extrema(self):
        x = np.unique(np.r_[self.grid(), np.linspace(-.4,.4,3201),
                            self.m+self.width*np.linspace(-16,16,801)])
        g = self.density(x)
        # Refine every low local minimum between grid points, including sharp smiles.
        near = np.where((g[1:-1] <= g[:-2]) & (g[1:-1] < g[2:]) & (g[1:-1] < .02))[0] + 1
        critical = [minimize_scalar(self.density, bounds=(x[i-1],x[i+1]), method="bounded",
                                    options={"xatol":1.e-12}).x for i in near]
        return np.r_[x, critical]

    def cube(self, f, years, strikes, signs):
        forwards = f * MOVES[:, None, None]
        k = np.log(strikes/forwards)
        sd = np.sqrt(self.variance(k) * (years/self.years)) * VOLATILITIES[None, :, None]
        return option_price(forwards, strikes, signs, sd)


class PriceLoss:
    """A positive-minimum raw parameterization with dimensionless optimization variables."""
    def __init__(self, f, years, flat, strikes, signs, targets):
        self.ref = flat*math.sqrt(years)
        self.years = years
        self.z = np.log(strikes/f)/self.ref
        self.k = strikes/f
        self.signs = signs
        self.targets = targets/f
        self.last = None

    def slice(self, x):
        floor, b, rho, m, width = x
        ref = self.ref
        return Slice(ref**2*(floor-b*width*math.sqrt(1-rho*rho)), b*ref, rho,
                     m*ref, width*ref, self.years)

    def update(self, x):
        if self.last is not None and np.array_equal(x, self.last):
            return
        floor, b, rho, m, width = x
        u = self.z-m
        radius = np.hypot(u, width)
        root = math.sqrt(1-rho*rho)
        shape = rho*u + radius - width*root
        v = floor + b*shape
        sd = self.ref*np.sqrt(v)
        d1 = -np.log(self.k)/sd + .5*sd
        self.errors = (self.signs*(ndtr(self.signs*d1)-self.k*ndtr(self.signs*(d1-sd)))-self.targets)/self.ref
        deriv = np.column_stack((np.ones_like(u), shape, b*(u+width*rho/root),
                                 -b*(rho+u/radius), b*(width/radius-root)))
        vegas = np.exp(-.5*d1**2)/np.sqrt(2*math.pi) / (2*np.sqrt(v))
        self.jacobian = deriv*vegas[:, None]
        self.last = x.copy()

    def fun(self, x):
        self.update(x)
        return self.errors

    def jac(self, x):
        self.update(x)
        return self.jacobian

    def objective(self, x):
        e = self.fun(x)
        return np.mean(e*e), 2*(self.jacobian.T@e)/len(e)


def fit_slice(job):
    tag, day, expiry, f, years, flat, strikes, signs, targets = job
    k, s, y = map(np.asarray, (strikes, signs, targets))
    loss = PriceLoss(f, years, flat, k, s, y)
    total = loss.ref**2
    flat_curve = Slice(total, 0., 0., 0., loss.ref, years)
    def mse(curve):
        sd = np.sqrt(curve.variance(np.log(k/f)))
        return float(np.mean((option_price(f, k, s, sd)-y)**2))
    flat_mse = mse(flat_curve)
    best = flat_curve
    best_mse = flat_mse
    best_retention = 1.
    best_x = np.array([1., 0., 0., 0., 1.])
    narrow = max(4., .18/loss.ref)
    lower = np.array([1.e-5, 0., -.997, -narrow, .035])
    upper = np.array([25., 12., .997, narrow, max(10., .35/loss.ref)])
    starts = ((.75,.45,-.7,0.,.8), (.75,.45,.6,0.,.8),
              (.6,.65,-.3,.6,.27), (.6,.65,.3,-.6,.27))
    best_raw = flat_mse
    converged = 0
    attempts = 0
    terminal = []
    def consider(x):
        nonlocal best, best_mse, best_x, best_retention
        candidate, retained = loss.slice(x).regularize(total)
        score = mse(candidate)
        if score < best_mse:
            best, best_mse, best_retention = candidate, score, retained
            # Blending a feasible curve with flat changes only the minimum and slope.
            best_x = x.copy()
            best_x[0] = 1-retained+retained*x[0]
            best_x[1] = retained*x[1]
    def run_start(start, budget):
        nonlocal converged, attempts, best_raw
        result = least_squares(loss.fun, start, jac=loss.jac, bounds=(lower, upper), x_scale="jac",
                               ftol=2.e-8, xtol=2.e-8, gtol=1.e-9, max_nfev=budget)
        attempts += 1
        converged += int(result.success)
        raw = loss.slice(result.x)
        raw_mse = mse(raw)
        terminal.append((raw_mse,result.x.copy()))
        best_raw = min(best_raw, raw_mse)
        consider(result.x)
    for start in starts:
        run_start(start, 180)
    if converged == 0:
        for _, start in sorted(terminal, key=lambda result:result[0])[:2]:
            run_start(start, 1200)
    refined = False
    # When an unconstrained fit is materially better, optimize the price loss
    # again with density inequalities, starting from an admissible candidate.
    if best_raw < best_mse*(1-1.e-6) and best_mse > 1.e-12:
        grid = np.unique(np.r_[np.linspace(-.4,.4,65), [-2.,-1.,1.,2.],
                               best.m+best.width*np.array([-6.,-3.,-1.,0.,1.,3.,6.])])
        def guard(x):
            curve = loss.slice(x)
            return np.r_[curve.wing_margin()-1.e-6, curve.density(grid)]
        before = best_mse
        result = minimize(loss.objective, best_x, jac=True, method="SLSQP", bounds=list(zip(lower,upper)),
                          constraints=[{"type":"ineq", "fun":guard}],
                          options={"ftol":2.e-10, "maxiter":75})
        if np.all(np.isfinite(result.x)):
            consider(np.clip(result.x, lower, upper))
        refined = best_mse < before
    dense_retention = 1.
    for _ in range(4):
        fine = best.dense_extrema()
        if best.valid(fine, 1.e-10):
            break
        best, w = best.regularize(total, fine, 1.e-7)
        dense_retention *= w
    best_mse = mse(best)
    if best_mse > flat_mse:
        best, best_mse = flat_curve, flat_mse
    density_min = float(best.density(best.dense_extrema()).min())
    if not best.valid() or density_min < -1.e-9 or best_mse > flat_mse+1.e-6:
        raise ArithmeticError("Invalid SVI fit")
    diagnostics = {"n_train":len(k), "flat_rmse":math.sqrt(flat_mse), "svi_rmse":math.sqrt(best_mse),
                   "unconstrained_rmse":math.sqrt(best_raw), "density_min":density_min,
                   "wing_margin":best.wing_margin(), "converged_starts":converged, "starts":attempts,
                   "flat":best.b==0, "guard_retention":best_retention*dense_retention,
                   "constraint_refinement_improved":refined}
    return (tag,day,expiry), best, diagnostics

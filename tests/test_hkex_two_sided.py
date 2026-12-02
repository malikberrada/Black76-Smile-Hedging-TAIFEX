"""Regression checks for the calibrated terminal mixture on reserved strikes."""
from dataclasses import replace
import unittest

import numpy as np
from scipy.optimize import minimize

from scripts.hkex_data import DayPrice
from scripts.hkex_smile_mixture import GRID, IDENTITY, OpeningSlice, Settings, node_prices
from scripts.hkex_two_sided import dates_for
from scripts.svi import Slice
from tests.test_hkex_opening import THETA, data


def fixture(rows):
    t = (rows[0].expiry-rows[0].day).days/365
    return OpeningSlice(rows,(THETA, Slice(.0005,.034,-.4,.012,.03,t)),None)


class MixtureChecks(unittest.TestCase):
    def test_terminal_laws_and_parity(self):
        f = 19860.
        k = np.linspace(15000.,25000.,101)
        for width in (.3,.65):
            c = node_prices(f,.045,k,np.ones(len(k)),width)
            p = node_prices(f,.045,k,-np.ones(len(k)),width)
            np.testing.assert_allclose(c-p,np.broadcast_to((f-k)[:,None],c.shape),atol=2e-10)
            self.assertTrue(np.all(c >= np.maximum(0., f-k)[:,None]-1e-9))
            self.assertTrue(np.all(np.diff(c,axis=0)<=1e-9))
            self.assertTrue(np.all(np.diff(c,2,axis=0)>=-1e-9))

    def test_train_targets_only_and_convex_fitted_curve(self):
        rows = data()
        modified = [replace(r,option=DayPrice(99999 if r.test else r.option.opening,99999,9999),
                            future=DayPrice(r.future.opening,88888,7777)) for r in rows]
        m, mirror = fixture(rows),fixture(modified)
        p = Settings(.3,.1,.1,.8)
        for anchor in ("v3","svi"):
            original, fitted = m.prices(anchor,[IDENTITY,p])
            np.testing.assert_allclose(original,m.base[anchor],atol=0)
            np.testing.assert_allclose(fitted,mirror.prices(anchor,[p])[0],rtol=0,atol=0)
            np.testing.assert_allclose(fitted[::2]-fitted[1::2],m.effective_future-m.k[::2],atol=1e-8)
            self.assertTrue(np.all(np.diff(fitted[::2],2)>=-1e-8))

    def test_weights_match_direct_constrained_solution(self):
        m = fixture(data())
        for anchor, ridge in (("v3",.1),("svi",.005)):
            p = Settings(.3,.1,ridge,.8)
            full = (m.bank(p.width)-m.base[anchor][:,None])/m.unit
            x = full[m.training]
            y = (m.targets-m.base[anchor][m.training])/m.unit
            w = m.weights(p.itm_weight)
            def objective(z):
                error = x@z-y
                return .5*(w@(error**2)+ridge*(z@z)), x.T@(w*error)+ridge*z
            n = x.shape[1]
            ans = minimize(objective,np.zeros(n),jac=True,method="SLSQP",bounds=[(0.,1.)]*n,
                           constraints={"type":"ineq","fun":lambda z:1.-z.sum(),"jac":lambda z:-np.ones(n)},
                           options={"ftol":1e-14,"maxiter":300})
            self.assertTrue(ans.success,ans.message)
            expectation = m.base[anchor]+p.fraction*m.unit*(full@ans.x)
            np.testing.assert_allclose(m.prices(anchor,[p])[0],expectation,rtol=0,atol=.0001)

    def test_chronology_and_grid(self):
        self.assertLess(max(dates_for("train")), min(dates_for("march")))
        self.assertLess(max(dates_for("march")), min(dates_for("april_june")))
        self.assertEqual(len(GRID),len(set(GRID)))
        self.assertTrue(all(0 <= rule.fraction <= .8 for rule in GRID))


if __name__ == "__main__":
    unittest.main()

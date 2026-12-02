"""Numerical and holdout regression tests for the raw SVI comparison."""
from dataclasses import replace
import unittest

import numpy as np

from scripts.hkex_data import DayPrice
from scripts.hkex_opening_data import grouping
from scripts.hkex_opening_model import CENTER, Policy
from scripts.hkex_svi import score, surfaces
from scripts.hkex_svi_data import calibration_jobs
from scripts.svi import PriceLoss, Slice, fit_slice, option_price
from tests.test_hkex_opening import THETA, data


class SVIChecks(unittest.TestCase):
    def test_price_loss_jacobian(self):
        k = np.linspace(83.,119.,22)
        signs = np.where(k<100,-1,1)
        loss = PriceLoss(100,.14,.19,k,signs,np.full_like(k,3.))
        x = np.array([.8,.6,-.55,.2,.6])
        jac = loss.jac(x).copy()
        steps = np.eye(len(x))*1.e-5
        numerical = np.column_stack([(loss.fun(x+h)-loss.fun(x-h))/(2.e-5) for h in steps])
        np.testing.assert_allclose(jac,numerical,rtol=4.e-5,atol=2.e-8)

    def test_synthetic_withheld_prices_and_positivity(self):
        f = 25000.
        raw = Slice(.00055,.035,-.45,.015,.035,.1)
        k = np.geomspace(.88*f,1.12*f,43)
        signs = np.where(k<f,-1,1)
        market = option_price(f,k,signs,np.sqrt(raw.variance(np.log(k/f))))
        keep = np.arange(len(k)) % 5 != 0
        _, fit, checks = fit_slice(("open","day","expiry",f,.1,.16,k[keep],signs[keep],market[keep]))
        self.assertEqual(checks["n_train"],int(keep.sum()))
        self.assertTrue(fit.valid(fit.dense_extrema()))
        actual = fit.cube(f,.1,k[~keep],signs[~keep])[CENTER,CENTER]
        np.testing.assert_allclose(actual,market[~keep],rtol=1.e-8,atol=1.e-6)

    def test_wings_guard_and_prior_transport(self):
        bad = Slice(.002,1.5,-.65,.005,.01,.08)
        self.assertFalse(bad.valid())
        good, weight = bad.regularize(.002)
        self.assertLess(weight,1)
        self.assertTrue(good.valid())
        flat = Slice(.004,0.,0.,0.,.02,.1)
        ks = np.array([19400.,20500.])
        side = np.array([-1,1])
        p = flat.cube(20000.,.08,ks,side)[CENTER,CENTER]
        np.testing.assert_allclose(p,option_price(20000.,ks,side,np.sqrt(.004*.8)),atol=1.e-10)

    def test_common_adjustment_and_masked_targets(self):
        rows = data()
        tau = (rows[0].expiry-rows[0].day).days/365
        law = Slice(.0005,.03,-.48,.012,.032,tau)
        native = (THETA,law)
        p = Policy(.25,.5,1.,.5)
        fitted = {(rows[0].day.isoformat(),rows[0].expiry.isoformat()):THETA}
        def jobs(panel):
            return list(calibration_jobs("open",grouping(panel),fitted,"opening"))
        altered = [replace(q,option=DayPrice(99999,77777,q.option.volume)) if q.test else q for q in rows]
        self.assertEqual(jobs(rows),jobs(altered))
        out = score(rows,native,native,native,p,p)
        compare = score(altered,native,native,native,p,p)
        for a,b in zip(out,compare):
            for name in a.keys()-{"open","official"}:
                self.assertEqual(a[name],b[name])
        k = np.array([q.strike for q in rows if q.test and q.side=="C"])
        for m in ("v3_common","svi_common"):
            values = np.array([r[m] for r in out])
            np.testing.assert_allclose(values[::2]-values[1::2],out[0]["common_f"]-k,atol=1.e-8)
        v,s = surfaces(rows,native,native)
        np.testing.assert_array_equal(v.current[0],s.current[0])
        np.testing.assert_array_equal(v.previous[0],s.previous[0])


if __name__ == "__main__":
    unittest.main()

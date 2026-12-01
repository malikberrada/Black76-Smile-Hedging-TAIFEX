# Raw SVI calibration and shared inputs

A single per-expiry raw SVI curve supplies total implied variance at log-moneyness k = log(K/F):

```text
w(k) = a + b [rho (k − m) + sqrt((k − m)^2 + width^2)].
```

We compute the futures-style Black price directly with standard deviation sqrt(w). Residuals are model prices minus observed prices in index points. The calibration retains every training opening price used by V3, including prices that have no implied volatility at the observed futures open. Both sides share the same parameters. For the closing exercise, refit both models to official calibration-strike closing quotations and use exactly the same observed futures settlement.

## Numerical procedure

For each surface the common fitted flat Black standard deviation sets the optimization scale. Internally the five variables represent positive minimum variance, positive slope, skew, the horizontal location and a positive width. The shape variables are dimensionless. The four starting values span both skew signs and both wing locations. A bounded, price-space trust-region least-squares fit uses an analytic Jacobian. An extended run restarts the two best solutions if all four solves exhaust their initial budgets. The selected training error cannot exceed the independently fitted constant-volatility training error.

Check both analytic asymptotic wing slopes and the Gatheral–Jacquier butterfly-density function. The initial checks use uniform log-moneyness points, wide wings and a local grid adapted to the fitted width. Infeasible shapes can be shrunk toward fitted flat total variance. If the unguarded fit improves materially on the feasible solution, use constrained price-loss refinement and retain a training-loss improvement that passes the checks. After candidate selection, repeat the density screen on a finer grid and bracket low local minima. For w scaled by c, the density factor is concave in c and its limit as c tends to zero is nonnegative. We check at c = 1.25² to cover the full opening volatility grid and the shorter remaining maturity of a transported prior slice. This is a per-expiry numerical butterfly screen. An analytic all-strike guarantee and cross-expiry calendar conditions are outside this specification. [SVI definition and density criterion](https://doi.org/10.1080/14697688.2013.819986)

## Price comparisons

- **Common adjustment, primary.** Infer the effective future and volatility adjustment once from the shared Black-only opening component, using eligible training strikes. Both models then use these same numerical adjustments. Both retain the same 50% price weight on their smile, 50% on Black, and 25% on the previous session's curve. Only the smile component changes. Thus these V3 values can differ from the published opening rule, which infers its adjustments from its own smile.
- **Published V3 adjustment.** Use V3's own inferred adjustments for both V3 and SVI, preserving the exact previously reported V3 prices.
- **Separate selection.** Each model uses its own opening adjustment and its own independently selected global weights. Both got the same folds, optimization objective and 225 candidate policies. In development SVI chose the same global weights as V3, but the inferred futures and volatility adjustments can still differ.
- **Observed opening future.** Compare the two standalone smiles fitted to current opening prices at the recorded futures open.
- **Official closing mark.** Compare the standalone smiles fitted to same-day closing calibration marks at the corresponding futures settlement, on the identical held-out option keys.

For SVI, transporting yesterday's curve keeps annualized implied variance at each log-moneyness and changes the time remaining. In the shared opening scenarios, SVI scales implied volatility and V3 scales its two diffusion volatilities with a common multiplier. Calls and puts obey put–call parity at the same effective future in the shared-adjustment comparisons.

The final SVI training phase used 986 calls and 923 puts across four folds, excluding bucket 0 throughout. The selected opening policy uses 25% weight on the prior curve, 50% on the smile, full fitted futures displacement and half the fitted volatility change. At least one optimizer start reported convergence for every one of the 674 development fits. An independently priced analytic SVI example, finite-difference Jacobian check and masked-price perturbation test accompany the implementation. [Evaluation design](hkex_svi_protocol.md) · [Archived selection](../reference/hkex_svi/selection.json)

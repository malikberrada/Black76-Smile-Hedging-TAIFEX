# V3 model and evaluation method

## Evaluation design

V3 outperformed Black 76 on both pricing and one-session hedging in the two reserved historical months, June 2025 and October 2026. The pricing test asks how well each model prices a strike withheld from a given session and expiry. The hedging test asks how closely a position chosen at one close offsets the change in that same option at the next close. [Monthly RMSEs and observation counts](README.md#held-out-results)

The V3 hedge coefficients were estimated using data ending on 31 October 2024. Five later windows were known during design. The two calendar months immediately following the May 2025 and September 2026 controls were reserved before fitting V3. The rule, coefficients, filters and scoring metric were fixed before retrieving the reserved quotes for evaluation. The primary criterion required strictly lower before-cost hedging RMSE than Black 76 in each complete reserved month. [Month selection](reference/hedge_preselection_v3.json) · [Freeze record and file hashes](reference/hedge_freeze_v3.json)

## Quotes, held-out strikes and the parity forward

1. Use regular-session TXO quotes with 1–75 calendar days to expiry, a positive bid, an ask at least equal to the bid, and a spread at most 40% of the midpoint. Read the expiry from the settlement calendar or the contract-date field. Only the date enters the calculation.
2. Assign each expiry and integer strike to a single split across every session and both option sides. Read the first four bytes of the SHA-256 digest of the prefixed ASCII expiry-and-strike key as an unsigned big-endian integer. A remainder of zero modulo four assigns the strike to the test set. The function `is_test` specifies the exact byte string. [Strike assignment and panel construction](scripts/market.py)
3. Estimate the forward $F$ from put–call parity using calibration strikes. Rank same-strike call/put pairs by their combined bid–ask width and retain the nine narrowest, or all available pairs if there are five to eight. The forward is the median $K+(C-P)/D$ over the retained pairs, using midpoint prices and the discount factor $D=e^{-rT}$. Discard a slice with fewer than five pairs.
4. Select the put for $K<F$ and the call for $K\ge F$. Keep strikes with $\lvert\log(K/F)\rvert\le 0.15$. Require at least 12 calibration strikes, including three on each wing. A **slice** is one trading session and one expiry.

Both models use the same forward, contracts and continuously compounded annual rate of 2%. A quote can appear on multiple dates. The pooled pricing count therefore measures observations, and the distinct-contract count groups by expiry, strike and side.

## European pricing model

Under the money-market measure $Q$, the futures price $F_t$ is a martingale. The first event time $\tau$ is exponential with intensity $\lambda$ and independent of the Brownian shocks. Volatility is $\sigma_0$ before the event and $\sigma_1$ thereafter through expiry.

The TXO study uses the positive lognormal specification. Before the event, $dF_t/F_t=-\lambda j\,dt+\sigma_0\,dW_t$. At the event, $F_\tau=F_{\tau-}(1+j)$ with $j>-1$. Afterwards, $dF_t/F_t=\sigma_1\,dW_t$. The compensating drift offsets the expected jump. A downward price jump and a rise in volatility can therefore occur together.

At maturity $T$, the no-event branch has probability $e^{-\lambda T}$. An event at $s<T$ has density $\lambda e^{-\lambda s}$. With deterministic rates, the conditional terminal mean and integrated log variance on the event branch are

$$
m_T(s)=F_0e^{-\lambda js}(1+j),\qquad
V_T(s)=\sigma_0^2s+\sigma_1^2(T-s).
$$

On the no-event branch, $s=T$ and $m_T=F_0e^{-\lambda jT}$. The engine prices each branch with the Black formula and integrates over event times using 12-point Gauss–Legendre quadrature. Positive mixture weights preserve strike monotonicity and convexity within each slice. An independent implementation reprices each held-out quote using 64 nodes. The parameters are fitted separately for each session and expiry. Interpreting $\lambda$ as a physical crash frequency or imposing calendar consistency across expiries would require additional information or constraints.

The standalone pricer also supports an arithmetic futures process for underlyings that can cross zero. Its pre-event dynamics are $dF_t=-\lambda J\,dt+\sigma_0\,dW_t$, followed by an absolute jump $J$ and diffusion $\sigma_1\,dW_t$. The event-branch terminal mean is $F_0-\lambda Js+J$, and the engine uses Bachelier prices with the integrated variance above.

### Calibration against Black 76

Black 76 fits one volatility $\sigma_B$ per slice by minimizing squared price errors against calibration midpoints in index points. The search brackets the best of 65 log-spaced volatility values from 0.001 to 4 and refines the bracket. V3 minimizes the same loss on the same observations.

The V3 search evaluates 192 Halton points, keeps three distinct starts and makes 28 rounds of coordinate refinement. Base volatility ranges from $0.15\sigma_B$ to $1.8\sigma_B$, and the ratio $\sigma_1/\sigma_0$ ranges from 1 to 5. The jump search spans $-4$ to $1.5$ times $\sigma_B\sqrt{T}$ and clips the jump to $[-0.85,0.65]$. The calibration domain is $0\le\lambda T\le2.5$. The standalone pricer accepts $\lambda T\le8$.

The engine also fits the restriction $j=0$, which retains the volatility transition, with the same search budget. It keeps the lowest calibration loss found across the full search, the zero-jump restriction and the flat Black 76 fit. This multi-start search supplies a numerical fit without a certificate of global optimality. [Calibration implementation](src/fit.cpp)

## The V3 hedge at the close

### One-session model hedge

Write $G(F_T)=[\epsilon(F_T-K)]^+$ for a call ($\epsilon=1$) or put ($\epsilon=-1$). For a model horizon $h=\min(1/252,T)$ and deterministic rates, the minimum-variance futures hedge under the fitted law is

$$
H_Q=e^{-r(T-h)}
\frac{\operatorname{Cov}^Q(G(F_T),F_h)}{\operatorname{Var}^Q(F_h)}.
$$

To compute the covariance, condition on the event time. Let $m_h$ and $m_T$ now denote the conditional means of $F_h/F_0$ and $F_T/F_0$. They include the compensating drift until the event and the jump factor if the event has occurred by the corresponding horizon. With $u=\min(h,s)$, the integrated variances are $v_h=\sigma_0^2u+\sigma_1^2(h-u)$ and $v_T=\sigma_0^2s+\sigma_1^2(T-s)$. Write $B(m)$ for the undiscounted Black price with normalized forward $m$, strike $K/F_0$ and standard deviation $\sqrt{v_T}$. The normalized contributions to the covariance and variance are

$$
m_h B(m_Te^{v_h})-B(m_T),\qquad
m_h^2(e^{v_h}-1)+(m_h-1)^2.
$$

The engine sums the no-event atom and separately integrates over $[0,h]$ and $[h,T]$ with 12 nodes per interval. Splitting at $h$ accounts for whether the price jump has occurred by the rebalancing date. [One-session hedge calculation](src/hedge.hpp)

### Smile and futures signals

Invert the fitted V3 price at each strike to obtain the Black implied standard deviation, its discounted futures delta $\Delta_I$ and its $d_1$. Define $v=D\phi(d_1)$, where $\phi$ is the standard normal density. This is the Black vega divided by $F\sqrt{T}$. The stress weight $g=\operatorname{clip}((\sigma_B-0.20)/0.20,0,1)$ rises from zero at 20% annualized volatility to one at 40%.

For each TX expiry, standardize each observed close-to-close log return using the preceding session’s $\sigma_B\sqrt{\Delta t}$, with $\Delta t$ on ACT/365, and clip it to $[-4,4]$. Decay the sum and count of these returns with a five-session half-life. At the close, the trend $m$ is the sum divided by one plus the count, clipped to $[-2,2]$. A valid return requires both futures marks and the preceding volatility. Missing observations only age the existing state.

The preliminary hedge is $H_0=\Delta_I+f^\top b$ with five features in this order.

$$
f=\big(v,\ v\log(\sigma_B/0.25),\ v\operatorname{clip}(d_1,-3,3),\
vm,\ g(H_Q-\Delta_I)\big).
$$

### Estimating the coefficients

The training set contains 20,578 calibration-strike transitions on 495 starting dates in 26 months. It covers March 2020, June 2022 and every month from November 2022 through October 2024. For a transition from close $t$ to the next close $u$, let $L$ be the matched futures midpoint, $M$ the option midpoint and $\Delta_B$ the flat Black 76 futures delta. Set

$$
R=(L_u-L_t)/L_t,\qquad Y=(M_u-e^{r\Delta t}M_t)/L_t.
$$

For month $j$, form the hedge loss relative to the squared Black 76 hedge errors in that month,

$$
L_j(b)=
\frac{\sum_{i\in j}[Y_i-(\Delta_{I,i}+f_i^\top b)R_i]^2}
     {\sum_{i\in j}[Y_i-\Delta_{B,i}R_i]^2}.
$$

Minimize the following function across the $J=26$ training months,

$$
\frac{1}{6}\log\!\left(\frac{1}{J}\sum_{j=1}^{J}e^{6L_j(b)}\right)
+0.20\sum_{k=1}^{5}\overline A_{kk} b_k^2 .
$$

Here $\overline A$ is the average of the monthly matrices formed from outer products of $f_i R_i$, each normalized by that month’s squared Black 76 errors. Normalization reduces the influence of differences in index level and volatility. The exponential term gives greater weight to months with high relative losses. A Newton solver uses analytic derivatives and a line search. The fitted coefficients, in feature order and rounded to six decimal places, are $(-0.006340,-0.060398,0.038056,0.086593,0.033510)$. [Full-precision profile](reference/hedge_profile.json) · [V3 training and position rules](scripts/adaptive_hedge.py)

### Updating the position by expiry

At each close, use completed calibration-strike transitions to update each expiry’s hedge. For an already completed interval, set $a=g(H_Q-H_0)R$ and $c=Y-H_0R$ using the preliminary hedge issued at its starting close. Accumulate the per-expiry means of $a^2$ and $ac$ into $A_e$ and $B_e$ with a ten-session half-life. Let $I$ be the training average of $[g(H_Q-\Delta_I)R]^2$, with equal weight per starting date. The final position uses

$$
w=\operatorname{clip}\!\left(\frac{B_e}{20I+A_e},0,1\right),\qquad
H_t=H_0+w\,g(H_Q-H_0).
$$

Trend and adaptation start at zero in each window and reset after a gap longer than seven calendar days. An eligible current option and a current TX futures mark of the same expiry are sufficient to issue a position, including at the final close. The held-out option’s next mark first enters when scoring that position.

## Scoring prices and hedge errors

The pricing error is the fitted option price minus its held-out midpoint. For hedging, compare the same call or put at $t$ and $u$, even if it crosses the money. The signed error for a long option hedged at ratio $H_t$ is

$$
E_{t,u}=M_u-e^{r\Delta t}M_t-H_t(L_u-L_t).
$$

The financing term uses actual calendar days divided by 365. Scoring requires option and expiry-matched monthly futures marks at both closes, within the same window and at most seven calendar days apart. Expiry-day quotes are excluded by the panel filter. The model uses the parity forward while the hedge uses the traded TX future, so differences between those levels enter the measured error. TX has a multiplier of TWD 200 per index point and TXO has a multiplier of TWD 50. The signed futures holding for one long option is therefore $-H_t/4$ TX contracts before rounding. [TX contract](https://www.taifex.com.tw/enl/eng2/tX) · [TXO contract](https://www.taifex.com.tw/enl/eng2/tXO)

For either measure, RMSE is $\sqrt{\sum_i E_i^2/n}$ in index points over the common observations. Hedging figures use daily midpoints before transaction costs. Several options can share a futures move. The daily output groups hedges by starting date, and the archived summary reports sensitivity to leaving out each starting date in turn. The independent replay reconstructs the positions and their realized errors from the quotes, fitted prices and frozen hedge profile. [Replay implementation](tests/replay_hedge_v3.py)

## Standalone valuation and numerical checks

### Rates and payment date

The standalone engine allows a short-rate factor $dx_t=-a x_t\,dt+\eta\,dW^r_t$, with $x_0=0$ and $d\langle W,W^r\rangle_t=\rho\,dt$. Define $B_a(t)=(1-e^{-at})/a$, $G_a(t)=\int_0^t B_a(u)\,du$ and $H_a(t)=\int_0^t B_a(u)^2\,du$. The integrated deterministic short-rate shift is $rt+\eta^2H_a(t)/2$ to fit the initial curve $P(0,t)=e^{-rt}$. The implementation uses the continuous limits at $a=0$.

For a branch spending time $s$ in the initial regime, the change to the payment measure $Q^T$ introduces

$$
c(s)=\rho\eta\big\{\sigma_0[G_a(T)-G_a(T-s)]+\sigma_1G_a(T-s)\big\}.
$$

The conditional mean is multiplied by $e^{-c(s)}$ under the lognormal law or reduced by $c(s)$ under the arithmetic law. The independent event time retains its branch weights. The payment forward is the weighted mean $\mathbb E^{Q^T}[F_T]$. The futures level satisfies $F_0=\mathbb E^Q[F_T]$, and the European premium is $P(0,T)\mathbb E^{Q^T}[G(F_T)]$.

With `--underlying forward`, the input is the forward on the same $F_T$ paid at $T$. The engine recovers the futures level by homogeneity in the lognormal case and translation in the arithmetic case. These valuations assume continuous futures variation margin and an upfront option premium. Different collateral or settlement arrangements require their own cash flows.

For instantaneous risk at deterministic rates, the standalone pricer can also report the local minimum-variance ratio. If $b_F$ is the diffusion coefficient in price units, $z$ the futures jump, and $V_0$ and $V_1$ the option values before and after the event, that ratio is

$$
\frac{b_F^2\,\partial_F V_0+\lambda z\,[V_1(F+z)-V_0(F)]}
     {b_F^2+\lambda z^2}.
$$

Here $(b_F,z)=(F\sigma_0,Fj)$ for lognormal dynamics and $(\sigma_0,J)$ for arithmetic dynamics. The historical V3 hedge uses the one-session position $H_t$ defined above.

### American exercise and parallel computation

For American exercise on a discrete grid, the simulator draws the event time inside a step and samples the futures shock, rate factor and integrated short rate with their joint covariance. The counter-based Philox4x32-10 generator identifies each path separately.

The engine fits continuation values on in-the-money paths separately by regime. Its regularized regression uses an intercept, the strike-centered futures level up to degree three, the rate factor up to degree two and their interaction. An independent path sample compares the fitted Longstaff–Schwartz rule with immediate exercise and holding to expiry. For the fitted rule to qualify, the estimated lower 95% bound on its value must exceed both alternatives. A third sample values the selected policy using the European payoff as a control variate with a coefficient estimated in training. The reported standard error is conditional on the exercise grid and selected policy. [Longstaff and Schwartz (2001)](https://doi.org/10.1093/rfs/14.1.113)

CUDA processes up to 128 session–expiry slices per calibration batch. A block scores one candidate, shares quadrature branches across threads and reduces the squared residuals. Quotes and slice data stay on the GPU during refinement. Path simulation assigns one path per thread and writes by date in batches of 2,048 paths. C++ performs the exercise regressions and policy selection. The CPU implementation uses OpenMP, and both backends evaluate prices in double precision.

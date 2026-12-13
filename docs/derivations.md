# ALLIUM-X — mathematical notes

Notation: relative flux $x_i$ on a uniform cadence grid ($\Delta t$ = 29.4244 min for Kepler long
cadence), per-cadence weights $w_i = 1/\sigma_i^2$ ($w_i=0$ for missing or flagged cadences), and a
transit template $s_i(t_c, D)$ with unit depth, centre $t_c$ and duration $D$.

## 1. Single-event statistic (SES) and multiple-event statistic (MES)

Under Gaussian noise with covariance $C$, the generalised least-squares depth estimate for one
template is

$$\hat\delta(t_c) = \frac{s^\top C^{-1} x}{s^\top C^{-1} s},\qquad
\operatorname{Var}\hat\delta = \frac{1}{s^\top C^{-1}s}.$$

Define $N(t_c) = s^\top C^{-1}x$ and $\mathcal D(t_c) = s^\top C^{-1}s$, so that
$\mathrm{SES}=N/\sqrt{\mathcal D}$. For $K$ transits at $t_k=t_0+kP$ that are separated by much
more than the noise correlation length, the log-likelihood ratio adds up and the joint depth
estimate is

$$\hat\delta = \frac{\sum_k N_k}{\sum_k \mathcal D_k},\qquad
\mathrm{MES}=\frac{\sum_k N_k}{\sqrt{\sum_k \mathcal D_k}} .$$

This is the Kepler TPS statistic (Jenkins 2002). It needs only the two time series $N(t)$ and
$\mathcal D(t)$, so folding at any trial period is a sum of array elements.

## 2. Whitening: how $C^{-1}$ is approximated (`allium/whiten.py`)

Each quarter is split into an undecimated band-pass pyramid with Gaussian kernels of width
$2^k$ cadences: $b_k = G_{k-1}x - G_k x$ for $k=1..K$ ($K=11$, about 42 days). Within band $k$ the
noise is treated as locally white with variance $\sigma_k^2(t)$, a robust running estimate over
$50\cdot 2^k$ cadences. Because band $k$ is oversampled by about $2^k$, each band's inverse
variance is multiplied by $2^{-k}$, the same factor as in Jenkins (2002) for the overcomplete
wavelet. Then

$$N(t)=\sum_k\sum_\tau \frac{2^{-k}\,b_k(\tau)\,s_k(\tau-t)}{\sigma_k^2(\tau)},\qquad
\mathcal D(t)=\sum_k\sum_\tau \frac{2^{-k}\,s_k(\tau-t)^2}{\sigma_k^2(\tau)} .$$

Both are correlations with a fixed kernel, so they are evaluated with FFTs. The band sum is linear,
so it is done in the Fourier domain *before* the inverse transform, which leaves one pair of
inverse FFTs per quarter per duration.

**Empirical calibration.** The band model is approximate: bands overlap and noise is not white
inside a band. We therefore rescale the variance by $\kappa^2$, the robust variance of
$z=\hat\delta/\sigma_\delta$ measured in about 10-day chunks of each quarter. The chunk statistic
is iteratively 4σ-clipped so that a deep transit does not inflate its own noise estimate. With
$\kappa$ in place, $\mathrm{SES}$ has unit variance at the duration's own timescale whatever the
noise colour.

On 200 dev injections, this filter gives a median MES of 0.87× the Kepler pipeline's measured MES,
evaluated at the injected ephemeris on identical DR25 light curves. A joint
local-polynomial-plus-box fit (`allium/ses.py:local_box_fit`, kept as an option) reached only
0.70×. Its loss was concentrated at long durations, where correlated noise dominates.

## 3. Consistency-regularised MES (CR-MES)

A single deep outlier (a systematic, a thermal event or a lone eclipse) produces a large MES at
every period that passes through it. While folding we accumulate a third sum,
$S_2=\sum_k \mathrm{SES}_k^2 = \sum_k N_k^2/\mathcal D_k$, which gives

$$\chi^2 = S_2 - \mathrm{MES}^2 = \sum_k \frac{(\hat\delta_k-\hat\delta)^2}{\sigma_k^2}
\;\sim\;\chi^2_{n-1}\ \text{(constant-depth signal)} .$$

The uncertainty of the mean depth is then taken as the larger of the formal error and the
transit-to-transit scatter (Birge ratio). The ratio is shrunk towards 1 with $\nu_0$ pseudo-degrees
of freedom, and it allows an intrinsic fractional depth scatter $f$ caused by aperture and crowding
changes between quarters:

$$\chi'^2=\frac{\chi^2}{1+f^2\mathrm{MES}^2/n},\qquad
R^2=\frac{\chi'^2+\nu_0}{n-1+\nu_0},\qquad \mathrm{CR}=\frac{\mathrm{MES}}{\sqrt{\max(1,R^2)}} .$$

The intrinsic-scatter term follows from per-transit variance $\sigma_k^2+f^2\delta^2$ with
$\mathrm{SES}_k^2\approx\mathrm{MES}^2/n$. Defaults are $\nu_0=4$ and $f=0.15$.

- For a single event of strength $S$ with $n$ transits: $\mathrm{MES}=S/\sqrt n$,
  $\chi^2\approx S^2$, so $\mathrm{CR}\to O(\sqrt{n})$ whatever $S$ is.
- For a true constant-depth signal, $E[R^2]\le 1$ and $\mathrm{CR}=\mathrm{MES}$.

All of these quantities are additive, so the cost is one extra array in the fold.

## 4. Folding algorithms (`allium/fold.py`)

**Short periods: fast folding algorithm (FFA).** For a base period of $p$ samples, the series is
reshaped into $m_2=2^{\lceil\log_2 m\rceil}$ rows; zero-padded rows carry zero weight. There are
$\log_2 m_2$ radix-2 shift-and-add stages, and stage outputs are $\text{out}_{2k}=A_k+\mathrm{roll}(B_k,k)$
and $\text{out}_{2k+1}=A_k+\mathrm{roll}(B_k,k+1)$ (Staelin 1969). Together they give the folded sums
of all four additive quantities $(N,\mathcal D,S_2,\text{count})$ for the $m_2$ trial periods
$p+s/m_2$. This is the complete set of periods whose phase drift across the baseline differs by at
most one sample. The cost is $O(m_2p\log m_2)$, against $O(m_2^2p)$ for brute-force folding of the
same set.

**Long periods: exact anchored folding.** Write $w_k=\sqrt{\mathcal D_k/\sum\mathcal D}$, so that
$\sum w_k^2=1$ and, by Cauchy–Schwarz, $\sum w_k\le\sqrt n$. Then

$$\mathrm{MES}=\sum_k w_k\,\mathrm{SES}_k\;\le\;\sqrt{n}\,\max_k \mathrm{SES}_k .$$

Hence every ephemeris with $\mathrm{MES}\ge M_{\rm floor}$ contains a transit sample with
$\mathrm{SES}\ge M_{\rm floor}/\sqrt{n_{\max}(P)}$. For long periods $n_{\max}$ is small, so only a
few per cent of samples qualify as anchors. Folding only through anchors is exact above the floor
(CR ≤ MES, so it holds for CR as well) and costs
$O(n_{\rm anchor}\,n_P\,n_{\rm tr})$ instead of $O(L\,n_P)$. In practice we restrict anchors to
local SES maxima (within ±D/2) and let the full-resolution refinement recover the remaining
sub-duration phase offset.

**Period sampling.** The FFA region is sampled at the FFA's natural resolution of one sample of
drift. The anchored region is uniform in $\ln P$ with
$\Delta\ln P=\alpha D/T$ ($\alpha=0.33$), i.e. at most $\alpha D$ of transit-centre drift across the
baseline.

**Peak picking (v4).** Distinct periodogram peaks are selected in decreasing order of the ranking
statistic. A row counts as the same peak as an already-chosen one when the transit-centre drift
over the baseline is under three durations, i.e. $|\Delta\ln P|<3D/T$ (capped at $|\Delta f|<2/T$).
Up to v3 we used a fixed window, $|\Delta f|<2/T$. At $P\sim300$ d that window covers ±30 % in
period, so unrelated stronger peaks hid real long-period planets.

**Robust (leave-one-out) ranking (v4).** At long periods a few strong single events, whether
systematics or a single deep dip, combine with noise into a "forest" of 3-transit ephemerides.
These reach CR ~ 10 and bury real multi-transit signals of similar MES. We therefore rank by

$$\mathrm{rCR}=\min\Big(\mathrm{CR},\;\frac{\sum_{k\ne k^*}N_k}{\sqrt{\sum_{k\ne k^*}\mathcal D_k}}\sqrt{\tfrac{n}{n-1}}\Big),
\qquad k^*=\arg\max_k \mathrm{SES}_k .$$

For $n$ equal events the second term equals MES exactly, so a consistent signal pays nothing. A
signal dominated by one event of $\mathrm{SES}_1$ with $n-1$ events near zero gets roughly
$\sqrt{n/(n-1)}\cdot\mathrm{noise}$. rCR is computed inside the anchored-folding kernel and is
used for peak selection and final candidate ordering. The reported CR and MES are unchanged.

**Alias de-duplication (v4).** Two candidates with $P_1/P_2\approx a/b$ ($a,b\le4$) are merged
only if one shares more than 55 % of its in-transit time with the other. Genuine aliases share at
least 50 %, and usually 100 %. A 3-event noise peak that shares one event (33 %) with a planet must
not absorb it.

**Duration–period coupling.** For a circular orbit,
$D\approx 13\,\mathrm{h}\,(P/365\,\mathrm d)^{1/3}(\rho_\star/\rho_\odot)^{-1/3}\sqrt{1-b^2}$.
A duration is searched only at periods where it is plausible for $\rho_\star$ within a factor 3 of
the catalogue value and $b\lesssim0.94$. This removes implausible trials, which reduces both cost
and false alarms.

## 5. Iterative removal of dominant signals

When the top candidate has CR ≥ 9, it is removed and the star is searched again, for up to 3
passes:

- **P ≤ 10 d** (pulsators, rotators, eclipsing binaries): subtract its *chunk-local* binned folded
  profile, with chunks of about 16 cycles and 1.5-cadence bins. This tracks quasi-periodic spot
  modulation. A transit at an unrelated period contributes at most about 1/16 of its depth to any
  single bin.
- **P > 10 d:** mask ±D around each transit.

**Sinusoid prewhitening (v4, `allium/prewhiten.py`).** The first short-period removal is followed
by iterative, per-quarter prewhitening:

1. Compute the Lomb–Scargle amplitude spectrum over 0.25–24 c/d, oversampled ×5.
2. Refine the highest peak.
3. Re-fit all selected sinusoids jointly by linear least squares.
4. Stop when the highest peak falls below 5× the median spectral amplitude, or after 30 terms.

This targets multi-mode coherent pulsators. A single folded profile cannot remove their
variability, and their power is too narrow-band for the locally-white band model of §2. A transit
train of depth $d$ and duty cycle $q$ puts at most about $2dq$ into any single harmonic. For a
signal that only becomes detectable after prewhitening, this is far below the stopping threshold.

On the 33 dev variable stars with expected MES > 10, recovery rose from 16 to 21; TPS recovers 23.

Candidates from earlier passes are discarded unless they were removed, because they can be aliases
of the removed signal.

After refinement, $P/2$ and $P/3$ are also tested. One of them is adopted if it raises MES (more
transits contribute signal) while keeping CR ≥ 0.5 CR(P).

## 6. Negative controls and false-alarm calibration

We follow DR25 (Coughlin 2017; Christiansen 2020):

- **Inverted** light curves: $x\to 2\,\mathrm{median}-x$ per quarter.
- **Season-preserving year-scrambled** light curves: the year blocks Q1–4, Q5–8, Q9–12 and
  Q13–16 are permuted. Every quarter keeps its season, so instrumental systematics survive while
  astrophysical periodicity is destroyed.

Any candidate declared on these is a false alarm. The false-alarm rate is the fraction of
negative-control light curves with at least one declared candidate. Thresholds are calibrated only
on dev-split negatives and then frozen for the blind split.

## 7. Vetter

A gradient-boosted tree classifier (LightGBM) uses [22 diagnostics](../allium/vet.py). These include

- consistency: χ²/dof, leave-one-out minimum MES, largest single-event fraction,
  fraction of positive single events
- odd/even depth significance
- the MES phase curve across the full orbit: secondary-to-primary ratio, strongest brightening,
  robust phase scatter and phase z-score
- transits near gaps or quarter edges, and number of seasons sampled
- duration relative to the circular-orbit expectation, and MES at D/2 and 2D
- local noise inflation, and the CR gap to the star's next candidate

Raw period and depth are excluded on purpose, so that the vetter cannot learn the injection prior.

Training data:

- positives: candidates ephemeris-matched to DR25 INJ1 injections (dev split)
- negatives: every candidate from inverted and scrambled dev light curves

Out-of-fold scores come from 5-fold cross-validation grouped by star. The [evaluation script](../scripts/evaluate.py)
selects an acceptance threshold on development controls for the requested false-alarm rate.
A control light curve counts once if any candidate passes both the score and CR cuts.
The [matched comparison](../results/dev_full_v4/dev_report_fa0.0013.md) used `--fa 0.0013` (one flag in 1,412 controls).
The [looser comparison](../results/dev_full_v4/dev_report_fa0.01.md) used `--fa 0.01` (14 flags in 1,412).

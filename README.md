# grid-edge-theft-detection

![ci](https://github.com/olamida/grid-edge-theft-detection/actions/workflows/ci.yml/badge.svg)

**Question:** on a distribution feeder with noisy meters and uncertain technical losses, which detection ideas find electricity theft and meter tampering, when do they stop working, and can the winner fit in a few hundred bytes on a smart meter? Simulation only, synthetic data, no real meters.

![Hero figure: detection rate by theft mechanism and detector (A), feeder-balance sensitivity to loss uncertainty and meter error (B), inspections needed to find thieves (C)](figures/fig_hero.png)

## At a glance

![Infographic summarising the grid-edge-theft-detection results](figures/infographic.png)

![Animation: Illustration of the 64-house, 6-thief synthetic case: one random draw versus the ranked order from the repo's results.](figures/anim_inspection.gif)

*Illustration of the 64-house, 6-thief synthetic case: one random draw versus the ranked order from the repo's results. Regenerate with `python experiments/make_media.py`.*

## Research context
Electricity delivered but not correctly metered or billed (non-technical loss) is a long-standing problem for distribution utilities: meters can be bypassed, tampered with or under-reporting. Utilities have limited inspection crews, so two questions matter in practice: *which* customers to visit, and *how reliable* a flag is when the feeder's own technical losses and the meters' accuracy are only known approximately. Smart-meter data makes both testable, but many reported detectors are evaluated on one theft pattern and without an explicit error budget. Surveys of AI-based non-technical-loss detection discuss these evaluation and data challenges (Glauner et al. 2017). This repo isolates three practical questions in a controlled synthetic setting: (1) how does a feeder energy balance degrade as loss uncertainty and meter error grow, (2) which theft mechanisms evade which detectors, and (3) how cheap can an on-meter detector be in memory and uplink traffic. I do not state any national loss figures here; none were measured in this work.

## Method
* **Synthetic feeders** (`src/gridedge/gen.py`): 60 customers, 42 days, 30-minute readings, four household/business archetypes with weekday/weekend shapes, a slow weather-like common component, noise and outages. The feeder-head meter sees true load plus technical loss `k·load²` (k uncertain by a configurable fraction) and a gain error; customer meters have per-meter gain errors.
* **Theft mechanisms** (`theft.py`), changing only what a meter *reports*, from day 14: constant under-reporting (30-70 %), zeroed hours (night or evening), intermittent bypass, profile flattening (lower energy and variance). Two stress cases are *not* among the four: flattening with daily energy exactly preserved, and mild constant under-reporting (5-15 %).
* **Detectors** (`detect.py`): (a) **feeder energy balance**: invert `L + kL² = head` to estimate customer energy and compare with the sum of reported readings, against a tolerance built from the assumed loss uncertainty and meter errors; (b) **per-meter z-scores** of daily log-energy against the meter's own history and against peers (frozen or rolling baseline); (c) **logistic regression (8-1) and a small MLP (8-8-1)** on eight engineered features, trained with NumPy on separate training feeders.
* **Integer inference** (`nn.py`, `cexport.py`): symmetric per-tensor post-training quantisation, int32 accumulators, int32 multiplier + shift requantisation, in the spirit of Jacob et al. (2018) but re-implemented here; an integer-only C version is generated and checked bit-exact against the Python reference when `clang` is present.
* **Localisation** (`localise.py`): random inspection, inspection ranked by detector score, and adaptive bisection over sub-feeders that each have a balance meter (a group-testing style search, after the pooled-test idea of Dorfman 1943). A textbook idea, not a new method.
* **Edge cost** (`edge.py`): uplink bytes per meter per day for four reporting policies. The 12-byte message framing is an **assumption**, not a measured radio stack.
* **Protocol:** disjoint seed sets: test 0-19, calibration 2000-2029 (thresholds only), training 1000-1039 (supervised models only). Detection rates are at a 1 % false-alarm threshold set on calibration feeders, and the realised false-alarm rate on test is reported. 95 % confidence intervals are across test feeders.

## Results
All numbers are copied from `results/*.csv` (20 test feeders, 6 thieves among 60 customers unless stated).

**E1, detection by mechanism (`e1_detection.csv`).**
| theft mechanism | z vs own history | z vs peers | logistic reg. | MLP float | MLP int8 | feeder balance (feeder-level) |
|---|---|---|---|---|---|---|
| constant fraction | 0.992 | 1.000 | 1.000 | 1.000 | 1.000 | 1.00 |
| hours zeroed | 0.675 | 0.875 | 1.000 | 1.000 | 1.000 | 0.90 |
| flatten, energy kept (stress) | 0.008 | 0.025 | 1.000 | 1.000 | 1.000 | 0.00 |
| constant 5-15 % (stress) | 0.133 | 0.383 | 0.233 | 0.292 | 0.283 | 0.05 |

1. **A detector that watches energy cannot see a thief who keeps the energy.** For flattening with daily energy preserved, the z-score AUCs are 0.489 (own history) and 0.505 (peers), i.e. chance, and the balance test detects 0.00. The supervised models detect 1.00 here, but they were trained on the *flattening* mechanism, whose variance signature this stress case shares, so this is not evidence they generalise to unseen mechanisms.
2. **Mild theft (5-15 %) is mostly missed by every detector at a 1 % false-alarm rate**: best 0.383 (z vs peers), MLP int8 0.283, balance 0.05; with the assumed-tolerance rule the balance test detects 0.0.
3. On clean feeders the tolerance rule raised no false alarm in 100 feeders (`e1_detection.csv`, row `none`).

**E2, how fast the feeder balance degrades (`e2_balance_sensitivity.csv`).** With the tolerance set from the true error budget, 6 constant-fraction thieves (about 4.9 % of energy) are detected in 20/20 feeders (rate 1.00) for loss uncertainty up to ±20 % and meter error up to 0.5 %, but the rate falls to 0.0-0.05 at 5 % meter error, and to 0.35 at ±100 % loss uncertainty with perfect meters. A *fixed* tolerance of 0.0216 gives false alarms of 0.30 at 5 % meter error for ±10 %, ±20 % and ±50 % loss uncertainty, while the matched tolerance never false-alarmed in this grid.

**E3, finding thieves with limited visits (`e3_localisation.csv`, 64 customers, 6 thieves).** Random inspection needs 54.1 site visits on average to find all six; ranking by the MLP needs 6.0 and by the peer z-score 6.55. Bisection with noise-free meters finds all six with 6.0 inspections and 44.9 sub-feeder reads; with baseline meter error and no loss uncertainty recall is 0.892 (0.25 false positives per feeder), with ±20 % loss uncertainty recall is 0.667, and with ±50 % it is 0.20. Bisection is only worth its reads when the balance error budget is small.

**E4, on-meter cost (`e4_quantisation.csv`, `e4_memory.csv`, `e4_uplink.csv`; 5 model seeds).** On the four main mechanisms the 8-1 MLP detects 1.00 at 8, 6, 5 and 4 bits, 0.992 at 3 bits and 0.258 at 2 bits (logistic regression: 1.00 at 3 bits, 0.628 at 2 bits). The 8-bit MLP has 72 weights, 113 B counted flash, 28 B counted inference RAM and 164 B counted feature-extractor state; the generated C matches the Python reference (`c_native_matches_python_reference = True`) and the Cortex-M4 object `.text` measured with clang is 290 B (object code of the scoring function only, not a linked firmware image). On the mild stress set, quantisation to 3 bits drops detection from 0.283 (float) to 0.0. Uplink per meter per day with the assumed 12 B framing: 672 B (one message per reading), 108 B (daily batch), 20 B (daily features), 0.047 B average (flags only), i.e. daily features are 0.185 of a daily raw batch.

## Limitations
* **All data is synthetic.** No real meter data, no real feeder topology, no real tamper signatures. Archetypes, theft models and noise levels are my assumptions, so absolute rates (many are 1.00) show that the mechanisms here are separable, not that real theft is.
* One feeder, one level of balance meter, single-phase energy only; no reactive power, voltage, phase imbalance, seasonality beyond a sine, holidays, or customer churn. The loss model is `k·load²` only.
* The supervised models see theft types in training that also appear in test; the stress cases test a shifted or weaker mechanism only partially (see Result 1).
* Thresholds assume a known 10 % prevalence mix on calibration feeders; real prevalence is unknown.
* The edge numbers are counted or compiled sizes (`.text`, state arrays), not measured on a meter; the 12 B framing and the per-reading size are assumptions; no energy per inference was measured.
* Group-testing localisation assumes a balance meter on every sub-feeder, which real networks rarely have.

## Reproduce
```bash
pip install numpy matplotlib pytest
PYTHONPATH=src python -m pytest -q tests              # 21 passed (the C bit-exactness test runs only if clang is installed)
for e in e1_detection e2_balance_sensitivity e3_localisation e4_quantisation; do python experiments/$e.py; done
python experiments/make_figures.py
```
Re-running the four experiments reproduced the seeded numerical results. The compiled object-size row depends on the clang version and may differ by a few bytes. Seeded; no network needed.

## How this connects
`tinyml-edge-lab` studies the same quantisation question (bit-width vs accuracy and footprint) on a different task; `iot-energy-lab` models the reporting-policy and battery trade-off that the uplink numbers here feed into. A hardware follow-up would run the integer detector on a real MCU and measure current with an energy profiler.

## References
* P. Glauner, J. A. Meira, P. Valtchev, R. State, F. Bettinger. "The Challenge of Non-Technical Loss Detection Using Artificial Intelligence: A Survey." *International Journal of Computational Intelligence Systems*, 2017. arXiv:1606.00626.
* M. Jokar, B. Arianpoo, V. C. M. Leung. "Electricity Theft Detection in AMI Using Customers' Consumption Patterns." *IEEE Transactions on Smart Grid*, 2016. Related work; not reproduced here.
* B. Jacob, S. Kligys, B. Chen, et al. "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference." CVPR, 2018. arXiv:1712.05877.
* R. Dorfman. "The Detection of Defective Members of Large Populations." *Annals of Mathematical Statistics*, 14(4), 1943.

## License
MIT.

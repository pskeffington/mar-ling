# How much Latin did Marcion know?

MAR-LING-002 research report

## Answer

The ancient evidence does not settle how much Latin Marcion had. Under the primary model, the probability that he had no functional Latin (L0) is 0.11, with a 95% interval of 0.00 to 0.70. The probability that he had commercial Latin or better (L2+) is 0.73, with an interval of 0.05 to 1.00.

These figures depend on assumptions the sources cannot check. If every assumption varies over its stated range, the limits for L2+ are 0.003 to 1.000.

| Level | Before the data | Estimate | 95% interval | Limits from the comparison group |
|---|---|---|---|---|
| No functional Latin (L0) | 0.30 | 0.11 | 0.00–0.70 | 0.00–0.54 |
| Elementary comprehension, exactly (L1) | 0.19 | 0.16 | 0.00–0.62 | 0.00–0.79 |
| Elementary comprehension or better (L1+) | 0.70 | 0.89 | 0.30–1.00 | 0.46–1.00 |
| Commercial Latin, exactly (L2) | 0.13 | 0.13 | 0.00–0.42 | 0.00–0.86 |
| Commercial Latin or better (L2+) | 0.51 | 0.73 | 0.05–1.00 | 0.21–0.93 |
| Literary Latin, exactly (L3) | 0.15 | 0.25 | 0.01–0.68 | 0.00–0.93 |
| Literary Latin or better (L3+) | 0.38 | 0.61 | 0.01–0.99 | 0.07–0.93 |
| Independent Latin composition (L4) | 0.23 | 0.36 | 0.00–0.94 | 0.00–0.71 |

None of these quantities is identified by the evidence alone. The estimates for L3 and L4 follow mainly from the starting assumption and from how uncertain people were coded.

## What the sources say about Marcion

- **Language.** No ancient source located says whether Marcion knew Latin. The words quoted from him are Greek: συνταλαίπωρον and συμμισούμενον (Tertullian, *Adversus Marcionem* 4.9.3). His book had a Greek title, *Antitheses*.
- **Origin.** Justin, Irenaeus, Rhodon and Tertullian all call him Pontic. Sinope first appears in Epiphanius, about 375, as a common story: ὡς πολὺς περὶ αὐτοῦ ᾄδεται λόγος (*Panarion* 42.1.3).
- **Occupation.** Rhodon calls him a sailor (ναύτης). Tertullian calls him a shipmaster (*nauclerus*). The two may not be independent.
- **Rome.** Irenaeus and Tertullian connect him with Rome, roughly between 140 and 165. Justin, writing there in the 150s, says he is still teaching but gives no place.
- **Roman post.** None is attested.

## The language environment

- **Sinope was two communities.** Strabo says Roman colonists held part of the city and its territory (12.3.11). Trajan calls it *colonia Sinopensis* (Pliny, *Epistulae* 10.91).
- **Public and private use differed.** Barat's counts for Sinope give 15 Latin and 9 Greek public texts. Private texts are 56 Greek, 8 Latin and 4 bilingual.
- **Trade did not require Latin.** Gaius says Greek contract wording was valid between Romans who understood it (*Institutiones* 3.93). Menelaos of Keramos, a ship's master, wrote his own acknowledgement in Greek at Puteoli in AD 38 (TPSulp 78).
- **Some legal acts did.** Legacies written in Greek were invalid (Gaius 2.281).
- **Black Sea seafarers used both.** Arrian saw Latin and Greek dedications at Leuke about AD 131.
- **Living in Rome did not guarantee Latin.** Plutarch says he had no leisure to practise it there. Justin kept a Latin document intact but seems to have misread a Latin inscription.

## The comparison group

The group has 28 documented people: 16 with some evidence about their Latin and 12 with none. Nobody was invented, and missing evidence is treated as missing.

Only 8 can be placed on either side of L2: 6 at or above it and 2 below. The two below are known only because Claudius took away their citizenship. That shows the main problem: Latin skill and its absence were recorded for different reasons.

No comparison person is both a shipper and an author, so Marcion is an extrapolation.

## Results by model

| Model | P(L0) | P(L2+) | 95% interval for P(L2+) |
|---|---|---|---|
| E. Observation model (primary) | 0.11 | 0.73 | 0.05–1.00 |
| E. Observation model, interval likelihood | 0.09 | 0.76 | 0.05–1.00 |
| C. Ordinal | 0.07 | 0.76 | 0.28–0.99 |
| C. Ordinal, interval likelihood | 0.04 | 0.84 | 0.39–0.99 |
| C. Hierarchical | 0.10 | 0.70 | 0.23–0.98 |
| C. Hierarchical, interval likelihood | 0.07 | 0.76 | 0.29–0.99 |
| B. Logistic (8 people) | not estimated | 0.83 | 0.31–1.00 |
| A. Evidence aggregation, even prior | not estimated | 0.76 | 0.15–1.00 |
| D. Dependency network | not estimated | 0.87 | 0.54–0.99 |

See `figures/model_comparison.png`. The models agree broadly because they share the same few people and similar starting assumptions. Their agreement is not independent confirmation.

The primary estimate builds up as follows: 0.50 at the start, 0.63 after adding the comparison group, 0.76 after adding Marcion's circumstances, and 0.73 after allowing for uneven records and the silence about his Latin.

### Do the predictors help?

| Model | Held-out log score | Difference from no predictors (± s.e.) |
|---|---|---|
| ordinal, five predictors | -8.04 | +0.31 ± 0.45 |
| hierarchical | -8.29 | +0.06 ± 0.32 |
| intercept only | -8.35 | +0.00 ± 0.00 |
| observation | -8.41 | -0.07 ± 0.41 |
| neutral guess | -10.12 | -1.77 ± 0.86 |

No set of predictors measurably improves on none. The step from 0.63 to 0.76 therefore has no demonstrated predictive support.

## What moves the answer

| Change | P(L0) | P(L2+) |
|---|---|---|
| Primary model | 0.11 | 0.73 |
| Each level up makes surviving evidence 2.7 times likelier (odds) | 0.34 | 0.31 |
| 1.6 times likelier | 0.19 | 0.53 |
| No effect | 0.08 | 0.77 |
| 0.6 times as likely | 0.02 | 0.91 |
| 0.37 times as likely | 0.00 | 0.97 |
| Only people active AD 50–200 | 0.22 | 0.53 |
| AD 50–200 only, evidence 1.6 times likelier per level | 0.23 | 0.44 |
| Lycian envoy removed | 0.14 | 0.66 |
| Roman office-holders removed | 0.11 | 0.69 |
| Prior P(L0) = 0.8 | 0.27 | 0.62 |
| Favourable prior | 0.06 | 0.84 |
| Author predictor removed | 0.17 | 0.62 |
| Epiphanius removed (Sinope) | 0.11 | 0.73 |
| Rhodon and Tertullian removed | 0.11 | 0.72 |

**Uneven survival of evidence matters most.** It accounts for 72% of the variance in P(L2+). The direction is plausible (people who used Latin leave Latin documents) but its size is unknown.

**Dates come next.** Restricting the group to AD 50–200 leaves 23 people and lowers L2+ to 0.53. It removes three of the six proficient people.

**The testimony about Marcion hardly matters.** Removing any one witness changes L2+ by 0.01 or less.

## Hypotheses

| Hypothesis | Level | Primary estimate | Range across models | Compatible with the evidence? |
|---|---|---|---|---|
| H01 Greek only | L0 | 0.11 | 0.04–0.11 | Compatible. His quoted words are Greek and no source mentions Latin; Greek contracts were valid and a shipmaster could transact in Greek at Puteoli. |
| H02 elementary Latin | L1 | 0.16 | 0.11–0.20 | Compatible. Matches what is documented for Justin and Lucian at the low end. |
| H03 commercial Latin | L2 | 0.13 | 0.09–0.19 | Compatible. Matches C. Novius Eunus and the fleet soldier Terentianus; no source states it of Marcion. |
| H04 substantial bilingual skill | L3+ | 0.61 | 0.52–0.74 | Compatible but unsupported. The documented cases are authors and office-holders. |
| H05 literary composition | L4 | 0.36 | 0.15–0.36 | Compatible only in the sense that nothing excludes it. No Latin work by Marcion is attested. |
| H06 bilingual associates | any | not estimable | – | Compatible with every level. No source names an interpreter or translator, so no probability is given. |

## Tipping points

| Claim | What would have to hold |
|---|---|
| P(L0) > 0.5 | Each level up multiplies the odds of surviving evidence by about 5.5 or more, or new evidence favours L0 by a factor of 8.1. |
| P(L2+) > 0.9 | Each level up lowers the odds of surviving evidence to about 0.64 of their value, or new evidence favours L2+ by a factor of 3.3. |
| P(L3+) > 0.5 | True in the primary model, but it fails once the factor per level exceeds about 1.2. It also fails for AD 50–200 only. |

P(L2+) itself drops below 0.5 once the factor exceeds about 1.8, or 1.4 for AD 50–200 only.

## The preliminary benchmark

The arithmetic replicates: combined ratios of 1.584, 7.28 and 25.92, giving 0.61, 0.88 and 0.96 from an even prior.

| Evidence group | Benchmark: conservative / central / strong | From the data: median | 95% interval | Draws below 1 |
|---|---|---|---|---|
| Roman colonial exposure | 1.1 / 1.4 / 1.8 | 1.16 | 1.00–3.84 | 0% |
| Shipping and trade | 1.2 / 2 / 3 | 1.03 | 0.12–85 | 49% |
| Education and authorship | 1 / 1.3 / 1.6 | 2.08 | 0.49–175 | 19% |
| Rome residence | 1.2 / 2 / 3 | 2.03 | 0.34–386 | 26% |
| All four combined | 1.584 / 7.28 / 25.92 | 9.85 | 0.29–26,290 | 12% |

- **Defensible in direction, not in precision.** The benchmark's range of 1.6 to 25.9 is far narrower than the data allow.
- **Shipping has no support here.** The benchmark gives it 2.0. The data give a median of 1.03, with 49% of draws below 1.
- **It leaves out evidence against Latin.** The absence of a Roman post has a median ratio of 0.90. Silence about his Latin is assumed to have 0.74.
- **Dependence is mild for the four groups** (exponent 0.94). It worsens to 0.78 if wealth and travel are counted as well.
- **Reaching 0.9** in the central case needs a prior of at least 0.55 and full independence.

See `figures/probability_heatmap.png` for the full grid.

## What would reduce the uncertainty

Current uncertainty about the five levels is 2.18 bits, out of a maximum of 2.32.

| New evidence | Expected gain |
|---|---|
| 5 more comparable people whose level is known | 0.48 bits about the level |
| 25 more | 0.64 bits about the level |
| Knowing how strongly skill affected survival of evidence | 0.34 bits about the level |
| A direct statement about Marcion's Latin, 90% reliable | 0.43 of 0.84 bits about L2+ |
| Settling whether he came from Sinope | None (less than 0.001 bits) |

## Departures from the assignment

- Five predictors were fitted, not twelve, because only 8 people can be classified.
- An extra folder, `models/observation/`, holds Model E.
- The sampler was written for this archive because PyMC and Stan were not available.
- Some comparison people fall outside AD 50–200. Results without them are reported.

## Sources

Ancient sources are listed in `research/primary_source_register.csv` and `data/historical_population.csv`, with the page where each wording was read. Inscription counts come from Barat (2016), Katsari and Mitchell (2008), Gatzke (2013) and the milestone chapter cited in `data/linguistic_inscriptions.csv`.

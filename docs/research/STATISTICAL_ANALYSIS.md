# Statistical analysis

* **Unit.** The product. Intervals are 95 % percentile bootstraps over products (2,000 draws; 1,000 for the post-hoc
  backbone comparison), paired between methods, with the SR@5 threshold re-estimated in every draw and averaged over
  three seeds. Images of one product are not independent and are never resampled as if they were.
* **Registered tests** (tag `protocol-v2-frozen-method`, scored once, tag `final-scores-v1`): C1 and C2. Both intervals
  exclude 0. C2's comparator was changed before scoring, for the reason given in the protocol.
* **Post hoc** (after seeing the scores): FINAL-BH, FINAL-W, the comparison with AnomalyCLIP's matching weights, all
  per-product analysis. No multiplicity correction is applied to them; they are labelled in the paper.
* **Against the original comparator of C2** (20 held-out products) the blind threshold is not closer to 5 % on average:
  -2.9 points [-3.9, +2.3].
* **Seeds.** SD over three seeds is reported in the main table. It covers initialisation, order and folds, not the
  choice of products.
* **Development.** About 50 head configurations (folds and baselines included) were tried on 40 products (`EXPERIMENT_LEDGER.csv`); development numbers are
  optimistic and appear in the paper only for the motivation, the backbone table and negative results.

# Failure analysis, U-SSN-B on the 48 locked products

`analysis/failures.py` writes `results/final/per_product.csv` (mean of three seeds).

* **Offset.** The mean normal score of a product correlates with its FPR at the source threshold (r = 0.59).
  Highest: `boost_converter_module` (+0.68, 20 % FPR). Lowest: `ceramic_wave_filter` (-0.85): AUROC 0.94, but recall
  1.5 % without target images and 75 % with five.
* **Missed products.** Five products have recall below 10 % without target images, none with five.
* **Weak ranking.** `jam_jar_model` (AUROC 0.57), `insect_metal_parts` (0.59) and `circular_aviation_connector` (0.61)
  cannot be repaired by calibration. AnomalyVFM is weak on them too (0.69, 0.73, 0.63); over all products the two
  AUROC values correlate at 0.71, so part of the difficulty is in the products or their labels.
* **Against AnomalyVFM.** U-SSN-B has the higher AUROC on 38 of 48 products of this camera set-up.
* **Set-up shift.** On Real-IAD, VisA, BTAD and MVTec AD the AUROC is 3 to 7 points below AnomalyVFM.
* **Threshold bias.** The threshold is set on single heads and used on their mean, whose scores spread less. One head
  gives 2.2-2.8 % FPR, the mean 1.0-1.6 %. The rest of the undershoot is unexplained.

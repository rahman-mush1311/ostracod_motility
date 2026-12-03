<div align="center">

# Interpretable Motility Classification of Microscopic Aquatic Organisms from Video-Derived Trajectories

**Mushfika Sharmin Rahman · Greg Hamerly**
Baylor University · ICMLA 2026

[📄 Paper (IEEE Xplore)](https://ieeexplore.ieee.org/document/11760912)

</div>

## Why this matters

Zebra and quagga mussels (*Dreissena*) are invasive freshwater mussels in North America. They spread fast, attach to any hard surface, costing millions in maintenance and harming native ecosystems. Catching them early, at the larval stage, is key to controlling an outbreak.

<table>
  <tr>
    <td align="center"><img src="assets/quagga_mussles.png" height="160"></td>
    <td align="center"><img src="assets/zebra_mussles_rock.png" height="160"></td>
    <td align="center"><img src="assets/quagga mussles pipe.png" height="160"></td>
  </tr>
  <tr>
    <td align="center">Quagga mussel</td>
    <td align="center">Zebra mussels covering a rock</td>
    <td align="center">Quagga mussels on a pipe after 2, 4 and 6 months (Lake Mead, NV)</td>
  </tr>
</table>

<sub>Photos: TODO add source for each image.</sub>

### Automatic Monitoring Pipeline

Automated monitoring can already detect, classify and track organisms from images. However, these methods only inform us about the presence but not about their motility or viability.

<p align="center">
  <img src="assets/why_motility_matters.jpg" width="900">
</p>
<p align="center"><sub>Automated monitoring pipeline for invasive species.</sub></p>

#### Our Research Focuses on


> **Can we reliably distinguish active swimming from passive drifting using only video-derived tracked trajectories without any external flow sensor?**

**Input:** a tracked object, given as a sequence of pixel positions over time, $O = \{(x_i, y_i, t_i)\}_{i=1}^{N}$

**Output:** one label per trajectory, **motile** (active swimming) or **non-motile** (passive drift with the water flow)

<table>
  <tr>
    <td align="center"><img src="assets/motile_trajectory.png" width="400"></td>
    <td align="center"><img src="assets/nonmotile_trajectory.png.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>Motile</b>: week-old ostracod swimming against and across the flow</td>
    <td align="center"><b>Non-motile</b>: day-old ostracod drifting with the flow</td>
  </tr>
</table>

## Models

The same tracked trajectory is turned into three different representations, each with its own classifier:

<p align="center">
  <img src="assets/modeling_overview.png" width="850">
</p>

| Representation | Model |
|---|---|
| Local motion vectors (2D / 6D) | Grid Gaussian (Bayesian, Outlier) 
| Global summary vector (23 features) | RBF-SVM 
| Displacement sequence (padded T × 2) | LSTM 

## Results

Test-set performance over 5 repeated 80/20 splits (mean ± std):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 2D Bayesian | 0.85 ± 0.01 | 0.84 ± 0.01 | 0.72 ± 0.03 | 0.78 ± 0.02 |
| 2D Outlier | 0.83 ± 0.02 | 0.86 ± 0.03 | 0.68 ± 0.06 | 0.77 ± 0.04 |
| 6D Bayesian | 0.90 ± 0.01 | 0.89 ± 0.02 | 0.84 ± 0.03 | 0.86 ± 0.02 |
| 6D Outlier | 0.89 ± 0.02 | 0.92 ± 0.01 | 0.81 ± 0.03 | 0.86 ± 0.02 |
| **SVM** | **0.97 ± 0.01** | **0.96 ± 0.02** | **0.97 ± 0.02** | **0.96 ± 0.01** |
| LSTM | 0.96 ± 0.01 | 0.94 ± 0.03 | 0.96 ± 0.02 | 0.95 ± 0.01 |

### Is grid structure effective in capturing motion?

<p align="center">
  <img src="assets/grid_displacement_stats.png" width="700">
</p>
<p align="center"><sub>Per-cell displacement distributions on a 5×5 grid: motile (green) vs. non-motile (red). The distributions differ from cell to cell, which is why the model fits a separate Gaussian in each cell instead of one global one.</sub></p>

### What motion features drive motility?

<p align="center">
  <img src="assets/feature_stat_tests.png" width="700">
</p>
<p align="center"><sub>Statistical separation between motile and non-motile trajectories for each motion feature (t-test / Mann–Whitney U).</sub></p>

**Motility is driven more by how variable and irregular the movement is than by how far an object moves.**

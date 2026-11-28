# Anomaly detection with Negative Learning

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21%20%2F%20Keras%203-FF6F00?logo=tensorflow&logoColor=white)
![Datasets](https://img.shields.io/badge/data-MNIST%2C%20Fashion--MNIST-555)
![Tested](https://img.shields.io/badge/tested-smoke%20run-2ea44f)
![License](https://img.shields.io/badge/license-MIT-blue)

## Abstract
Autoencoders are widely used for anomaly detection: trained to reconstruct normal data, they reconstruct unusual inputs poorly, and the reconstruction error serves as an anomaly score. In practice, however, they often generalise well enough to reconstruct anomalies too, and in the semi-supervised setting the few labelled anomalies that are available are usually left out of training. This project studies **Negative Learning** (Munawar et al., 2017), which uses those labelled anomalies explicitly. Training alternates two phases on the same weights: a positive phase that minimises the reconstruction error on normal data, and a negative phase that maximises it on the known anomalies, so that the model learns to reconstruct only the normal distribution. The method is first reproduced on MNIST, where it raises the ROC-AUC from 0.771 for a standard autoencoder to 0.966, and then evaluated on Fashion-MNIST with the few-anomaly protocol of Angiulli, Fassetti and Ferragina (2023): each class in turn is taken as normal and each other class as the known anomaly, with 8 to 128 labelled anomalies, for a total of **450 training runs**, followed by 270 more on the size of the latent space. With only **8 labelled anomalies**, the mean ROC-AUC ranges from about **0.80 to 0.99** depending on the normal class, on a test set that also contains anomaly types never seen in training. The size of the latent space matters little on average, and the few failures happen when the labelled anomalies closely resemble the normal class, such as sandals for ankle boots.

**Keywords:** anomaly detection, autoencoders, negative learning, semi-supervised learning, TensorFlow, Keras

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/nl-training-dark.svg">
  <img alt="Training on a real MNIST run: in the positive phase the autoencoder learns to rebuild the normal digit 8 well; in the negative phase the same network learns to rebuild 100 labelled anomalies (1, 3, 5, 9) badly; the two phases alternate 200 times" src="assets/nl-training-light.svg" width="900">
</picture>
</p>
<p align="center"><sub>A real run on MNIST with the normal digit 8: one autoencoder learns to rebuild the 8s well and the labelled anomalies badly. At test time its reconstruction error is the anomaly score (see the second figure, in section 3).</sub></p>

## Contents
- [How it works](#how-it-works)
- [Experiments and results](#experiments-and-results)
- [Run it](#run-it)
- [What was verified and fixed](#what-was-verified-and-fixed)
- [Repository structure](#repository-structure)
- [References](#references)

## How it works
The same weights θ are trained with two opposite objectives ([Munawar et al., 2017](https://arxiv.org/abs/1708.08985)):

| Phase | Data | Objective | In the code |
|---|---|---|---|
| **Positive** | normal examples X | minimise the MSE between x̂ and x | `MeanSquaredError`, 1 epoch, batch 50 |
| **Negative** | labelled anomalies Y | **maximise** the MSE between ŷ and y | [`CustomNegativeLoss`](src/custom_negative_loss.py) (−MSE), 15 epochs, batch 8 |

```
positive_learning(X)
repeat 200 times:
    negative_learning(Y)
    positive_learning(X)
anomaly score(x) = ||x − AE(x)||²
```
The model is a shallow autoencoder (Dense 784 → latent with ReLU, then Dense → 784 with sigmoid) trained with Adam. The training loop is in [`negative_AE.py`](src/negative_AE.py).

## Experiments and results
**Setting (semi-supervised).** Training uses all the images of one *normal* class plus a handful of labelled anomalies. The test set is the full original test set, so it also contains **anomaly types never seen during training**. The protocol follows [Angiulli, Fassetti & Ferragina (2023)](https://arxiv.org/abs/2305.10464).

### 1. How many labelled anomalies are needed? (Fashion-MNIST)
- Every normal class *k* is paired with every other class *i* as the known anomaly, with 8, 16, 32, 64 or 128 labelled anomalies (latent size 500).
- That makes 10 × 9 × 5 = **450 training runs**. Each cell below averages the 9 runs of one normal class, one per anomaly class.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/auc-anomalies-dark.svg">
  <img alt="Heatmap of mean ROC-AUC by normal class and number of labelled anomalies: from 0.796 (Shirt) to 0.991 (Sneaker) with 8 anomalies; Ankle boot drops from 16 anomalies on, Sneaker and Shirt at 128" src="assets/auc-anomalies-light.svg" width="640">
</picture>
</p>

- With 8 labelled anomalies the mean AUC goes from **0.796** (Shirt) to **0.991** (Sneaker).
- **Eight labelled anomalies are already enough.** Averaged over all classes, the AUC is 0.921 with 8 anomalies and 0.922 with 64. A badly reconstructed anomaly weighs heavily in the loss, so a few anomalies are not drowned out by the normal data.
- **More anomalies can hurt when they look like the normal class.** 6 of the 450 runs fell below 0.75, all with a known anomaly very similar to the normal class:
  - *Ankle boot* with *Sandal* as the anomaly, from 16 anomalies on (AUC 0.54–0.61);
  - with 128 anomalies, *Sneaker* with *Sandal* (0.28) and *Shirt* with *Coat* (0.46).

  Pushing the error up on many sandals probably also spoils the reconstruction of the other shoes.

### 2. How big should the latent space be? (Fashion-MNIST)
- 8 labelled anomalies, latent size 10, 50 or 100: another 10 × 9 × 3 = **270 runs**. Size 500 comes from experiment 1.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/auc-latent-dark.svg">
  <img alt="Heatmap of mean ROC-AUC by normal class and latent size 10, 50, 100, 500: differences are small; Shirt is best with 10, Bag with 500" src="assets/auc-latent-light.svg" width="640">
</picture>
</p>

- **The size matters little on average**: over all classes the mean AUC is 0.920 with 10, 0.923 with 50, 0.923 with 100 and 0.921 with 500.
- For 7 of the 10 classes, 500 is no better than a smaller size. The largest effects go in opposite directions: *Shirt* works best with 10 (0.833, against 0.796 with 500), *Bag* with 500 (0.917, against 0.866 with 10).
- **50–100** is a safe default, as the report concludes, but the best size depends on the class.

All 720 AUC values are in [`data/fashion_mnist_auc.csv`](data/fashion_mnist_auc.csv), one row per run.

### 3. What does Negative Learning change? (MNIST)
Same setting as the report's MNIST experiment: normal digit 8, 25 labelled anomalies of each of 1, 3, 5 and 9 (seed 35), latent size 500, 200 alternations. As a reference, the same autoencoder is trained on the normal digit only, for the same 201 epochs. Test set: the 10,000 MNIST test images, 974 of them 8s.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/nl-test-dark.svg">
  <img alt="Three steps. 1: autoencoder A is trained on the eights only, autoencoder B on the eights plus 100 labelled anomalies. 2: both rebuild the same new test images; A rebuilds anomalies almost intact, so 3 of 8 anomalies stay below its alarm threshold, while B destroys them and finds all 8. 3: on the whole test set, with 5% false alarms on the eights, A finds 48% of the anomalies and B 84%" src="assets/nl-test-light.svg" width="900">
</picture>
</p>

| Model | anomalies found at 5% false alarms | seen types (1, 3, 5, 9) | unseen types (0, 2, 4, 6, 7) | AUC |
|---|---:|---:|---:|---:|
| A: standard autoencoder | 47.9% | 25.6% | 66.0% | 0.771 |
| **B: Negative Learning** | **84.4%** | **91.3%** | **78.8%** | **0.966** |

*Anomalies found*: share of the 9,026 anomalous test images whose error is above the alarm threshold, set so that only 5% of the normal eights raise an alarm (A: error 2.1, B: error 25.1). *AUC*: the same comparison over all possible thresholds (1 = perfect, 0.5 = chance).

- **The standard autoencoder rebuilds anomalies too.** It generalises well enough to redraw other digits, so a 3 or a 5 comes out almost intact and its error is barely higher than an 8's. In the figure, a 1 even gets a lower error (0.5) than both eights.
- **Negative Learning destroys the anomalies it was shown**: they come out as "negatives" of the input. Their median error is 232, against 9.6 for normal digits.
- **Unseen anomaly types** fall in between (median error 50.6). Most still score well above normal digits, but this part varies between runs: in the run shown in the report, some 2s and 4s were rebuilt almost perfectly.

[`scripts/compare_standard_ae.py`](scripts/compare_standard_ae.py) reproduces this table in about 10 minutes on a laptop CPU.

> [!TIP]
> The method has two limits: it behaves inconsistently on anomalies never seen in training, and it can collapse when the known anomalies look like the normal class. An **adaptive schedule** that balances negative and positive iterations is the natural next step.

<sub>Compute: experiment 1 took about 100 h on a CPU, reduced to about 10 h by running in parallel on Kaggle. Experiment 2 went from about 30 h to about 3 h.</sub>

## Run it
```bash
pip install -r requirements.txt
cd src

python application.py --experiment mnist                                  # qualitative MNIST run
python application.py --experiment num-anomalies --normal-classes 0 1    # experiment 1, classes Top and Trouser
python application.py --experiment latent                                 # experiment 2, all classes
python application.py --experiment latent --total-eps 1 --negative-eps 1 --normal-classes 0   # 1-minute smoke test
```
- MNIST and Fashion-MNIST are downloaded automatically by Keras.
- Results go to `results/`: one CSV of AUC values per normal class, the loss histories and the ROC plots.
- [`visualization.py`](src/visualization.py) draws the AUC (mean ± std), loss and reconstruction plots from them.

## What was verified and fixed
All three experiments run end to end with **Python 3.10, TensorFlow 2.21 (Keras 3) and NumPy 2.2**. A quick run with 1 iteration already gives an AUC of 0.907 for *Top vs Trouser*, against 0.91 in the report.

> [!IMPORTANT]
> Compared with the course submission:
> - The code now has a **command-line interface**: experiment, output folder, epochs, classes.
> - **Three fixes** were needed:
>   1. `launch()` returns four values but was unpacked into two;
>   2. the latent-size experiment passed integers where lists were expected;
>   3. the ragged loss lists must be saved as an object array with NumPy ≥ 1.24.
> - The temporary weights file now has the `.weights.h5` suffix, which Keras 3 requires.

## Repository structure
```
src/
  application.py            experiments (CLI)
  negative_AE.py            training loop with positive / negative phases
  custom_negative_loss.py   negative loss (−MSE)
  AE_architectures.py       shallow / deep / convolutional / PCA autoencoders *
  create_dataset.py         one-vs-many / one-vs-all splits of MNIST, Fashion-MNIST, CIFAR-10 *
  visualization.py          AUC (mean ± std), loss and reconstruction plots
scripts/compare_standard_ae.py  MNIST: Negative Learning vs a standard autoencoder (table in section 3)
data/fashion_mnist_auc.csv  ROC-AUC of all 720 runs of the original experiments
docs/report_it.pdf          full project report (Italian, 32 pages)
assets/                     figures used in this README
```
\* based on material provided by the course.

## References
- A. Munawar, P. Vinayavekhin, G. De Magistris. [*Limiting the Reconstruction Capability of Generative Neural Network using Negative Learning*](https://arxiv.org/abs/1708.08985). IEEE MLSP 2017.
- F. Angiulli, F. Fassetti, L. Ferragina. [*Reconstruction Error-based Anomaly Detection with Few Outlying Examples*](https://arxiv.org/abs/2305.10464). arXiv 2023.

## Author
**Silvio Raso** ([@codingsr-01](https://github.com/codingsr-01))

Project for *Machine and Deep Learning* (Prof. Fabrizio Angiulli, Dr. Luca Ferragina), MSc in Computer Engineering, University of Calabria, A.Y. 2022/23. `create_dataset.py` and `AE_architectures.py` are based on material provided by the course.

## License
[MIT](LICENSE), for the original code of this repository.

# Anomaly detection with Negative Learning

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21%20%2F%20Keras%203-FF6F00?logo=tensorflow&logoColor=white)
![Datasets](https://img.shields.io/badge/data-MNIST%2C%20Fashion--MNIST-555)
![Tested](https://img.shields.io/badge/tested-smoke%20run-2ea44f)
![License](https://img.shields.io/badge/license-MIT-blue)

## Abstract
Autoencoders are widely used for anomaly detection: trained to reconstruct normal data, they reconstruct unusual inputs poorly, and the reconstruction error serves as an anomaly score. In practice, however, they often generalise well enough to reconstruct anomalies too, and in the semi-supervised setting the few labelled anomalies that are available are usually left out of training. This project studies **Negative Learning** (Munawar et al., 2017), which uses those labelled anomalies explicitly. Training alternates two phases on the same weights: a positive phase that minimises the reconstruction error on normal data, and a negative phase that maximises it on the known anomalies, so that the model learns to reconstruct only the normal distribution. The method is first reproduced on MNIST and then evaluated on Fashion-MNIST with the few-anomaly protocol of Angiulli, Fassetti and Ferragina (2023): each class in turn is taken as normal and each other class as the known anomaly, with 8 to 128 labelled anomalies, for a total of **450 training runs**, followed by a study of the latent-space size. With only **8 labelled anomalies**, the mean ROC-AUC ranges from about **0.80 to 0.99** depending on the normal class, on a test set that also contains anomaly types never seen in training. A latent space of 50 to 100 units works best for most classes.

**Keywords:** anomaly detection, autoencoders, negative learning, semi-supervised learning, TensorFlow, Keras

<p align="center"><img alt="MNIST reconstructions: normal digits reconstructed well, anomalies destroyed" src="assets/mnist_reconstructions.png" width="760"></p>

## Contents
- [How it works](#how-it-works)
- [Experiments and results](#experiments-and-results)
- [Run it](#run-it)
- [What was verified and fixed](#what-was-verified-and-fixed)
- [Repository structure](#repository-structure)
- [References](#references)

## How it works
<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/negative-learning-dark.svg">
  <img alt="Training alternates a positive phase on normal data (minimise reconstruction error) and a negative phase on anomalies (maximise it); at test time the reconstruction error is the anomaly score" src="assets/negative-learning-light.svg" width="820">
</picture>
</p>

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
- That makes 10 × 9 × 5 = **450 training runs**.
- Each plot shows the mean ± std ROC-AUC over the 9 anomaly classes.

![AUC vs number of anomalies](assets/auc_vs_num_anomalies.png)

- The mean AUC goes from **≈ 0.80** (Shirt) to **≈ 0.99** (Trouser, Sneaker).
- **Eight labelled anomalies are already enough.** A badly reconstructed anomaly weighs heavily in the loss, so a few anomalies are not drowned out by the normal data.
- For most classes the AUC grows slightly with more anomalies. Sneaker and Shirt drop at 128, with high variance.

### 2. How big should the latent space be? (Fashion-MNIST)
- 8 labelled anomalies, latent size 10, 50, 100 or 500;
- 10 × 9 × 4 configurations.

![AUC vs latent size](assets/auc_vs_latent_dim.png)

- For 6 of the 10 normal classes, the AUC stays flat or gets worse at 500.
- **50–100** is the best trade-off for most classes.

### 3. What does the network actually do? (MNIST, figure at the top)
- **Normal digits** (the 8s) are rebuilt faithfully.
- **Anomalies used in training** are turned into "negatives" of the input, which gives a high error, as intended.
- **Anomalies never seen in training** behave inconsistently: many get a high error, but some (e.g. 2s and 4s) are rebuilt almost perfectly.

> [!TIP]
> The inconsistent behaviour on unseen anomalies is the method's main limit. An **adaptive schedule** that balances negative and positive iterations is the natural next step.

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
- [`visualization.py`](src/visualization.py) turns them into the plots above.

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

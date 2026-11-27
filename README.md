# Reconstruction-error anomaly detection with Negative Learning

Autoencoders are a standard tool for anomaly detection: train on normal data only, then flag the inputs they reconstruct badly. The usual practice is to **throw away** the few labelled anomalies that are available. This project does the opposite. It uses them for **Negative Learning**: alternating training phases teach the autoencoder to reconstruct normal data and to *fail* on anomalies, so that the reconstruction error separates them better.

The method of [Munawar et al. (2017)](https://arxiv.org/abs/1708.08985) is reimplemented in TensorFlow/Keras and evaluated with the protocol of [Angiulli, Fassetti & Ferragina (2023)](https://arxiv.org/abs/2305.10464) on MNIST and Fashion-MNIST.

![MNIST reconstructions](assets/mnist_reconstructions.png)
<sub>MNIST, normal class 8, 25 labelled anomalies from each of 1, 3, 5, 9. Normal digits are reconstructed faithfully, and the anomalies used for negative training are not. Classes never seen in training are the open problem: some (2, 4) are still reconstructed well.</sub>

## Method
Each training phase uses a different loss on the same weights θ:

| Phase | Data | Objective |
|---|---|---|
| Positive learning | normal examples X | minimise the MSE between x̂ and x |
| Negative learning | labelled anomalies Y | **maximise** the MSE between ŷ and y, implemented as the loss −MSE ([`custom_negative_loss.py`](src/custom_negative_loss.py)) |

```
positive_learning(X)                    # 1 epoch, batch 50
repeat total_eps times (200):
    negative_learning(Y)                # 15 epochs, batch 8
    positive_learning(X)                # 1 epoch, batch 50
anomaly score = ||x - AE(x)||²
```
The model is a shallow autoencoder (Dense 784 → latent, ReLU → Dense 784, sigmoid) trained with Adam ([`negative_AE.py`](src/negative_AE.py)).

## Experiments and results

**Setting.** This is semi-supervised. The training set contains all the examples of one normal class plus a handful of labelled anomalies. The test set is the full original test set, so it also contains **anomaly types never seen during training**.

### 1. Sensitivity to the number of labelled anomalies (Fashion-MNIST)
For every normal class *k* and every other class *i* used as the known anomaly, we train with 8, 16, 32, 64 or 128 labelled anomalies (latent size 500) and measure the ROC-AUC. That is 10 × 9 × 5 = **450 training runs**. The plots show the mean ± std over the 9 anomaly classes.

![AUC vs number of anomalies](assets/auc_vs_num_anomalies.png)

- The mean AUC ranges from **≈ 0.80** (Shirt) to **≈ 0.99** (Trouser, Sneaker).
- **Eight labelled anomalies are already enough** for a high AUC. A single badly reconstructed anomaly weighs heavily in the loss, so the few anomalies are not drowned out by the normal data.
- For most classes the AUC grows slightly with more anomalies. Sneaker and Shirt drop at 128, with high variance.

### 2. Sensitivity to the latent-space size (Fashion-MNIST)
With 8 labelled anomalies and a latent size of 10, 50, 100 or 500 (10 × 9 × 4 configurations):

![AUC vs latent size](assets/auc_vs_latent_dim.png)

- For 6 of the 10 normal classes, the AUC stays flat or gets worse at a latent size of 500.
- A latent size of **50–100** is the best trade-off for most classes.

### 3. Qualitative analysis (MNIST)
This is the figure at the top. Training anomalies are reconstructed as "negatives" of the input. On the test set the behaviour is inconsistent: many anomalies get a high reconstruction error, but some (e.g. digits 2 and 4) are reconstructed almost perfectly, and the same class can go either way from sample to sample. A natural next step is an **adaptive schedule** that balances negative and positive iterations.

<sub>Compute: experiment 1 took about 100 h on a CPU, reduced to about 10 h by running in parallel on Kaggle. Experiment 2 went from about 30 h to about 3 h.</sub>

## How to run
```bash
git clone https://github.com/codingsr-01/negative-learning-anomaly-detection.git
cd negative-learning-anomaly-detection
pip install -r requirements.txt
cd src

python application.py --experiment mnist                                  # qualitative MNIST run
python application.py --experiment num-anomalies --normal-classes 0 1    # experiment 1, classes Top and Trouser
python application.py --experiment latent                                 # experiment 2, all classes
python application.py --experiment latent --total-eps 1 --negative-eps 1 --normal-classes 0   # quick test
```
MNIST and Fashion-MNIST are downloaded automatically by Keras. Results go to `results/`: one CSV of AUC values per normal class, the loss histories and the ROC plots. [`visualization.py`](src/visualization.py) turns them into the mean ± std plots and loss curves shown above.

Tested with Python 3.10, TensorFlow 2.21 (Keras 3) and NumPy 2.2.

## Repository structure
```
src/
  application.py            experiments (CLI)
  negative_AE.py            training loop with positive / negative phases
  custom_negative_loss.py   negative loss (-MSE)
  AE_architectures.py       shallow / deep / convolutional / PCA autoencoders *
  create_dataset.py         one-vs-many / one-vs-all splits of MNIST, Fashion-MNIST, CIFAR-10 *
  visualization.py          plots of AUC (mean ± std), losses, reconstructions
docs/report_it.pdf          full project report (Italian, 32 pages)
assets/                     figures used in this README
```
\* based on material provided by the course.

Compared with the original course submission, the code now has a command-line interface. It also includes three small fixes (see the docstring of `application.py`) and a weights-file suffix required by Keras 3.

## References
- A. Munawar, P. Vinayavekhin, G. De Magistris. [*Limiting the Reconstruction Capability of Generative Neural Network using Negative Learning*](https://arxiv.org/abs/1708.08985). IEEE MLSP 2017.
- F. Angiulli, F. Fassetti, L. Ferragina. [*Reconstruction Error-based Anomaly Detection with Few Outlying Examples*](https://arxiv.org/abs/2305.10464). arXiv 2023.

## Author
**Silvio Raso** ([@codingsr-01](https://github.com/codingsr-01))

Project for *Machine and Deep Learning* (Prof. Fabrizio Angiulli, Dr. Luca Ferragina), MSc in Computer Engineering, University of Calabria, A.Y. 2022/23. `create_dataset.py` and `AE_architectures.py` are based on material provided by the course.

## License
[MIT](LICENSE), for the original code of this repository.

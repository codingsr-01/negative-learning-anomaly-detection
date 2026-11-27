"""Experiments for reconstruction-error anomaly detection with Negative Learning.

    python application.py --experiment mnist          # qualitative: normal digit 8 vs anomalies 1/3/5/9 (MNIST)
    python application.py --experiment num-anomalies  # AUC vs number of labelled anomalies (Fashion-MNIST)
    python application.py --experiment latent         # AUC vs latent-space size (Fashion-MNIST)

Changes with respect to the original course submission: command-line interface,
configurable output folder and epochs, and three fixes (``launch`` returns four
values; the latent experiment passes lists to ``one_vs_many``; the ragged loss
lists are saved as an object array, required by NumPy >= 1.24).
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc

import create_dataset
import negative_AE

clothing_dict = {
    0: "Top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot"
}
num_classes = 10
num_test_anomalies = [8, 16, 32, 64, 128]
var_latent = [10, 50, 100]  # latent size 500 = first column of the num-anomalies experiment

normal_class = 8
anomalous_classes = [1, 3, 5, 9]
num_anomalies = [25, 25, 25, 25]

# set from the command line
OUT_DIR = "results"
TRAINING = dict(total_eps=200, negative_eps=15, bs=50, negative_bs=8)


def auc_roc(y_true, y_score, title, save_path=None):
    # ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='Curva ROC (area = %0.4f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Curva ROC {title}')
    plt.legend(loc='lower right')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Plot salvato in: {save_path}')
    plt.close()

    return roc_auc


def salvataggio(matrix_list, roc_auc, losses, k, i, j, flag_latent):
    matrice = matrix_list[k]

    if flag_latent:
        index = var_latent.index(j)
    else:
        index = num_test_anomalies.index(j)

    matrice[i][index] = roc_auc
    nome_file = os.path.join(OUT_DIR, f"matrix_list_{k}.csv")

    with open(nome_file, mode='w', newline='') as file_csv:
        writer = csv.writer(file_csv)
        for matrice in matrix_list:
            writer.writerows(matrice)
    print("Dati salvati nel file CSV:", nome_file)

    losses_array = np.array(losses, dtype=object)
    np.save(os.path.join(OUT_DIR, f'losses{k}.npy'), losses_array, allow_pickle=True)


def image_reconstruction(seed):
    x_training, y_training, x_test, y_test = create_dataset.one_vs_many(normal_class, anomalous_classes,
                                                                        num_anomalies, 'mnist', seed=seed)

    decoded_imgs, decoded_imgs_1, _, _ = negative_AE.launch(x_training, y_training, x_test,
                                                            'shallow', latent_dim=500, intermediate_dim=None,
                                                            **TRAINING)
    return decoded_imgs, decoded_imgs_1


def process_iteration(matrix, k, i, j):
    x_training, y_training, x_test, y_test = create_dataset.one_vs_many(k, [i], [j], 'fmnist', seed=None)
    _, _, rec_err, losses = negative_AE.launch(x_training, y_training, x_test, 'shallow', latent_dim=500,
                                               intermediate_dim=None, **TRAINING)
    configurazione = f'normal_class_{clothing_dict[k]} anomaly_class_{clothing_dict[i]} num_anomalies_{j}'
    var = os.path.join(OUT_DIR, 'plots', f'plot_{configurazione}.png')
    val_roc = auc_roc(y_test, rec_err, configurazione, var)
    salvataggio(matrix, val_roc, losses, k, i, j, False)


def process_iteration_latent(matrix, k, i, latent):
    x_training, y_training, x_test, y_test = create_dataset.one_vs_many(k, [i], [num_test_anomalies[0]], 'fmnist',
                                                                        seed=None)
    _, _, rec_err, losses = negative_AE.launch(x_training, y_training, x_test, 'shallow', latent_dim=latent,
                                               intermediate_dim=None, **TRAINING)
    configurazione = f'normal_class_{clothing_dict[k]} anomaly_class_{clothing_dict[i]} latent_space_{latent}'
    var = os.path.join(OUT_DIR, 'plots', f'plot_{configurazione}.png')
    val_roc = auc_roc(y_test, rec_err, configurazione, var)
    salvataggio(matrix, val_roc, losses, k, i, latent, True)


def main_alternative(normal_classes=range(num_classes)):
    matrix_list = [np.zeros((num_classes, len(var_latent))) for _ in range(num_classes)]
    for k in normal_classes:
        for i in range(num_classes):
            if i != k:
                for j in var_latent:
                    process_iteration_latent(matrix_list, k, i, j)


def main_first(normal_classes=range(num_classes)):
    matrix_list = [np.zeros((num_classes, len(num_test_anomalies))) for _ in range(num_classes)]
    for k in normal_classes:
        for i in range(num_classes):
            if i != k:
                for j in num_test_anomalies:
                    process_iteration(matrix_list, k, i, j)


def main_mnist(seed=35):
    decoded_imgs, decoded_imgs_1 = image_reconstruction(seed)

    np.save(os.path.join(OUT_DIR, 'decoded_imgs.npy'), decoded_imgs)
    np.save(os.path.join(OUT_DIR, 'decoded_imgs_1.npy'), decoded_imgs_1)


def main():
    global OUT_DIR
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", required=True, choices=["mnist", "num-anomalies", "latent"])
    p.add_argument("--out", default="results", help="output folder (default: results/)")
    p.add_argument("--normal-classes", type=int, nargs="+", default=list(range(num_classes)),
                   help="Fashion-MNIST normal classes to run (default: all 10)")
    p.add_argument("--total-eps", type=int, default=TRAINING["total_eps"], help="outer iterations (default: 200)")
    p.add_argument("--negative-eps", type=int, default=TRAINING["negative_eps"],
                   help="negative-learning epochs per iteration (default: 15)")
    p.add_argument("--seed", type=int, default=35, help="seed for the MNIST experiment")
    args = p.parse_args()

    OUT_DIR = args.out
    os.makedirs(os.path.join(OUT_DIR, "plots"), exist_ok=True)
    TRAINING.update(total_eps=args.total_eps, negative_eps=args.negative_eps)

    if args.experiment == "mnist":
        main_mnist(args.seed)
    elif args.experiment == "num-anomalies":
        main_first(args.normal_classes)
    else:
        main_alternative(args.normal_classes)


if __name__ == "__main__":
    main()

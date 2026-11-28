"""Negative Learning vs a standard autoencoder on MNIST (about 10 minutes on a laptop CPU).

Same setting as the project's MNIST experiment: normal digit 8, 25 labelled anomalies of each of 1, 3, 5 and 9
(seed 35), shallow autoencoder with latent size 500, 200 alternations of 1 positive and 15 negative epochs.
The reference is the same autoencoder trained on the normal digit only, for the same 201 epochs.

    python scripts/compare_standard_ae.py                  # prints the AUC table
    python scripts/compare_standard_ae.py --eps 2          # 10-second smoke test
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import AE_architectures  # noqa: E402
import create_dataset  # noqa: E402
import negative_AE  # noqa: E402

NORMAL, SEEN, PER = 8, [1, 3, 5, 9], [25, 25, 25, 25]


def auc(err, normal, positive):
    y = np.r_[np.zeros(normal.sum()), np.ones(positive.sum())]
    return roc_auc_score(y, np.r_[err[normal], err[positive]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps", type=int, default=200, help="number of alternations (default: 200)")
    ap.add_argument("--out", help="optional .npz file for the errors and a few reconstructions")
    a = ap.parse_args()

    x_tr, y_tr, x_te, y_te = create_dataset.one_vs_many(NORMAL, SEEN, PER, "mnist", seed=35)
    (_, _), (_, digits) = tf.keras.datasets.mnist.load_data()

    tf.keras.utils.set_random_seed(35)
    dec_nl, _, err_nl, _ = negative_AE.launch(x_tr, y_tr, x_te, "shallow", latent_dim=500, total_eps=a.eps,
                                              negative_eps=15, bs=50, negative_bs=8, intermediate_dim=None)

    tf.keras.utils.set_random_seed(35)
    flat = x_tr[0].size
    ae = AE_architectures.Shallow_Autoencoder(x_tr[0].shape, flat, 500)
    ae.compile(optimizer="adam", loss=tf.keras.losses.MeanSquaredError())
    ae.fit(x_tr[y_tr == 0], x_tr[y_tr == 0], epochs=a.eps + 1, batch_size=50, shuffle=True, verbose=0)
    dec_std = ae.decoder(ae.encoder(x_te)).numpy()
    err_std = np.linalg.norm(x_te.reshape(len(x_te), flat) - dec_std.reshape(len(x_te), flat), axis=1) ** 2

    normal = digits == NORMAL
    seen = np.isin(digits, SEEN)
    unseen = ~normal & ~seen
    print(f"\n{'model':22}{'threshold':>10}{'found':>8}{'seen':>8}{'unseen':>8}{'AUC':>8}")
    for name, err in (("A: standard", err_std), ("B: Negative Learning", err_nl)):
        thr = np.percentile(err[normal], 95)          # only 5% of the normal eights raise an alarm
        print(f"{name:22}{thr:10.1f}{np.mean(err[~normal] > thr):8.1%}{np.mean(err[seen] > thr):8.1%}"
              f"{np.mean(err[unseen] > thr):8.1%}{auc(err, normal, ~normal):8.3f}")
    print("found = share of the anomalous test images above the alarm threshold")
    if a.out:
        np.savez_compressed(a.out, digits=digits, err_nl=err_nl, err_std=err_std)
        print("saved", a.out)


if __name__ == "__main__":
    main()

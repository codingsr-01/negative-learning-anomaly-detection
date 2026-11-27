"""Training/test set construction for semi-supervised anomaly detection
(one-vs-many / one-vs-all splits of MNIST, Fashion-MNIST and CIFAR-10).

Based on material provided by the Machine and Deep Learning course
(Prof. F. Angiulli, Dr. L. Ferragina, University of Calabria).
"""
import numpy as np
import tensorflow as tf


def one_vs_many(dig, dig_an, anomalies_partition, DATASET='mnist', seed=None):
    if DATASET == 'mnist':
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    if DATASET == 'fmnist':
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    if DATASET == 'cifar':
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    y_test_copy = np.copy(y_test)
    total_anomalies = np.sum(anomalies_partition)

    np.random.seed(seed=seed)

    x_train = x_train.astype('float32') / 255.
    x_test = x_test.astype('float32') / 255.
    I_dig = np.where(y_train == dig)[0]
    x_training = x_train[I_dig]
    y_dig = [0] * x_training.shape[0]

    i = 0
    while i < len(dig_an):
        jj = np.where(y_train == dig_an[i])[0]
        id_estratti = np.array([])
        id_anomaly_train = np.array([])
        while id_estratti.shape[0] < anomalies_partition[i]:
            new_id = np.random.randint(jj.shape[0])
            if new_id not in id_estratti:
                id_estratti = np.append(id_estratti, new_id)

        id_estratti = id_estratti.astype(int)
        xjj = x_train[jj[id_estratti]]
        id_anomaly_train = np.concatenate((id_anomaly_train, id_estratti))
        x_training = np.concatenate((x_training, xjj))
        y_training = np.array([0] * I_dig.shape[0] + [1] * total_anomalies)
        id_anomaly_train = id_anomaly_train.astype(int)
        i = i + 1

    y_test_copy[y_test_copy == dig] = 10
    y_test_copy[y_test_copy != 10] = 1
    y_test_copy[y_test_copy == 10] = 0

    return x_training, y_training, x_test, y_test_copy

def one_vs_all(dig,num_anomalies,DATASET = 'mnist',seed=None):
    if DATASET == 'mnist':
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    if DATASET == 'fmnist':
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    if DATASET == 'cifar':
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        y_train = y_train.reshape(y_train.shape[0])
        y_test = y_test.reshape(y_test.shape[0])

    x_train = x_train.astype('float32') / 255.
    x_test = x_test.astype('float32') / 255.
    x_tr_norm = x_train[y_train==dig]
    x_tr_tot_anom = x_train[y_train != dig]
    tot_anom = x_tr_tot_anom.shape[0]

    np.random.seed(seed=seed)

    extracted = np.random.choice(tot_anom, num_anomalies,replace=False)
    x_tr_anom = x_tr_tot_anom[extracted]

    x_training = np.concatenate((x_tr_norm,x_tr_anom))
    y_training = np.array([0]*x_tr_norm.shape[0]+[1]*num_anomalies)

    y_test = np.copy(y_test)
    y_test[y_test == dig] = 10
    y_test[y_test != 10] = 1
    y_test[y_test == 10] = 0
    return x_training, y_training, x_test, y_test



def square(dig,perc_anom_train,perc_anom_test,size=5,intensity = 'rand',DATASET = 'mnist'):
    if DATASET == 'mnist':
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    if DATASET == 'fmnist':
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    if DATASET == 'cifar':
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        y_train = y_train.reshape(-1)
        y_test = y_test.reshape(-1)

    x_train = x_train.astype('float32') / 255.
    x_test = x_test.astype('float32') / 255.


    width,height = x_train.shape[1:3]
    edge = size//2

    num_anomalies_train = int(perc_anom_train*(np.where(y_train==dig)[0].size))


    id_an_train = np.random.choice(np.where(y_train==dig)[0],num_anomalies_train,replace=False)
    GT_train = np.zeros((x_train.shape[0],width,height))


    for id in id_an_train:
        center_x = np.random.randint(edge, width - edge)
        center_y = np.random.randint(edge, height - edge)
        if intensity == 'rand':
            intens = np.random.randint(0,255,3)/255.
        if len(x_train.shape) == 4:
            x_train[id,center_x-edge:center_x+edge+1,center_y-edge:center_y+edge+1,0] = intens[0]
            x_train[id, center_x - edge:center_x + edge + 1, center_y - edge:center_y + edge + 1, 1] = intens[1]
            x_train[id, center_x - edge:center_x + edge + 1, center_y - edge:center_y + edge + 1, 2] = intens[2]
        else:
            x_train[id, center_x - edge:center_x + edge + 1, center_y - edge:center_y + edge + 1] = intens[0]

        GT_train[id, center_x - edge:center_x + edge + 1, center_y - edge:center_y + edge + 1] = 1

    num_anomalies_test = int(perc_anom_test*(np.where(y_test==dig)[0].size))

    id_an_test = np.random.choice(np.where(y_test == dig)[0], num_anomalies_test,replace=False)
    GT_test = np.zeros((x_test.shape[0], width, height))

    for id in id_an_test:
        center_x = np.random.randint(edge, width - edge)
        center_y = np.random.randint(edge, height - edge)

        if intensity == 'rand':
            intens = np.random.randint(0, 255, 3) / 255.

        if len(x_test.shape) == 4:
            x_test[id, center_x - edge:center_x + edge + 1, center_y - edge:center_y + edge + 1, 0] = intens[0]
            x_test[id, center_x - edge:center_x + edge + 1, center_y - edge:center_y + edge + 1, 1] = intens[1]
            x_test[id, center_x - edge:center_x + edge + 1, center_y - edge:center_y + edge + 1, 2] = intens[2]
        else:
            x_test[id, center_x - edge:center_x + edge + 1, center_y - edge:center_y + edge + 1] = intens[0]

        GT_test[id, center_x - edge:center_x + edge + 1, center_y - edge:center_y + edge + 1] = 1
    id_train = np.where(y_train == dig)
    id_test = np.where(y_test == dig)



    X_train = x_train[id_train]
    X_test = x_test[id_test]
    GT_train = GT_train[id_train]
    GT_test = GT_test[id_test]
    y_train[id_train] = 0
    y_train[id_an_train] = 1
    Y_train = y_train[id_train]
    y_test[id_test] = 0
    y_test[id_an_test] = 1
    Y_test = y_test[id_test]


    if len(X_test.shape) < 4:
        X_train = X_train.reshape(X_train.shape + (1,))
        X_test = X_test.reshape(X_test.shape + (1,))

    X_train = np.swapaxes(X_train, 2, 3)
    X_train = np.swapaxes(X_train, 1, 2)

    X_test = np.swapaxes(X_test, 2, 3)
    X_test = np.swapaxes(X_test, 1, 2)

    return X_train,Y_train,X_test,Y_test,GT_train,GT_test




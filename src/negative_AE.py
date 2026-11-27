import tensorflow as tf
import numpy as np
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import AE_architectures
import custom_negative_loss

# temporary weights shared by the positive/negative phases
WEIGHTS = 'negative_AE.weights.h5'


def launch(x_training, y_training, x_test, AE_type=None, latent_dim=None, total_eps=None, negative_eps=None, bs=None,
           negative_bs=None, intermediate_dim=None):
    dim = x_training[0].shape
    flat_dim = x_training[0].flatten().shape[0]
    autoencoder = None
    if AE_type == 'shallow':
        autoencoder = AE_architectures.Shallow_Autoencoder(dim, flat_dim, latent_dim)
    if AE_type == 'deep':
        autoencoder = AE_architectures.Deep_Autoencoder(dim, flat_dim, intermediate_dim, latent_dim)
    if AE_type == 'conv':
        autoencoder = AE_architectures.Conv_Autoencoder(dim)
    if AE_type == 'pca':
        autoencoder = AE_architectures.PCA_Autoencoder(dim, flat_dim, latent_dim)

    x_normal = x_training[np.where(y_training == 0)]
    x_anomal = x_training[np.where(y_training == 1)]

    positive_losses = []
    negative_losses = []
    all_losses = []

    #### POSITIVE TRAINING
    autoencoder.compile(optimizer='adam', loss=tf.keras.losses.MeanSquaredError())
    history_positive = autoencoder.fit(x_normal, x_normal, epochs=1, shuffle=True, batch_size=bs, verbose=1)
    positive_losses.extend(history_positive.history['loss'])
    all_losses.extend(history_positive.history['loss'])
    autoencoder.save_weights(WEIGHTS)

    for ep in range(total_eps):
        print('Negative Training')
        #### NEGATIVE TRAINING
        autoencoder.compile(optimizer='adam', loss=custom_negative_loss.CustomNegativeLoss())
        autoencoder.load_weights(WEIGHTS)
        history_negative = autoencoder.fit(x_anomal, x_anomal, epochs=negative_eps, shuffle=True, batch_size=negative_bs, verbose=1)
        negative_losses.extend(history_negative.history['loss'])
        all_losses.extend(history_negative.history['loss'])
        autoencoder.save_weights(WEIGHTS)

        #### POSITIVE TRAINING
        autoencoder.compile(optimizer='adam', loss=tf.keras.losses.MeanSquaredError())
        autoencoder.load_weights(WEIGHTS)
        history_positive = autoencoder.fit(x_normal, x_normal, epochs=1, shuffle=True, batch_size=bs, verbose=1)
        positive_losses.extend(history_positive.history['loss'])
        all_losses.extend(history_positive.history['loss'])
        autoencoder.save_weights(WEIGHTS)

    losses = [positive_losses, negative_losses, all_losses]

    ### -TEST- ###
    encoded_imgs = autoencoder.encoder(x_test).numpy()
    decoded_imgs = autoencoder.decoder(encoded_imgs).numpy()

    encoded_imgs_1 = autoencoder.encoder(x_training).numpy()
    decoded_imgs_1 = autoencoder.decoder(encoded_imgs_1).numpy()


    rec_err = np.linalg.norm(
        x_test.reshape(x_test.shape[0], flat_dim) - decoded_imgs.reshape(x_test.shape[0], flat_dim), axis=(1)) ** 2

    return decoded_imgs, decoded_imgs_1, rec_err, losses

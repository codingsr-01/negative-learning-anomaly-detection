"""Autoencoder architectures (shallow, deep, convolutional, linear/PCA).

Based on material provided by the Machine and Deep Learning course
(Prof. F. Angiulli, Dr. L. Ferragina, University of Calabria).
"""
import tensorflow as tf
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

class Shallow_Autoencoder(tf.keras.models.Model):
    def __init__(self, dim, flat_dim, latent_dim):
        super(Shallow_Autoencoder, self).__init__()
        self.latent_dim = latent_dim
        self.encoder = tf.keras.Sequential([
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(latent_dim, activation='relu'),
        ])
        self.decoder = tf.keras.Sequential([
            tf.keras.layers.Dense(flat_dim, activation='sigmoid'),
            tf.keras.layers.Reshape(dim)
        ])

    def call(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class Deep_Autoencoder(tf.keras.models.Model):
    def __init__(self, dim, flat_dim,intermediate_dim, latent_dim):
        super(Deep_Autoencoder, self).__init__()
        self.latent_dim = latent_dim
        self.encoder = tf.keras.Sequential([
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(intermediate_dim, activation='relu'),
            tf.keras.layers.Dense(latent_dim, activation='relu'),
        ])
        self.decoder = tf.keras.Sequential([
            tf.keras.layers.Dense(intermediate_dim, activation='relu'),
            tf.keras.layers.Dense(flat_dim, activation='sigmoid'),
            tf.keras.layers.Reshape(dim)
        ])

    def call(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class Conv_Autoencoder(tf.keras.models.Model):
    def __init__(self, dim):
        super(Conv_Autoencoder, self).__init__()
        self.encoder = tf.keras.Sequential([
            tf.keras.layers.Input(shape=dim),
            tf.keras.layers.Conv2D(16, (3, 3), activation='relu', padding='same', strides=2),
            tf.keras.layers.Conv2D(8, (3, 3), activation='relu', padding='same', strides=2)])

        self.decoder = tf.keras.Sequential([
            tf.keras.layers.Conv2DTranspose(8, kernel_size=3, strides=2, activation='relu', padding='same'),
            tf.keras.layers.Conv2DTranspose(16, kernel_size=3, strides=2, activation='relu', padding='same'),
            tf.keras.layers.Conv2D(3, kernel_size=(3, 3), activation='sigmoid', padding='same')])

    def call(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class PCA_Autoencoder(tf.keras.models.Model):
    def __init__(self, dim, flat_dim, latent_dim):
        super(PCA_Autoencoder, self).__init__()
        self.latent_dim = latent_dim
        self.encoder = tf.keras.Sequential([
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(latent_dim, activation='linear', use_bias=False),
        ])
        self.decoder = tf.keras.Sequential([
            tf.keras.layers.Dense(flat_dim, activation='linear', use_bias=False),
            tf.keras.layers.Reshape(dim)
        ])

    def call(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

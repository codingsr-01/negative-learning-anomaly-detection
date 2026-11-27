import tensorflow as tf


class CustomNegativeLoss(tf.keras.losses.Loss):
    def __init__(self, name="custom_negative_loss"):
        super(CustomNegativeLoss, self).__init__(name=name)

    def call(self, y_true, y_pred):
        """ 
        Massimizzare la funzione di costo f(θ) è equivalente a minimizzare −f(θ). 
        Quindi, basta utilizzare −f(θ) come funzione di costo durante l'addestramento. 
        In questo modo, l'ottimizzatore sarà in grado di massimizzare la custom loss function f(θ).
        """
        loss = -tf.reduce_mean(tf.square(y_pred - y_true))
        return loss

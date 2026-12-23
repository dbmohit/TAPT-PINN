"""Custom Keras layers for loading the saved .h5 window models.
PeriodicSphere / Normalize / AdaptiveActivation: call/config logic as in
py_script/adv_tl_fixed.py (identical maths in adv_used.py and adv_tl_unified.py).
BoundedOutput: not used by the A/B/C scripts; included so that any model carrying it
would load with h_min/h_max taken from its saved config."""
import tensorflow as tf


class PeriodicSphere(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    def call(self, inputs):
        return tf.concat([tf.cos(inputs[1])*tf.cos(inputs[0]),
                          tf.cos(inputs[1])*tf.sin(inputs[0]),
                          tf.sin(inputs[1])], axis=1)


class Normalize(tf.keras.layers.Layer):
    def __init__(self, xmin, xmax, **kwargs):
        super().__init__(**kwargs)
        self.xmin = xmin
        self.xmax = xmax
    def call(self, inputs):
        return 2.0*(inputs-self.xmin)/(self.xmax-self.xmin)-1.0
    def get_config(self):
        cfg = super().get_config()
        cfg.update({'xmin': self.xmin, 'xmax': self.xmax})
        return cfg


class AdaptiveActivation(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.a = tf.Variable(tf.ones((1,), dtype=tf.float64), trainable=True)
    def call(self, inputs):
        return tf.math.tanh(self.a * inputs)


class BoundedOutput(tf.keras.layers.Layer):
    """h = h_min + (h_max - h_min) * sigmoid(z); h_min/h_max come from the saved config."""
    def __init__(self, h_min, h_max, **kwargs):
        super().__init__(**kwargs)
        self.h_min = h_min
        self.h_max = h_max
    def call(self, inputs):
        return self.h_min + (self.h_max - self.h_min) * tf.math.sigmoid(inputs)
    def get_config(self):
        cfg = super().get_config()
        cfg.update({'h_min': self.h_min, 'h_max': self.h_max})
        return cfg


CUSTOM_OBJECTS = {
    'PeriodicSphere': PeriodicSphere,
    'Normalize': Normalize,
    'AdaptiveActivation': AdaptiveActivation,
    'BoundedOutput': BoundedOutput,
}

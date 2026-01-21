import pickle
import tensorflow as tf
import numpy as np
from models.encoder import Encoder
from models.decoder import Decoder

with open("data/features.pkl", "rb") as f:
    features = pickle.load(f)

with open("data/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

VOCAB_SIZE = len(tokenizer.word_index) + 1
EMBED_DIM = 256
UNITS = 512

encoder = Encoder(EMBED_DIM)
decoder = Decoder(VOCAB_SIZE, EMBED_DIM, UNITS)

loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

def loss_fn(real, pred):
    mask = tf.math.logical_not(tf.math.equal(real, 0))
    loss = loss_object(real, pred)
    mask = tf.cast(mask, dtype=loss.dtype)
    return tf.reduce_mean(loss * mask)

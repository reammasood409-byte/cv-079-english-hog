import tensorflow_datasets as tfds

ds = tfds.load('emnist/letters', split=['train', 'test'], as_supervised=True)
print("Downloaded EMNIST Letters")
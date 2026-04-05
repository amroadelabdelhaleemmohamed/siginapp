import tensorflow as tf

model = tf.keras.models.load_model('arsl_model.keras')
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load model and data
model = tf.keras.models.load_model('skin_cancer_model.h5')
X_test = np.load('preprocessed_data/X_test.npy')
y_test = np.load('preprocessed_data/y_test.npy')

# Make predictions
predictions = model.predict(X_test)
predicted_classes = np.argmax(predictions, axis=1)

# Show some results
for i in range(5):
    actual = y_test[i]
    predicted = predicted_classes[i]
    confidence = predictions[i][predicted]
    
    status = "✓" if actual == predicted else "✗"
    print(f"Sample {i}: Actual={actual}, Predicted={predicted}, Confidence={confidence:.2f} {status}")
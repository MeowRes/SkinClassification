import tensorflow as tf
import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split

# Set paths
data_dir = 'data/train'
IMG_SIZE = 224

# Get class names
class_names = sorted(os.listdir(data_dir))
print(f"Classes found: {class_names}")

data = []
labels = []

# Load and preprocess images in batches
for class_idx, class_name in enumerate(class_names):
    class_path = os.path.join(data_dir, class_name)
    
    if not os.path.isdir(class_path):
        continue
        
    images = os.listdir(class_path)
    print(f"{class_name}: {len(images)} images")
    
    for img_name in images[:]:  # Process all images
        img_path = os.path.join(class_path, img_name)
        
        # Read and preprocess image
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img / 255.0  # Normalize to [0,1]
            img = img.astype(np.float32)  # USE float32 to save memory!
            
            data.append(img)
            labels.append(class_idx)

# Convert to numpy arrays - now they'll be float32
data = np.array(data, dtype=np.float32)  # Explicitly set dtype
labels = np.array(labels)

print(f"\nTotal images loaded: {len(data)}")
print(f"Data shape: {data.shape}")
print(f"Data dtype: {data.dtype}")
print(f"Memory usage: {data.nbytes / 1024**3:.2f} GB")

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42, stratify=labels
)

print(f"\nTraining set: {X_train.shape[0]} images")
print(f"Testing set: {X_test.shape[0]} images")

# Create preprocessed_data folder if it doesn't exist
os.makedirs('preprocessed_data', exist_ok=True)

# Save the processed data
np.save('preprocessed_data/X_train.npy', X_train)
np.save('preprocessed_data/X_test.npy', X_test)
np.save('preprocessed_data/y_train.npy', y_train)
np.save('preprocessed_data/y_test.npy', y_test)

print(f"\n✅ Saved preprocessed data to 'preprocessed_data/' folder")
print(f"X_train shape: {X_train.shape}")
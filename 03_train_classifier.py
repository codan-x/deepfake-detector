import os
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, accuracy_score

print("Loading the extracted features...")

extracted_dir = 'extracted_features'
models_dir = 'models'
os.makedirs(models_dir, exist_ok=True)

# 1. Load the raw data
X_train = np.load(os.path.join(extracted_dir, 'X_train.npy'))
y_train = np.load(os.path.join(extracted_dir, 'y_train.npy'))

X_val = np.load(os.path.join(extracted_dir, 'X_val.npy'))
y_val = np.load(os.path.join(extracted_dir, 'y_val.npy'))

X_test = np.load(os.path.join(extracted_dir, 'X_test.npy'))
y_test = np.load(os.path.join(extracted_dir, 'y_test.npy'))

# --- THE FIX: Feature Scaling ---
print("Scaling features to prevent network paralysis...")
scaler = StandardScaler()

# The scaler learns the mathematical bounds from the training data ONLY
X_train_scaled = scaler.fit_transform(X_train)

# We apply that exact same scale to the validation and test data
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Save the scaler so the web app can use it to shrink new uploads!
with open(os.path.join(models_dir, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)
# --------------------------------

input_dimension = X_train_scaled.shape[1]
print(f"Feature vector size: {input_dimension}")

# 2. Build the Classifier (Dense Neural Network)
print("Building the Hybrid AI Brain...")
model = Sequential([
    Dense(512, activation='relu', input_shape=(input_dimension,)),
    Dropout(0.5), 
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid') 
])

# 3. Compile the Model
optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])

# 4. Train the Model (Using the SCALED data)
print("Starting Training...")
history = model.fit(
    X_train_scaled, y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=25,
    batch_size=32,
    verbose=1
)

# 5. Evaluate the Model
print("\n--- Final Exam (Testing on unseen data) ---")
y_pred_probs = model.predict(X_test_scaled)
y_pred = (y_pred_probs > 0.5).astype(int)

print("\nEvaluation Metrics:")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Report (Precision, Recall, F1-Score):")
print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))

# 6. Save the Final Model
model_path = os.path.join(models_dir, 'hybrid_model.keras')
model.save(model_path)


import matplotlib.pyplot as plt

# Create a figure with two subplots side-by-side
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Loss Curves
ax1.plot(history.history['loss'], label='Training Loss', linewidth=2)
ax1.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
ax1.set_title('Model Loss Trajectory Across Epochs', fontsize=12, fontweight='bold')
ax1.set_xlabel('Epochs', fontsize=10)
ax1.set_ylabel('Loss (Binary Crossentropy)', fontsize=10)
ax1.legend(loc='upper right')
ax1.grid(True, linestyle='--', alpha=0.6)

# Plot 2: Accuracy Curves
ax2.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
ax2.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
ax2.set_title('Model Accuracy Trajectory Across Epochs', fontsize=12, fontweight='bold')
ax2.set_xlabel('Epochs', fontsize=10)
ax2.set_ylabel('Accuracy Score', fontsize=10)
ax2.legend(loc='lower right')
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
# Save as a clean, high-resolution PNG for your report
plt.savefig('models/training_performance_curves.png', dpi=300)
print("Training curves successfully saved to models/training_performance_curves.png!")

print(f"\nModel and Scaler successfully saved to {models_dir}!")
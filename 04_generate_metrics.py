import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix

# 1. Load the held-out test data and assets
extracted_dir = 'extracted_features'
X_test = np.load(os.path.join(extracted_dir, 'X_test.npy'))
y_test = np.load(os.path.join(extracted_dir, 'y_test.npy'))

classifier = load_model('models/hybrid_model.keras')
with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# 2. Preprocess and predict
X_test_scaled = scaler.transform(X_test)
y_pred_probs = classifier.predict(X_test_scaled)
y_pred = (y_pred_probs > 0.5).astype(int).flatten()

# 3. Compute Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

# 4. Plot Heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Real', 'Fake'], 
            yticklabels=['Real', 'Fake'],
            annot_kws={"size": 14, "weight": "bold"})

plt.title('Evaluation Confusion Matrix (Held-out Test Set)', fontsize=12, fontweight='bold', pad=15)
plt.xlabel('Predicted Label', fontsize=11, labelpad=10)
plt.ylabel('True Label', fontsize=11, labelpad=10)
plt.tight_layout()

plt.savefig('models/confusion_matrix_heatmap.png', dpi=300)
print("Confusion matrix heatmap saved successfully to models/confusion_matrix_heatmap.png!")
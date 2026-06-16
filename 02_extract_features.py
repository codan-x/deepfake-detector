import os
import cv2
import numpy as np
from skimage import feature
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model

print("Booting up the Detectives...")

# 1. Load MobileNetV2 (The Semantic Detective)
# We remove the top classification layer so it only extracts features
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
# We add a pooling layer to flatten the output into a clean 1D list of 1280 numbers
output = GlobalAveragePooling2D()(base_model.output)
mobilenet_extractor = Model(inputs=base_model.input, outputs=output)

# 2. Setup our LBP (Texture) parameters
radius = 1
n_points = 8 * radius

def extract_lbp(image_gray):
    # Calculates the Local Binary Pattern and returns a 59-number histogram
    lbp = feature.local_binary_pattern(image_gray, n_points, radius, method="uniform")
    (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))
    # Normalize the histogram
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    return hist

def extract_fft(image_gray):
    # Calculates the Fast Fourier Transform for frequency anomalies
    f_transform = np.fft.fft2(image_gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
    
    # Resize the spectrum to a small 32x32 grid and flatten it to 1024 numbers
    magnitude_resized = cv2.resize(magnitude_spectrum, (32, 32))
    return magnitude_resized.flatten()

# 3. Setup Folders
dataset_dir = 'dataset'
extracted_dir = 'extracted_features'
os.makedirs(extracted_dir, exist_ok=True)

subsets = ['train', 'val', 'test']
categories = ['real', 'fake'] # Updated to lowercase 'f'

# 4. The Main Extraction Loop
for subset in subsets:
    print(f"\nProcessing {subset} data...")
    features_list = []
    labels_list = []
    
    for category in categories:
        folder_path = os.path.join(dataset_dir, f'cropped_{subset}', category)
        
        if not os.path.exists(folder_path):
            continue
            
        # 1 for fake, 0 for real
        label = 1 if category == 'fake' else 0 
        
        image_files = [f for f in os.listdir(folder_path) if f.endswith((".jpg", ".png", ".jpeg"))]
        total_images = len(image_files)
        
        print(f"  -> Found {total_images} images in {category}. Extracting...")
        
        for count, filename in enumerate(image_files):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            
            if img is None:
                continue
            
            # --- DETECTIVE 1: MobileNetV2 ---
            # MobileNet needs a 224x224 RGB image
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized_cnn = cv2.resize(img_rgb, (224, 224))
            img_array = img_to_array(img_resized_cnn)
            img_preprocessed = preprocess_input(np.expand_dims(img_array, axis=0))
            cnn_features = mobilenet_extractor.predict(img_preprocessed, verbose=0).flatten()
            
            # --- DETECTIVE 2 & 3: LBP and FFT ---
            # Both of these need a grayscale image. 
            # We resize to 128x128 to standardize the texture/frequency scales
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img_resized_gray = cv2.resize(img_gray, (128, 128))
            
            lbp_features = extract_lbp(img_resized_gray)
            fft_features = extract_fft(img_resized_gray)
            
            # --- FUSION ---
            # Combine all three into one massive feature vector (1280 + 59 + 1024 numbers)
            fused_vector = np.concatenate([cnn_features, lbp_features, fft_features])
            
            features_list.append(fused_vector)
            labels_list.append(label)
            
            # Print progress every 100 images so we know it hasn't crashed
            if (count + 1) % 100 == 0:
                print(f"     Processed {count + 1}/{total_images}...")

    # Save the giant arrays of numbers for this subset
    if len(features_list) > 0:
        np.save(os.path.join(extracted_dir, f'X_{subset}.npy'), np.array(features_list))
        np.save(os.path.join(extracted_dir, f'y_{subset}.npy'), np.array(labels_list))
        print(f"Saved {subset} features successfully!")

print("\nAll feature extraction complete! We are ready to train.")
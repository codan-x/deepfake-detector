import os
import cv2
from mtcnn import MTCNN

# 1. Load the AI Face Detector
detector = MTCNN()

# 2. Tell the script where your images are
dataset_dir = 'dataset'
subsets = ['train', 'val', 'test']
categories = ['real', 'fake'] 

print("Waking up the MTCNN Face Detector...")

# 3. Loop through every folder
for subset in subsets:
    for category in categories:
        input_folder = os.path.join(dataset_dir, subset, category)
        
        # Create a matching output folder (e.g., dataset/cropped_train/real)
        output_folder = os.path.join(dataset_dir, f'cropped_{subset}', category)
        os.makedirs(output_folder, exist_ok=True) 
        
        # Skip if the input folder is missing
        if not os.path.exists(input_folder):
            continue

        print(f"Cropping faces in: {input_folder}...")
        
        # 4. Look at every single image in the folder
        for filename in os.listdir(input_folder):
            if filename.endswith((".jpg", ".png", ".jpeg")):
                img_path = os.path.join(input_folder, filename)
                
                # Read the image
                img = cv2.imread(img_path)
                if img is None:
                    continue
                    
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # --- THE SAFETY NET ---
                try:
                    # Detect the face!
                    results = detector.detect_faces(img_rgb)
                except ValueError:
                    # If TensorFlow crashes because there's no face, skip the image!
                    continue
                except Exception:
                    # Catch any other random image corruption errors and skip
                    continue
                # ----------------------
                
                # If it successfully found a face
                if results:
                    bounding_box = results[0]['box']
                    x, y, width, height = bounding_box
                    
                    x, y = max(0, x), max(0, y)
                    
                    cropped_face = img[y:y+height, x:x+width]
                    
                    # Ensure the crop isn't completely empty before saving
                    if cropped_face.size != 0:
                        output_path = os.path.join(output_folder, filename)
                        cv2.imwrite(output_path, cropped_face)

print("Face extraction is 100% complete! Check your new folders.")
import cv2
import numpy as np
import matplotlib.pyplot as plt

def get_fft_spectrum(image_path):
    # Load image in grayscale and resize to match pipeline dimension
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img_resized = cv2.resize(img, (128, 128))
    
    # Execute 2D Fast Fourier Transform
    f_transform = np.fft.fft2(img_resized)
    f_shift = np.fft.fftshift(f_transform)
    
    # Calculate logarithmic magnitude spectrum
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
    return magnitude_spectrum

# !!! UPDATE THESE PATHS to point to actual images inside your test folder !!!
real_sample_path = "dataset/test/real/00012_frame60_face3.jpg"
fake_sample_path = "dataset/test/fake/id0_id2_0001_frame60_face2.jpg"

real_spectrum = get_fft_spectrum(real_sample_path)
fake_spectrum = get_fft_spectrum(fake_sample_path)

# Plot side by side
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

im1 = ax1.imshow(real_spectrum, cmap='jet')
ax1.set_title('Authentic Image Frequency Spectrum', fontsize=11, fontweight='bold')
ax1.axis('off')

im2 = ax2.imshow(fake_spectrum, cmap='jet')
ax2.set_title('Deepfake Image Frequency Spectrum', fontsize=11, fontweight='bold')
ax2.axis('off')

plt.tight_layout()
plt.savefig('models/fft_domain_comparison.png', dpi=300)
print("Spectral comparison plot saved successfully to models/fft_domain_comparison.png!")
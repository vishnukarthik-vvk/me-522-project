import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import radon, iradon, iradon_sart
from skimage.data import shepp_logan_phantom
import time

print("Starting image reconstruction (sequential version)")

N = 128
num_angles = 180
angles = np.linspace(0, 180, num_angles, endpoint=False)
max_iter = 50

from skimage.transform import resize

# Create phantom
phantom = shepp_logan_phantom().astype(np.float64)
phantom = resize(phantom, (N, N), mode='constant')

# Compute true projections
true_projections = radon(phantom, theta=angles)
print(f"Phantom shape: {phantom.shape}, Projections shape: {true_projections.shape}")

# Add noise
noise_level = 0.01
np.random.seed(42)  # for reproducibility
true_projections += noise_level * np.random.randn(*true_projections.shape)

# Initialize image
x = np.zeros((N, N))

# Iterative SART reconstruction
errors = []

start_time = time.time()

for iter in range(max_iter):
    x = iradon_sart(true_projections, theta=angles, image=x, relaxation=0.25, clip=(0, 1))

    # Compute error
    error = np.linalg.norm(x - phantom) / np.linalg.norm(phantom)
    if np.isnan(error):
        print(f"Iteration {iter}, Error became nan; stopping early")
        break
    errors.append(error)

    if iter % 10 == 0:
        print(f"Iteration {iter}, Error: {error:.6f}")

end_time = time.time()

print(f"Total time: {end_time - start_time:.2f} seconds")
print(f"Final error: {errors[-1]:.6f}")

# Plot results
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(phantom, cmap='gray')
plt.title('Original Phantom')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(x, cmap='gray')
plt.title('Reconstructed Image')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.plot(errors)
plt.title('Error Reduction')
plt.xlabel('Iteration')
plt.ylabel('Relative Error')

plt.tight_layout()
plt.savefig('reconstruction_results.png', dpi=150)
plt.show()

# Save the reconstructed image
plt.imsave('reconstructed.png', x, cmap='gray')
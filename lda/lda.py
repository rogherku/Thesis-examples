import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from matplotlib.patches import Ellipse

# ============================================
# 1. CONFIGURA AQUÍ TU RUTA
# ============================================
dataset_path = r"dataset"

# ============================================
# 2. EXTRAER REPRESENTACIÓN 2D SIMPLE
# (Energía + Centroide espectral)
# ============================================

def extract_features(signal, sr):
    signal = signal.astype(float)

    # Energía
    energy = np.mean(signal**2)

    # Centroide espectral
    spectrum = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(len(signal), d=1/sr)
    centroid = np.sum(freqs * spectrum) / np.sum(spectrum)

    return np.array([energy, centroid])


X = []
y = []
label_id = 0

for speaker in sorted(os.listdir(dataset_path)):
    speaker_path = os.path.join(dataset_path, speaker)

    if os.path.isdir(speaker_path):
        for file in os.listdir(speaker_path):
            if file.lower().endswith(".wav"):
                file_path = os.path.join(speaker_path, file)

                sr, signal = wavfile.read(file_path)

                if signal.ndim > 1:
                    signal = signal[:, 0]

                features = extract_features(signal, sr)

                X.append(features)
                y.append(label_id)

        label_id += 1

X = np.array(X)
y = np.array(y)

classes = np.unique(y)
N, M = X.shape

print("Total samples:", N)
print("Number of speakers:", len(classes))

# ============================================
# 3. CALCULAR MEDIAS
# ============================================

mu = np.mean(X, axis=0)

mu_i = {}
for cls in classes:
    mu_i[cls] = np.mean(X[y == cls], axis=0)

# ============================================
# 4. CALCULAR SB Y SW
# ============================================

SB = np.zeros((M, M))
SW = np.zeros((M, M))

for cls in classes:
    Xi = X[y == cls]
    ni = Xi.shape[0]

    mean_diff = (mu_i[cls] - mu).reshape(M, 1)
    SB += ni * (mean_diff @ mean_diff.T)

    for x in Xi:
        diff = (x - mu_i[cls]).reshape(M, 1)
        SW += diff @ diff.T

# ============================================
# 5. VISUALIZACIÓN SW
# ============================================

plt.figure()

for cls in classes:
    Xi = X[y == cls]
    centroid = mu_i[cls]

    plt.scatter(Xi[:, 0], Xi[:, 1])
    plt.scatter(centroid[0], centroid[1], marker='x', s=120)

    for point in Xi:
        plt.plot([point[0], centroid[0]],
                 [point[1], centroid[1]],
                 linewidth=0.5)

    cov = np.cov(Xi.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    angle = np.degrees(np.arctan2(*eigvecs[:, 0][::-1]))
    width, height = 2 * np.sqrt(eigvals)

    ellipse = Ellipse(centroid,
                      width,
                      height,
                      angle=angle,
                      fill=False)

    plt.gca().add_patch(ellipse)

plt.title("Varianza dentro de clases (SW)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

# ============================================
# 6. VISUALIZACIÓN SB
# ============================================

plt.figure()

for cls in classes:
    Xi = X[y == cls]
    plt.scatter(Xi[:, 0], Xi[:, 1])

plt.scatter(mu[0], mu[1], marker='o', s=150)

for cls in classes:
    centroid = mu_i[cls]
    plt.scatter(centroid[0], centroid[1], marker='x', s=120)
    plt.plot([mu[0], centroid[0]],
             [mu[1], centroid[1]],
             linewidth=1.5)

plt.title("Varianza entre clases (SB)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

# ============================================
# 7. LDA
# ============================================

eigvals, eigvecs = np.linalg.eig(np.linalg.pinv(SW).dot(SB))

idx = np.argsort(eigvals)[::-1]
eigvecs = eigvecs[:, idx]

W = eigvecs[:, :2]
X_lda = X.dot(W)

# ============================================
# 8. ORIGINAL
# ============================================

plt.figure()
for cls in classes:
    Xi = X[y == cls]
    plt.scatter(Xi[:, 0], Xi[:, 1])

plt.title("Representación original")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

# ============================================
# 9. AFTER LDA
# ============================================

plt.figure()
for cls in classes:
    Xi = X_lda[y == cls]
    plt.scatter(Xi[:, 0], Xi[:, 1])

plt.title("Después de LDA Projection")
plt.xlabel("LDA Component 1")
plt.ylabel("LDA Component 2")
plt.show()

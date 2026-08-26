import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from sklearn.mixture import GaussianMixture

# === CONFIGURACIÓN ===
audio_path = '01-a-01-0001_1.wav'  # Cambia esto por el path de tu archivo
n_mfcc = 13                  # Número total de coeficientes MFCC a extraer
dim_plot = [0, 1]            # Índices de las dimensiones a graficar (ej. [0, 1] para MFCC 1 y 2)
n_components = 3             # Número de componentes del GMM (ajusta para ver más o menos elipses)

# === CARGA Y EXTRACCIÓN DE MFCC ===
y, sr = librosa.load(audio_path, sr=None)
mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
mfccs_T = mfccs.T  # Transponer para tener vectores fila

# === ESPECTROGRAMA DE MFCC ===
plt.figure(figsize=(10, 4))
librosa.display.specshow(mfccs[dim_plot, :], x_axis='time', sr=sr)
plt.colorbar(label='Magnitud')
plt.title(f'Espectrograma MFCC')
plt.ylabel('Coeficiente MFCC')
plt.tight_layout()
plt.show()

# === MODELO GMM SOBRE DOS DIMENSIONES ===
X = mfccs_T[:, dim_plot]
gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=42)
gmm.fit(X)
labels = gmm.predict(X)

# === GRAFICA DE DISPERSIÓN CON ELIPSES DE COMPONENTES ===
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=10, alpha=0.5)

for i in range(n_components):
    mean = gmm.means_[i]
    cov = gmm.covariances_[i]
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    angle = np.degrees(np.arctan2(*eigvecs[:, 0][::-1]))
    width, height = 2 * np.sqrt(eigvals)

    elipse = Ellipse(xy=mean, width=width, height=height, angle=angle,
                     edgecolor='red', fc='none', lw=2, label=f'Componente {i+1}')
    ax.add_patch(elipse)

ax.set_title(f'Dispersión MFCC {dim_plot[0]+1} vs MFCC {dim_plot[1]+1} con GMM ({n_components} componentes)')
ax.set_xlabel(f'MFCC {dim_plot[0]+1}')
ax.set_ylabel(f'MFCC {dim_plot[1]+1}')
ax.grid(True)
plt.tight_layout()
plt.show()

# === IMPRESIÓN DE VECTORES MFCC EN TERMINAL ===
print("\n=== VECTORES MFCC ===")
for i, vec in enumerate(mfccs_T):
    print(f"Frame {i}: {vec.tolist()}")
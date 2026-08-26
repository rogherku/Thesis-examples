import librosa
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.mixture import GaussianMixture

# === CONFIGURACIÓN ===
ubm_audio = '02-d-06-0007_10.wav'         # Audio para entrenar el UBM
adapt_audio = '01-d-02-0007_10.wav'     # Audio para adaptar el modelo
n_mfcc = 13
dim_plot = [0, 1]                   # MFCC 1 y 2
n_components = 2
tau = 16

# === FUNCIONES AUXILIARES ===
def extract_mfcc(path, n_mfcc, dims):
    y, sr = librosa.load(path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc).T
    return mfcc[:, dims]

def draw_ellipse(ax, mean, cov, color, label=None):
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    angle = np.degrees(np.arctan2(*eigvecs[:, 0][::-1]))
    width, height = 2 * np.sqrt(eigvals)
    ell = Ellipse(xy=mean, width=width, height=height, angle=angle,
                  edgecolor=color, fc='none', lw=2, label=label)
    ax.add_patch(ell)
    ax.plot(mean[0], mean[1], color[0] + 'o')

# === EXTRACCIÓN DE MFCCs ===
X_ubm = extract_mfcc(ubm_audio, n_mfcc, dim_plot)
X_adapt = extract_mfcc(adapt_audio, n_mfcc, dim_plot)

# === ENTRENAMIENTO DEL UBM ===
ubm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=42)
ubm.fit(X_ubm)

# === ADAPTACIÓN MAP ===
adapted_means = []
for k in range(n_components):
    responsibilities = ubm.predict_proba(X_adapt)[:, k]
    n_k = np.sum(responsibilities)
    weighted_sum = np.dot(responsibilities, X_adapt)
    mu_k = weighted_sum / n_k
    alpha_k = n_k / (n_k + tau)
    mu_map = alpha_k * mu_k + (1 - alpha_k) * ubm.means_[k]
    adapted_means.append(mu_map)

adapted_means = np.array(adapted_means)

# === GRAFICAR ===
fig, ax = plt.subplots(figsize=(8, 6))

for k in range(n_components):
    mean_ubm = ubm.means_[k]
    cov_ubm = ubm.covariances_[k]
    draw_ellipse(ax, mean_ubm, cov_ubm, 'blue', label='UBM' if k == 0 else None)

    mean_adapt = adapted_means[k]
    draw_ellipse(ax, mean_adapt, cov_ubm, 'red', label='Adaptado' if k == 0 else None)

    ax.arrow(mean_ubm[0], mean_ubm[1],
             mean_adapt[0] - mean_ubm[0],
             mean_adapt[1] - mean_ubm[1],
             color='gray', width=0.01, head_width=0.2, length_includes_head=True)

ax.set_title('Adaptación MAP en GMM-UBM')
ax.set_xlabel(f'MFCC Coeficiente {dim_plot[0]+1}')
ax.set_ylabel(f'MFCC Coeficiente {dim_plot[1]+1}')
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.show()
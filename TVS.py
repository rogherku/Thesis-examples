import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA

# ---------------------------------------------------------
# 1. Cargar todos los .wav y extraer MFCC
# ---------------------------------------------------------
def load_mfcc_from_folder(folder, sr=16000, n_mfcc=20):
    mfcc_list = []
    file_list = []

    for fname in os.listdir(folder):
        if fname.lower().endswith(".wav"):
            path = os.path.join(folder, fname)
            print(f"Cargando: {path}")
            y, sr = librosa.load(path, sr=sr)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc).T  # frames x feats

            mfcc_list.append(mfcc)
            file_list.append(fname)

    return mfcc_list, file_list

# ---------------------------------------------------------
# 2. Entrenar UBM (GMM) con todos los MFCC concatenados
# ---------------------------------------------------------
def train_ubm(mfcc_list, n_components=32):
    all_feats = np.vstack(mfcc_list)  # concatenar todos los frames
    print(f"Entrenando UBM con {all_feats.shape[0]} frames...")

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="diag",
        max_iter=200,
        verbose=1
    )
    gmm.fit(all_feats)
    return gmm

# ---------------------------------------------------------
# 3. Calcular supervector de medias adaptadas por locución
#    (MAP aproximado usando responsabilidades del GMM)
# ---------------------------------------------------------
def get_supervector_means(mfcc, ubm):
    # responsabilidades (posteriores gamma_c(t))
    gamma = ubm.predict_proba(mfcc)          # shape: (T, C)
    N = np.sum(gamma, axis=0) + 1e-8         # ocupaciones
    F = gamma.T @ mfcc                       # (C x D)

    # medias adaptadas (tipo MAP simplificado)
    means_ubm = ubm.means_                   # (C x D)
    adapted_means = F / N[:, None]          # (C x D)

    # supervector: concatenar todas las medias adaptadas
    supervec = adapted_means.flatten()      # (C*D,)
    return supervec

def get_all_supervectors(mfcc_list, ubm):
    supervecs = []
    for mfcc in mfcc_list:
        sv = get_supervector_means(mfcc, ubm)
        supervecs.append(sv)
    return np.array(supervecs)

# ---------------------------------------------------------
# 4. Reducir supervectores a 2D con PCA (pseudo-i-vectors)
# ---------------------------------------------------------
def reduce_to_2d(supervecs, n_components=2):
    pca = PCA(n_components=n_components)
    w_2d = pca.fit_transform(supervecs)
    return w_2d, pca

# ---------------------------------------------------------
# 5. Graficar la figura Y
# ---------------------------------------------------------
def plot_space_2d(w_2d, filenames):
    plt.figure(figsize=(8, 6))
    plt.scatter(w_2d[:, 0], w_2d[:, 1], c="tab:blue")

    # Opcional: etiquetar puntos con el nombre del archivo (si no son demasiados)
    for i, name in enumerate(filenames):
        plt.annotate(name, (w_2d[i, 0], w_2d[i, 1]), fontsize=8, alpha=0.7)

    plt.title("Espacio de variabilidad total (representación 2D aproximada)")
    plt.xlabel("Componente 1")
    plt.ylabel("Componente 2")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
# 6. MAIN: solo cambias la carpeta
# ---------------------------------------------------------
if __name__ == "__main__":
    folder = r"wav"  # CAMBIA ESTO

    # 1) Cargar MFCC de todos los .wav
    mfcc_list, filenames = load_mfcc_from_folder(folder)

    # 2) Entrenar UBM
    ubm = train_ubm(mfcc_list, n_components=32)

    # 3) Obtener supervectores de medias adaptadas para cada archivo
    supervecs = get_all_supervectors(mfcc_list, ubm)

    # 4) Reducir a 2D (pseudo i-vectors)
    w_2d, pca = reduce_to_2d(supervecs, n_components=2)

    # 5) Graficar
    plot_space_2d(w_2d, filenames)
import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA


# ---------------------------------------------------------
# 1. Cargar MFCCs de todos los .wav
# ---------------------------------------------------------
def load_mfcc_from_folder(folder, sr=16000, n_mfcc=20):
    mfcc_list = []
    file_list = []

    for fname in os.listdir(folder):
        if fname.lower().endswith(".wav"):
            path = os.path.join(folder, fname)
            print(f"Cargando: {path}")
            y, sr = librosa.load(path, sr=sr)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc).T
            mfcc_list.append(mfcc)
            file_list.append(fname)

    return mfcc_list, file_list


# ---------------------------------------------------------
# 2. Entrenar UBM (GMM)
# ---------------------------------------------------------
def train_ubm(mfcc_list, n_components=32):
    all_feats = np.vstack(mfcc_list)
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
# 3. Obtener supervector de medias adaptadas
# ---------------------------------------------------------
def get_supervector_means(mfcc, ubm):
    gamma = ubm.predict_proba(mfcc)      # responsabilidades
    N = np.sum(gamma, axis=0) + 1e-8
    F = gamma.T @ mfcc                   # (C x D)

    means_ubm = ubm.means_
    adapted_means = F / N[:, None]

    return adapted_means.flatten()


def get_all_supervectors(mfcc_list, ubm):
    supervecs = []
    for mfcc in mfcc_list:
        sv = get_supervector_means(mfcc, ubm)
        supervecs.append(sv)
    return np.array(supervecs)


# ---------------------------------------------------------
# 4. PCA para simular subespacios JFA
# ---------------------------------------------------------
def apply_pca(supervecs, n_components=6):
    pca = PCA(n_components=n_components)
    W = pca.fit_transform(supervecs)
    return W, pca


# ---------------------------------------------------------
# 5. Graficar subespacio de hablante (V)
# ---------------------------------------------------------
def plot_jfa_speaker(W, filenames):
    plt.figure(figsize=(8, 6))
    plt.scatter(W[:, 0], W[:, 1], c="tab:blue")

    for i, name in enumerate(filenames):
        plt.annotate(name, (W[i, 0], W[i, 1]), fontsize=8)

    plt.title("Subespacio de hablante (JFA-V)")
    plt.xlabel("Componente 1")
    plt.ylabel("Componente 2")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# 6. Graficar subespacio de canal (U)
# ---------------------------------------------------------
def plot_jfa_channel(W, filenames):
    plt.figure(figsize=(8, 6))
    plt.scatter(W[:, 2], W[:, 3], c="tab:red")

    for i, name in enumerate(filenames):
        plt.annotate(name, (W[i, 2], W[i, 3]), fontsize=8)

    plt.title("Subespacio de canal (JFA-U)")
    plt.xlabel("Componente 3")
    plt.ylabel("Componente 4")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# 7. MAIN — Solo cambias la carpeta
# ---------------------------------------------------------
if __name__ == "__main__":
    folder = r"wav"  # CAMBIA ESTO

    # 1) Cargar MFCCs
    mfcc_list, filenames = load_mfcc_from_folder(folder)

    # 2) Entrenar UBM
    ubm = train_ubm(mfcc_list, n_components=32)

    # 3) Supervectores
    supervecs = get_all_supervectors(mfcc_list, ubm)

    # 4) PCA (simulación de JFA)
    W, pca = apply_pca(supervecs, n_components=6)

    # 5) Graficar subespacio de hablante
    plot_jfa_speaker(W, filenames)

    # 6) Graficar subespacio de canal
    plot_jfa_channel(W, filenames)
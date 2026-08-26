import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

# === 1. Extracción de MFCCs ===
def extract_mfcc(file_path, n_mfcc=13):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfcc.T  # Transponer para tener frames como filas

# === 2. Entrenamiento del UBM ===
def train_ubm(mfcc_list, n_components=16):
    all_features = np.vstack(mfcc_list)
    ubm = GaussianMixture(n_components=n_components, covariance_type='diag', max_iter=100)
    ubm.fit(all_features)
    return ubm

# === 3. Adaptación MAP (simplificada) ===
def adapt_gmm(ubm, mfcc, relevance_factor=16):
    n_components = ubm.n_components
    responsibilities = ubm.predict_proba(mfcc)
    n_k = responsibilities.sum(axis=0)
    alpha_k = n_k / (n_k + relevance_factor)

    adapted_means = np.zeros_like(ubm.means_)
    for k in range(n_components):
        weighted_sum = np.dot(responsibilities[:, k], mfcc)
        if n_k[k] > 0:
            mle_mean = weighted_sum / n_k[k]
            adapted_means[k] = alpha_k[k] * mle_mean + (1 - alpha_k[k]) * ubm.means_[k]
        else:
            adapted_means[k] = ubm.means_[k]

    adapted_gmm = GaussianMixture(n_components=n_components, covariance_type='diag')
    adapted_gmm.weights_ = ubm.weights_
    adapted_gmm.means_ = adapted_means
    adapted_gmm.covariances_ = ubm.covariances_
    adapted_gmm.precisions_cholesky_ = ubm.precisions_cholesky_
    return adapted_gmm

# === 4. Evaluación ===
def score_gmm(gmm, mfcc):
    return gmm.score(mfcc) * len(mfcc)  # log-likelihood total

# === 5. Visualización del LLR ===
def plot_llr(scores, ubm_score, save_path='grafica_llr.png'):
    speakers = list(scores.keys())
    values = list(scores.values())
    llrs = [s - ubm_score for s in values]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(speakers, llrs, color=['#4CAF50' if llr > 0 else '#F44336' for llr in llrs])
    plt.axhline(0, color='gray', linestyle='--')
    plt.title('Log-Likelihood Ratio (LLR) por hablante', fontsize=14)
    plt.ylabel('LLR = logρ(X|modelo adaptado) - logρ(X|UBM)')
    plt.grid(axis='y', linestyle='--', alpha=0.6)

    for bar, llr in zip(bars, llrs):
        plt.text(bar.get_x() + bar.get_width()/2.0, bar.get_height() + 1, f'{llr:.2f}', ha='center', va='bottom', fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()

# === 6. Flujo principal ===
def main():
    ubm_data = []
    speaker_models = {}
    test_audio = 'test.wav'  # Audio a identificar

    # === Corpus para el UBM ===
    for file in os.listdir('ubm_corpus'):
        mfcc = extract_mfcc(os.path.join('ubm_corpus', file))
        ubm_data.append(mfcc)

    ubm = train_ubm(ubm_data)

    # === Adaptar modelos de hablantes ===
    for speaker in os.listdir('speakers'):
        mfcc = extract_mfcc(os.path.join('speakers', speaker))
        speaker_models[speaker] = adapt_gmm(ubm, mfcc)

    # === Evaluar audio de prueba ===
    test_mfcc = extract_mfcc(test_audio)
    scores = {spk: score_gmm(model, test_mfcc) for spk, model in speaker_models.items()}
    ubm_score = score_gmm(ubm, test_mfcc)
    predicted = max(scores, key=scores.get)

    print("Identificado como:", predicted)
    print("Verosimilitud UBM:", ubm_score)
    for spk, score in scores.items():
        print(f"{spk}: Verosimilitud = {score:.2f}, LLR = {score - ubm_score:.2f}")

    # === Generar gráfica del LLR ===
    plot_llr(scores, ubm_score)

if __name__ == "__main__":
    main()
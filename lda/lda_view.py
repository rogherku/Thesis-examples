import os
import numpy as np
import matplotlib.pyplot as plt
import librosa
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# -----------------------------
# CONFIGURACIÓN
# -----------------------------
audio_folder = "dataset"   # carpeta con subcarpetas por locutor
n_mfcc = 13

# -----------------------------
# CARGA Y EXTRACCIÓN DE FEATURES
# -----------------------------
X = []
y = []
label_map = {}

label_id = 0

for speaker in os.listdir(audio_folder):
    speaker_path = os.path.join(audio_folder, speaker)
    if not os.path.isdir(speaker_path):
        continue

    label_map[label_id] = speaker

    for file in os.listdir(speaker_path):
        if file.endswith(".wav"):
            filepath = os.path.join(speaker_path, file)

            signal, sr = librosa.load(filepath, sr=None)
            mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc)

            ivector = np.mean(mfcc, axis=1)  # simulación de i-vector
            X.append(ivector)
            y.append(label_id)

    label_id += 1

X = np.array(X)
y = np.array(y)

# Usamos solo 2 dimensiones para visualización
X_2d = X[:, :2]

# -----------------------------
# CÁLCULO DE MEDIAS
# -----------------------------
classes = np.unique(y)
means = []
for c in classes:
    means.append(np.mean(X_2d[y == c], axis=0))
means = np.array(means)

global_mean = np.mean(X_2d, axis=0)

# -----------------------------
# FIGURA 1: Dispersión dentro de clases
# -----------------------------
plt.figure()
for c in classes:
    plt.scatter(
        X_2d[y == c, 0],
        X_2d[y == c, 1],
        label=f"Clase {c}"
    )
plt.title("Figura 1: Dispersión dentro de clases (SW)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()

# -----------------------------
# FIGURA 2: Dispersión entre clases
# -----------------------------
plt.figure()
for c in classes:
    plt.scatter(
        X_2d[y == c, 0],
        X_2d[y == c, 1]
    )

# Medias de clase
plt.scatter(means[:, 0], means[:, 1], marker='x', s=100)
plt.scatter(global_mean[0], global_mean[1], marker='o', s=120)

plt.title("Figura 2: Dispersión entre clases (SB)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

# -----------------------------
# CÁLCULO LDA
# -----------------------------
lda = LinearDiscriminantAnalysis(n_components=1)
lda.fit(X_2d, y)

# dirección discriminante
w = lda.coef_[0]
w = w / np.linalg.norm(w)

# -----------------------------
# FIGURA 3: PROYECCIÓN SOBRE v1 EN LA MISMA GRÁFICA
# -----------------------------
fig, ax = plt.subplots()

colors = ["blue", "green", "magenta", "orange", "red"]

# Dibujar puntos originales
for i, c in enumerate(classes):
    data = X_2d[y == c]
    ax.scatter(data[:,0], data[:,1], color=colors[i], alpha=0.7)

    # Elipse de covarianza
    #draw_ellipse(ax, data, colors[i])

    # Media de clase
    ax.scatter(means[i,0], means[i,1],
               color=colors[i], marker='x', s=120)

    ax.text(means[i,0], means[i,1],
            f"  m{i+1}",
            fontsize=10,
            color=colors[i],
            weight='bold')

# Media global
ax.scatter(global_mean[0], global_mean[1],
           color='black', marker='o', s=150)
ax.text(global_mean[0], global_mean[1], "  μ",
        fontsize=12, weight='bold')

# Dirección discriminante v1
scale = np.max(np.linalg.norm(X_2d - global_mean, axis=1))
line = np.array([
    global_mean - w * scale,
    global_mean + w * scale
])
ax.plot(line[:,0], line[:,1], color='black', linewidth=2)
ax.text(line[1,0], line[1,1], "  v1",
        fontsize=12, weight='bold')

# Proyección de cada punto sobre v1
for i in range(len(X_2d)):
    x = X_2d[i]

    # vector desde la media global
    vec = x - global_mean

    # proyección escalar
    proj_length = np.dot(vec, w)

    # punto proyectado
    x_proj = global_mean + proj_length * w

    # línea punteada hacia la proyección
    ax.plot([x[0], x_proj[0]],
            [x[1], x_proj[1]],
            linestyle='dashed',
            linewidth=0.8,
            color='gray',
            alpha=0.6)

    # punto proyectado
    ax.scatter(x_proj[0], x_proj[1],
               color='black',
               s=20,
               alpha=0.7)

# Estética tipo paper
ax.set_title("Proyección de las muestras sobre la dirección discriminante del LDA")
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(alpha=0.2)

plt.axis('equal')
plt.show()


# -----------------------------
# FIGURA 4: Proyección final
# -----------------------------
X_lda = lda.transform(X_2d)

plt.figure()
for c in classes:
    plt.scatter(
        X_lda[y == c],
        np.zeros_like(X_lda[y == c]),
        label=f"Clase {c}"
    )

plt.title("Figura 4: Proyección final en la dirección LDA")
plt.xlabel("Componente LDA")
plt.yticks([])
plt.legend()
plt.show()

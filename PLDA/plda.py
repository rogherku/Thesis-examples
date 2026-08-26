import os
import librosa
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# ==========================================
# 1. FUNCIÓN PARA LEER AUDIOS Y EXTRAER CARACTERÍSTICAS
# ==========================================
def extraer_caracteristicas_carpeta(ruta_base):
    # Filtrar solo carpetas (ignorando archivos sueltos como .DS_Store)
    locutores = [d for d in os.listdir(ruta_base) if os.path.isdir(os.path.join(ruta_base, d))]
    locutores.sort()
    
    if len(locutores) < 2:
        raise ValueError("Debe haber al menos 2 subcarpetas (locutores) en la ruta base.")
    
    locutor1_nombre = locutores[0]
    locutor2_nombre = locutores[1]
    
    datos_locutor1 = []
    datos_locutor2 = []
    
    print(f"Procesando audios de: {locutor1_nombre} y {locutor2_nombre}...")
    
    # Procesar Locutor 1
    ruta_loc1 = os.path.join(ruta_base, locutor1_nombre)
    for archivo in os.listdir(ruta_loc1):
        if archivo.endswith('.wav'):
            ruta_audio = os.path.join(ruta_loc1, archivo)
            y, sr = librosa.load(ruta_audio, sr=16000)
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
            mfccs_mean = np.mean(mfccs.T, axis=0)
            datos_locutor1.append(mfccs_mean)
            
    # Procesar Locutor 2
    ruta_loc2 = os.path.join(ruta_base, locutor2_nombre)
    for archivo in os.listdir(ruta_loc2):
        if archivo.endswith('.wav'):
            ruta_audio = os.path.join(ruta_loc2, archivo)
            y, sr = librosa.load(ruta_audio, sr=16000)
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
            mfccs_mean = np.mean(mfccs.T, axis=0)
            datos_locutor2.append(mfccs_mean)
            
    return np.array(datos_locutor1), np.array(datos_locutor2), locutor1_nombre, locutor2_nombre

# ==========================================
# 2. PROCESAMIENTO Y REDUCCIÓN DE DIMENSIONALIDAD (PCA a 2D)
# ==========================================
# ---> CAMBIA ESTO POR LA RUTA REAL DE TUS AUDIOS <---
ruta_audios = "dataset" 

caract_loc1, caract_loc2, nombre1, nombre2 = extraer_caracteristicas_carpeta(ruta_audios)

# Combinamos los datos para generar el espacio bidimensional
todos_los_datos = np.vstack((caract_loc1, caract_loc2))
pca = PCA(n_components=2)
datos_2d = pca.fit_transform(todos_los_datos)

num_muestras_loc1 = len(caract_loc1)
locutor1_2d = datos_2d[:num_muestras_loc1]
locutor2_2d = datos_2d[num_muestras_loc1:]

# Cálculos geométricos del PLDA
mu_global = np.mean(datos_2d, axis=0)
identidad_loc1 = np.mean(locutor1_2d, axis=0)
identidad_loc2 = np.mean(locutor2_2d, axis=0)

# ==========================================
# 3. GENERACIÓN DE LAS 3 GRÁFICAS
# ==========================================

# --- ETAPA 1: Espacio de Observaciones Iniciales ---
plt.figure(figsize=(10, 7))
plt.title("Etapa 1: Espacio de Observaciones Iniciales", fontsize=14, pad=15)
plt.scatter(mu_global[0], mu_global[1], color='black', marker='*', s=300, label=r'Media Global ($\mu$)', zorder=5)

plt.scatter(locutor1_2d[:, 0], locutor1_2d[:, 1], color='dodgerblue', s=60, label=rf'Grabaciones {nombre1} ($x_{{1,j}}$)', zorder=3)
plt.scatter(locutor2_2d[:, 0], locutor2_2d[:, 1], color='tomato', s=60, label=rf'Grabaciones {nombre2} ($x_{{2,j}}$)', zorder=3)

# Vectores totales desde la media a cada observación
for p in locutor1_2d:
    plt.annotate('', xy=p, xytext=mu_global, arrowprops=dict(arrowstyle='->', color='dodgerblue', alpha=0.4))
for p in locutor2_2d:
    plt.annotate('', xy=p, xytext=mu_global, arrowprops=dict(arrowstyle='->', color='tomato', alpha=0.4))

plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()

# --- ETAPA 2: Hipótesis de Centros de Identidad ---
plt.figure(figsize=(10, 7))
plt.title("Etapa 2: Hipótesis de Centros de Identidad", fontsize=14, pad=15)
plt.scatter(mu_global[0], mu_global[1], color='black', marker='*', s=300, label=r'Media Global ($\mu$)', zorder=5)

plt.scatter(locutor1_2d[:, 0], locutor1_2d[:, 1], color='dodgerblue', s=60, alpha=0.6, label=rf'Grabaciones {nombre1} ($x_{{1,j}}$)', zorder=3)
plt.scatter(locutor2_2d[:, 0], locutor2_2d[:, 1], color='tomato', s=60, alpha=0.6, label=rf'Grabaciones {nombre2} ($x_{{2,j}}$)', zorder=3)

# Mostrar solo las X (Identidades puras)
plt.scatter(identidad_loc1[0], identidad_loc1[1], color='darkblue', marker='X', s=150, label='Identidad Latente 1', zorder=4)
plt.scatter(identidad_loc2[0], identidad_loc2[1], color='darkred', marker='X', s=150, label='Identidad Latente 2', zorder=4)

plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()

# --- ETAPA 3: Descomposición Generativa Final ---
plt.figure(figsize=(10, 7))
plt.title("Etapa 3: Descomposición Generativa Final (Post-EM)", fontsize=14, pad=15)
plt.scatter(mu_global[0], mu_global[1], color='black', marker='*', s=300, label=r'Media Global ($\mu$)', zorder=5)

plt.scatter(locutor1_2d[:, 0], locutor1_2d[:, 1], color='dodgerblue', s=60, label=rf'Grabaciones {nombre1} ($x_{{1,j}}$)', zorder=3)
plt.scatter(locutor2_2d[:, 0], locutor2_2d[:, 1], color='tomato', s=60, label=rf'Grabaciones {nombre2} ($x_{{2,j}}$)', zorder=3)

plt.scatter(identidad_loc1[0], identidad_loc1[1], color='darkblue', marker='X', s=150, zorder=4)
plt.scatter(identidad_loc2[0], identidad_loc2[1], color='darkred', marker='X', s=150, zorder=4)

# Flechas de subespacio de identidad (phi * y_i)
plt.annotate('', xy=identidad_loc1, xytext=mu_global, arrowprops=dict(facecolor='darkblue', width=2, headwidth=8, alpha=0.7))
plt.text((mu_global[0] + identidad_loc1[0])/2, (mu_global[1] + identidad_loc1[1])/2 + 0.5, r'$\phi y_1$', fontsize=14, color='darkblue', fontweight='bold')

plt.annotate('', xy=identidad_loc2, xytext=mu_global, arrowprops=dict(facecolor='darkred', width=2, headwidth=8, alpha=0.7))
plt.text((mu_global[0] + identidad_loc2[0])/2 - 0.5, (mu_global[1] + identidad_loc2[1])/2 - 0.5, r'$\phi y_2$', fontsize=14, color='darkred', fontweight='bold')

# Flechas de ruido residual (Epsilon)
for i in range(len(locutor1_2d)):
    plt.annotate('', xy=locutor1_2d[i], xytext=identidad_loc1, arrowprops=dict(edgecolor='gray', arrowstyle='->', linestyle='dashed'))
    if i == 0:
        plt.text(locutor1_2d[i, 0] + 0.2, locutor1_2d[i, 1] + 0.2, r'$\epsilon_{1,1}$', fontsize=12)

for i in range(len(locutor2_2d)):
    plt.annotate('', xy=locutor2_2d[i], xytext=identidad_loc2, arrowprops=dict(edgecolor='gray', arrowstyle='->', linestyle='dashed'))
    if i == 0:
        plt.text(locutor2_2d[i, 0] - 0.5, locutor2_2d[i, 1] - 0.3, r'$\epsilon_{2,1}$', fontsize=12)

plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='best')
plt.tight_layout()

# Mostrar todas las gráficas generadas
plt.show()
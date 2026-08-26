import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import librosa
import librosa.display

# 1. CARGAR AUDIO REAL Y EXTRAER MFCC
ruta_audio = "01-a-01-0001_1.wav"  # <--- CAMBIA ESTO POR TU ARCHIVO REAL
y, sr = librosa.load(ruta_audio, sr=16000)

# Extraemos 13 coeficientes MFCC
# hop_length=160 significa ventanas de 10ms (estándar en Kaldi)
mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=160, n_fft=512)

# Normalizamos los MFCC para que los colores resalten mejor en la gráfica
mfccs_norm = (mfccs - np.mean(mfccs)) / np.std(mfccs)

# Tomamos un fragmento de 50 frames (aprox 0.5 segundos) donde haya voz
# Puedes cambiar el 'inicio_frame' para buscar la parte "más bonita" del espectrograma
inicio_frame = 100 
Z = mfccs_norm[:, inicio_frame : inicio_frame + 50]

# 2. CONFIGURACIÓN DE LA GRÁFICA
plt.style.use('default')
fig, ax = plt.subplots(figsize=(10, 6))

# Mostramos los MFCC reales en la mitad inferior
ax.imshow(Z, aspect='auto', cmap='viridis', origin='lower', extent=[0, 50, 0, 13], alpha=0.9)

# Configurar ejes
ax.set_ylim(-3, 26)
ax.set_xlim(0, 50)
ax.set_yticks([])
ax.set_xticks([])
ax.set_ylabel("13 Coeficientes MFCC (Audio Real)", fontsize=12, fontweight='bold', labelpad=10)
ax.set_xlabel("Tiempo (Frames de 10ms)", fontsize=12, fontweight='bold', labelpad=15)

# Flecha del eje temporal
ax.annotate('', xy=(48, -1.5), xytext=(2, -1.5), arrowprops=dict(arrowstyle="->", lw=2, color='black'))

# 3. DIBUJAR LA VENTANA DE CONTEXTO (t-2 a t+2)
t_center = 25 
labels = ['t-2', 't-1', 't', 't+1', 't+2']

for i, offset in enumerate([-2, -1, 0, 1, 2]):
    t_curr = t_center + offset
    color_borde = '#ff3333' if offset == 0 else 'white'
    grosor_borde = 2.5 if offset == 0 else 1.5
    
    rect = patches.Rectangle((t_curr - 0.5, 0), 1, 13, linewidth=grosor_borde, 
                             edgecolor=color_borde, facecolor='white', alpha=0.25, zorder=2)
    ax.add_patch(rect)
    ax.text(t_curr, -2.5, labels[i], ha='center', va='top', fontsize=11, fontweight='bold', color='black')

# Recuadro punteado global
rect_context = patches.Rectangle((t_center - 2.5, 0), 5, 13, linewidth=2, 
                                 edgecolor='orange', facecolor='none', linestyle='--', zorder=3)
ax.add_patch(rect_context)
ax.text(t_center, 13.5, "Ventana de Contexto Temporal", ha='center', va='bottom', 
        color='#cc7a00', fontsize=11, fontweight='bold')

# 4. DIBUJAR EL NODO TDNN
node_x = t_center
node_y = 21
circle = patches.Circle((node_x, node_y), radius=1.5, edgecolor='#0055aa', facecolor='#e6f2ff', lw=2, zorder=4)
ax.add_patch(circle)

ax.text(node_x, node_y, "$\Sigma$", ha='center', va='center', fontsize=18, fontweight='bold', color='#0055aa')

ax.text(node_x, node_y + 2, "Capa Oculta TDNN\n(Activación en el instante $t$)", 
        ha='center', va='bottom', fontsize=11, fontweight='bold', 
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.9))

# 5. CONECTAR LOS FRAMES CON EL NODO
for offset in [-2, -1, 0, 1, 2]:
    t_curr = t_center + offset
    grosor_flecha = 2 if offset == 0 else 1
    color_flecha = '#ff3333' if offset == 0 else 'gray'
    
    ax.annotate('', xy=(node_x, node_y - 1.5), xytext=(t_curr, 13),
                arrowprops=dict(arrowstyle="-|>", lw=grosor_flecha, color=color_flecha), zorder=1)

plt.tight_layout()
plt.savefig("figura_31_tdnn_real.png", dpi=300, bbox_inches='tight')
plt.show()
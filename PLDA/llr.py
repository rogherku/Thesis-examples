import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. DATOS SIMULADOS (Reemplaza con tus proyecciones PCA reales si las tienes a mano)
# ==========================================
np.random.seed(42)
mu_global = np.array([0, 0])

# Centroides de identidad (Las "X" post-EM)
identidad_loc1 = np.array([35, 15])
identidad_loc2 = np.array([-40, -10])

# Generamos algunas grabaciones previas para dar contexto
locutor1_2d = np.random.multivariate_normal(identidad_loc1, [[40, 15], [15, 30]], 4)
locutor2_2d = np.random.multivariate_normal(identidad_loc2, [[35, -10], [-10, 40]], 4)

# ==========================================
# 2. EL CASO FORENSE (Nuevas muestras dubitadas)
# ==========================================
# Muestra Dubitada A (Realmente es del Hablante 1)
x_dub_A = identidad_loc1 + np.array([-8, 12]) # Le sumamos algo de ruido

# Muestra Dubitada B (Realmente es del Hablante 2)
x_dub_B = identidad_loc2 + np.array([10, -5]) # Le sumamos algo de ruido

# ==========================================
# 3. GRÁFICA
# ==========================================
plt.figure(figsize=(11, 7))
plt.title("Figura D: Evaluación LLR de muestras dubitadas en el espacio PLDA", fontsize=14, pad=15)

# Elementos base
plt.scatter(mu_global[0], mu_global[1], color='black', marker='*', s=300, label=r'Media Global ($\mu$)', zorder=5)

plt.scatter(identidad_loc1[0], identidad_loc1[1], color='darkblue', marker='X', s=150, label='Modelo Indubitado Hablante 1', zorder=4)
plt.scatter(identidad_loc2[0], identidad_loc2[1], color='darkred', marker='X', s=150, label='Modelo Indubitado Hablante 2', zorder=4)

# Fondo de grabaciones históricas (opaco para no distraer)
plt.scatter(locutor1_2d[:, 0], locutor1_2d[:, 1], color='dodgerblue', s=40, alpha=0.3, zorder=2)
plt.scatter(locutor2_2d[:, 0], locutor2_2d[:, 1], color='tomato', s=40, alpha=0.3, zorder=2)

# Muestras Dubitadas (La Evidencia)
plt.scatter(x_dub_A[0], x_dub_A[1], color='lime', marker='D', s=120, edgecolors='black', label=r'Muestra Dubitada A ($x_{dub\_A}$)', zorder=6)
plt.scatter(x_dub_B[0], x_dub_B[1], color='yellow', marker='D', s=120, edgecolors='black', label=r'Muestra Dubitada B ($x_{dub\_B}$)', zorder=6)

# ==========================================
# 4. ANOTACIONES DE LLR (Simuladas para el ejemplo)
# ==========================================
# Comparación Hablante 1 vs Dubitada A
plt.annotate('', xy=x_dub_A, xytext=identidad_loc1, arrowprops=dict(edgecolor='green', arrowstyle='<->', linestyle='solid', lw=2))
plt.text((identidad_loc1[0] + x_dub_A[0])/2 - 5, (identidad_loc1[1] + x_dub_A[1])/2 + 3, 
         "LLR = +18.5\n(Match)", color='green', fontweight='bold', fontsize=11, bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1))

# Comparación Hablante 1 vs Dubitada B
plt.annotate('', xy=x_dub_B, xytext=identidad_loc1, arrowprops=dict(edgecolor='red', arrowstyle='<->', linestyle='solid', lw=2))
plt.text((identidad_loc1[0] + x_dub_B[0])/2 + 2, (identidad_loc1[1] + x_dub_B[1])/2, 
         "LLR = -24.2\n(Non-Match)", color='red', fontweight='bold', fontsize=11, bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1))

plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='lower right')
plt.tight_layout()

plt.show()
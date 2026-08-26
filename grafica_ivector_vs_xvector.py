import matplotlib.pyplot as plt

# 1. TUS DATOS DE LA TABLA 3
# Ordenados de "Abundancia" a "Escasez" para mostrar la degradación
particiones = ['80% / 20%', '60% / 40%', '50% / 50%', '40% / 50%', '30% / 50%', '20% / 50%']
ivector_eer = [2.68, 2.38, 2.07, 2.70, 3.76, 7.77]
xvector_eer = [2.80, 2.97, 3.49, 4.59, 8.42, 23.36]

# 2. CONFIGURACIÓN DEL LIENZO
plt.style.use('default')
fig, ax = plt.subplots(figsize=(10, 6))

# 3. DIBUJAR LAS LÍNEAS
# i-vector (Azul, sólido, estable)
ax.plot(particiones, ivector_eer, marker='o', linewidth=3, markersize=8, 
        color='#0055aa', label='Sistema Clásico: i-vector (200) + AS-Norm')

# x-vector (Rojo, punteado, agresivo)
ax.plot(particiones, xvector_eer, marker='s', linewidth=3, markersize=8, 
        color='#cc0000', linestyle='--', label='Estado del Arte: x-vector (TDNN) Crudo')

# 4. ESTILIZADO DE EJES Y CUADRÍCULA
ax.set_ylabel('Tasa de Igual Error (EER %)', fontsize=12, fontweight='bold')
ax.set_xlabel('Curva de Degradación (Entrenamiento / Prueba)', fontsize=12, fontweight='bold', labelpad=10)

# Cuadrícula para facilitar la lectura
ax.grid(True, linestyle=':', alpha=0.7, color='gray')
ax.set_axisbelow(True)

# 5. ANOTACIONES ESPECIALES (El "Golpe Final")
# Resaltar el mejor punto del i-vector
ax.annotate('Punto Óptimo (2.07%)', xy=(2, 2.07), xytext=(2, 6),
            arrowprops=dict(facecolor='#0055aa', shrink=0.05, width=1.5, headwidth=6),
            ha='center', fontsize=10, fontweight='bold', color='#0055aa')

# Resaltar el colapso del x-vector
ax.annotate('Sobreajuste Catastrófico\n(23.36%)', xy=(5, 23.36), xytext=(4, 20),
            arrowprops=dict(facecolor='#cc0000', shrink=0.05, width=1.5, headwidth=6),
            ha='center', fontsize=10, fontweight='bold', color='#cc0000')

# 6. LEYENDA Y GUARDADO
ax.legend(loc='upper left', fontsize=11, framealpha=0.9, edgecolor='gray')
plt.title('Comparativa de Resiliencia Forense frente a la Escasez de Evidencia', 
          fontsize=14, fontweight='bold', pad=15)

plt.tight_layout()
plt.savefig("figura_34_comparativa_forense.png", dpi=300, bbox_inches='tight')
plt.show()
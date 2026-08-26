import numpy as np
import matplotlib.pyplot as plt

# 1. Leer el archivo de Kaldi y separar genuinos de impostores
targets = []
nontargets = []

with open('scores_test', 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) == 3:
            utt1, utt2, score = parts
            # Extraemos la identidad del hablante antes del guión bajo
            spk1 = utt1.split('_')[0]
            spk2 = utt2.split('_')[0]
            try:
                s = float(score)
                if spk1 == spk2:
                    targets.append(s) # Mismo locutor
                else:
                    nontargets.append(s) # Locutores distintos
            except:
                pass

# 2. Calcular FAR y FRR para cada umbral posible
targets = np.array(targets)
nontargets = np.array(nontargets)

all_scores = np.concatenate([targets, nontargets])
min_score = np.min(all_scores)
max_score = np.max(all_scores)
thresholds = np.linspace(min_score, max_score, 1000)

fars = []
frrs = []

for th in thresholds:
    far = np.sum(nontargets >= th) / len(nontargets) * 100
    frr = np.sum(targets < th) / len(targets) * 100
    fars.append(far)
    frrs.append(frr)

fars = np.array(fars)
frrs = np.array(frrs)

# 3. Encontrar el punto de intersección (EER)
diff = np.abs(fars - frrs)
eer_index = np.argmin(diff)
eer_th = thresholds[eer_index]
eer_val = (fars[eer_index] + frrs[eer_index]) / 2

# 4. Graficar la curva
plt.figure(figsize=(10, 6))
plt.plot(thresholds, fars, label='FAR (Falsa Aceptación)', color='#D32F2F', linewidth=2.5)
plt.plot(thresholds, frrs, label='FRR (Falso Rechazo)', color='#1976D2', linewidth=2.5)

# Marcar el EER
plt.plot(eer_th, eer_val, 'ko', markersize=8, label=f'EER ({eer_val:.2f}%)')
plt.axvline(x=eer_th, color='gray', linestyle='--', alpha=0.7)
plt.axhline(y=eer_val, color='gray', linestyle='--', alpha=0.7)

# Formato académico
plt.title('Figura 28. Intersección de curvas FAR y FRR (Cálculo del EER)', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Umbral de Decisión (Puntaje LLR)', fontsize=12)
plt.ylabel('Tasa de Error (%)', fontsize=12)

# Acercamiento a la zona de intersección
zoom = 150 
plt.xlim(eer_th - zoom, eer_th + zoom)
plt.ylim(0, eer_val * 3)

plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper center', fontsize=11)
plt.tight_layout()

# Guardar imagen en alta resolución
plt.savefig('figura_28_eer.png', dpi=300)
print(f"Gráfica generada con éxito. EER: {eer_val:.2f}%")
"""
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Cargar la señal de audio
y, sr = librosa.load('01-a-01-0001_1.wav', duration=2.5)

# Crear una figura
plt.figure(figsize=(12, 6))

# Graficar la señal de audio en el dominio del tiempo
librosa.display.waveshow(y, sr=sr)

# Añadir etiquetas y título
plt.title('Windowing')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')

# Añadir marcas en el eje x en intervalos de 0.25 segundos
plt.xticks(np.arange(0, 2.5, 0.25))

# Mostrar la gráfica
plt.tight_layout()
plt.show()
"""

"""
#Grafica el espectrograma del fft
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Cargar la señal de audio
y, sr = librosa.load('01-a-01-0001_1.wav', duration=2.5)

# Calcular la FFT de la ventana del audio
D = np.abs(librosa.stft(y))

# Convertir la amplitud a decibelios
D_dB = librosa.amplitude_to_db(D, ref=np.max)

# Crear una figura
plt.figure(figsize=(12, 6))

# Graficar el espectrograma de la FFT en 2D
librosa.display.specshow(D_dB, sr=sr, x_axis='time', y_axis='log', cmap='viridis')
plt.colorbar(format='%+2.0f dB')
plt.title('Espectrograma de la FFT de una Ventana del Audio')
plt.xlabel('Tiempo (s)')
plt.ylabel('Frecuencia (Hz)')

# Mostrar la gráfica
plt.tight_layout()
plt.show()
"""

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Cargar la señal de audio
y, sr = librosa.load('01-a-01-0001_1.wav', duration=2.5)

# Calcular la FFT de la ventana del audio
D = np.abs(librosa.stft(y))

# Aplicar el filtro de bancos Mel
mel_filter = librosa.filters.mel(sr=sr, n_fft=D.shape[0]*2-1)
mel_spectrogram = np.dot(mel_filter, D)

# Crear una figura
plt.figure(figsize=(12, 6))

# Graficar la señal de audio después de la FFT
plt.subplot(2, 1, 1)
plt.plot(D.T)
plt.title('Señal de Audio después de la FFT')
plt.xlabel('Tiempo (frames)')
plt.ylabel('Amplitud')

# Graficar la señal de audio después de aplicar el filtro de bancos Mel
plt.subplot(2, 1, 2)
for i in range(mel_spectrogram.shape[0]):
    plt.plot(mel_spectrogram[i, :], label=f'Filtro Mel {i+1}')
plt.title('Señal de Audio después de Aplicar el Filtro de Bancos Mel')
plt.xlabel('Tiempo (frames)')
plt.ylabel('Amplitud')
plt.legend()

# Mostrar la gráfica
plt.tight_layout()
plt.show()






"""
import librosa
import librosa.display
import matplotlib.pyplot as plt

# Cargar una señal de audio
y, sr = librosa.load('01-a-01-0001_1.wav')

# Calcular los MFCCs
mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

# Crear una figura con dos subgráficos
fig, ax = plt.subplots(2, 1, figsize=(10, 8))

# Graficar la señal de audio
librosa.display.waveshow(y, sr=sr, ax=ax[0])
ax[0].set_title('Señal de Audio')

# Graficar los MFCCs
librosa.display.specshow(mfccs, x_axis='time', ax=ax[1])
ax[1].set_title('MFCC')
plt.colorbar(librosa.display.specshow(mfccs, x_axis='time', ax=ax[1]), ax=ax[1])

plt.tight_layout()
plt.show()
"""
"""
import librosa
import librosa.display
import matplotlib.pyplot as plt

# Cargar una señal de audio
y, sr = librosa.load('01-a-01-0001_1.wav')

# Calcular los MFCCs
mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=24)

# Crear una figura con dos subgráficos
fig, ax = plt.subplots(2, 1, figsize=(10, 8))

# Graficar la señal de audio
librosa.display.waveshow(y, sr=sr, ax=ax[0])
ax[0].set_title('Señal de Audio')
ax[0].set_xlabel('Tiempo')
ax[0].set_ylabel('Amplitud')

# Graficar los MFCCs como señales de audio
for i in range(mfccs.shape[0]):
    ax[1].plot(mfccs[i, :], label=f'Coeficiente {i+1}')
ax[1].set_title('MFCCs como Señal de Audio')
ax[1].set_xlabel('Tiempo (marcos)')
ax[1].set_ylabel('Amplitud')
ax[1].legend()

plt.tight_layout()
plt.show()
"""

#Este código grafica los MFCC de diez audios distintos de la misma persona
"""
import librosa
import matplotlib.pyplot as plt

# Lista de rutas de archivos de audio
audio_files = ['01-a-01-0001_4.wav', '01-a-01-0001_3.wav']
# Crear una figura
plt.figure(figsize=(10, 8))

# Graficar los MFCCs de cada señal de audio
for i, file in enumerate(audio_files):
    y, sr = librosa.load(file)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=3)
    for j in range(mfccs.shape[0]):
        plt.plot(mfccs[j, :], label=f'Audio {i+1} Coeficiente {j+1}')

plt.title('MFCCs de Señales de Audio')
plt.xlabel('Tiempo (ventanas)')
plt.ylabel('Amplitud')
plt.legend()
plt.show()
"""

"""
import librosa
import librosa.display
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# Función para graficar la señal de audio y los MFCCs en el dominio del tiempo
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Función para graficar la señal de audio y los MFCCs en el dominio del tiempo
def plot_audio_and_mfcc_time(audio_path, ax1, ax2):
    y, sr = librosa.load(audio_path)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    
    # Graficar la señal de audio en el dominio del tiempo
    librosa.display.waveshow(y, sr=sr, ax=ax1)
    ax1.set_title('Señal de Audio en el Dominio del Tiempo')
    ax1.set_xlabel('Tiempo')
    ax1.set_ylabel('Amplitud')
    
    # Graficar los MFCCs como señales de audio en el dominio del tiempo
    for i in range(mfccs.shape[0]):
        ax2.plot(mfccs[i, :], label=f'Coeficiente {i+1}')
    ax2.set_title('MFCCs como Señal de Audio en el Dominio del Tiempo')
    ax2.set_xlabel('Tiempo (marcos)')
    ax2.set_ylabel('Amplitud')
    ax2.legend()

# Función para graficar los MFCCs en el dominio de la frecuencia en 2D
def plot_mfcc_spectrogram(audio_path, ax, fig):
    y, sr = librosa.load(audio_path)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    
    # Graficar el espectrograma de los MFCCs en 2D
    img = librosa.display.specshow(mfccs, sr=sr, x_axis='time', ax=ax)
    ax.set_title('Espectrograma de MFCCs')
    ax.set_xlabel('Tiempo')
    ax.set_ylabel('Coeficientes')
    fig.colorbar(img, ax=ax)

# Crear la primera figura para la señal de audio y los MFCCs en el dominio del tiempo
fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
plot_audio_and_mfcc_time('01-a-01-0001_7.wav', ax1, ax2)
plt.tight_layout()
plt.show()

# Crear la segunda figura para los espectrogramas de los MFCCs de dos audios distintos en el dominio de la frecuencia
fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(12, 10))
plot_mfcc_spectrogram('01-a-01-0001_1.wav', ax3, fig2)
plot_mfcc_spectrogram('01-a-01-0001_7.wav', ax4, fig2)
plt.tight_layout()
plt.show()
"""
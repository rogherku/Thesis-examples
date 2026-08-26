"""import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

# Parámetros de audio
sr = 22050  # frecuencia de muestreo
n_fft = 2048  # tamaño de la FFT
n_mels = 10  # número de filtros de Mel

# Crear el banco de filtros de Mel
mel_filters = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)

# Graficar los filtros de Mel
plt.figure(figsize=(10, 6))
for i in range(n_mels):
    plt.plot(mel_filters[i], label=f'Filtro {i+1}')
plt.title('Banco de Filtros de Mel')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Amplitud')
plt.legend(loc='best')
plt.grid(True)
plt.show()
"""

#Comparativa de espectrogramas
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

# Cargar una señal de audio de ejemplo
audio_path = librosa.example('trumpet')
y, sr = librosa.load('01-a-01-0001_1.wav', duration=2.5)

# Parámetros de la FFT
n_fft = 2048
hop_length = 512

# Transformada de Fourier de la señal
D = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))

# Crear el banco de filtros de Mel
n_mels = 10
mel_filters = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)

# Aplicar el banco de filtros de Mel
mel_spectrogram = np.dot(mel_filters, D**2)

# Graficar la señal de audio y el banco de filtros de Mel
plt.figure(figsize=(12, 8))

# Señal de audio original
plt.subplot(3, 1, 1)
librosa.display.waveshow(y, sr=sr)
plt.title('Señal de Audio Original')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')

# Espectrograma de la FFT
plt.subplot(3, 1, 2)
librosa.display.specshow(librosa.amplitude_to_db(D, ref=np.max), sr=sr, hop_length=hop_length, x_axis='time', y_axis='log')
plt.colorbar(format='%+2.0f dB')
plt.title('Espectrograma (FFT)')
plt.xlabel('Tiempo (s)')
plt.ylabel('Frecuencia (Hz)')

# Espectrograma con los filtros de Mel
plt.subplot(3, 1, 3)
librosa.display.specshow(librosa.amplitude_to_db(mel_spectrogram, ref=np.max), sr=sr, hop_length=hop_length, x_axis='time', y_axis='mel')
plt.colorbar(format='%+2.0f dB')
plt.title('Espectrograma con Filtros de Mel')
plt.xlabel('Tiempo (s)')
plt.ylabel('Frecuencia Mel')

plt.tight_layout()
plt.show()


#FTT y banco de filtros
"""import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

# Cargar una señal de audio de ejemplo
audio_path = librosa.example('trumpet')
#y, sr = librosa.load(audio_path, sr=None)
y, sr = librosa.load('01-a-01-0001_1.wav')

# Parámetros de la FFT
n_fft = 2048
hop_length = 512

# Transformada de Fourier de la señal
D = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))

# Crear el banco de filtros de Mel
n_mels = 10
mel_filters = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)

# Aplicar el banco de filtros de Mel
mel_spectrogram = np.dot(mel_filters, D**2)

# Graficar los filtros de Mel
plt.figure(figsize=(14, 8))

# FFT de la señal de audio
plt.subplot(2, 1, 1)
frequencies = np.linspace(0, sr/2, int(1 + n_fft//2))
plt.plot(frequencies, np.mean(D, axis=1), label='FFT de la señal de audio')
plt.title('FFT de la Señal de Audio Original')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Amplitud')
plt.grid(True)
plt.legend()

# Banco de Filtros de Mel sobre el espectro de frecuencia
plt.subplot(2, 1, 2)
for i in range(n_mels):
    plt.plot(frequencies, mel_filters[i], label=f'Filtro {i+1}')
plt.title('Banco de Filtros de Mel')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Amplitud')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()
"""

#Comparativa de la FFT con el banco de filtros de MEL
"""import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

# Cargar una señal de audio de ejemplo
audio_path = librosa.example('trumpet')
y, sr = librosa.load('01-a-01-0001_1.wav')

# Parámetros de la FFT
n_fft = 2048
hop_length = 512

# Transformada de Fourier de la señal
D = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))

# Crear el banco de filtros de Mel
n_mels = 10
mel_filters = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)

# Aplicar el banco de filtros de Mel
mel_spectrogram = np.dot(mel_filters, D**2)

# Calcular la media del espectrograma con los filtros de Mel para compararlo con la FFT original
mean_mel_spectrogram = np.mean(mel_spectrogram, axis=1)

# Graficar la comparación
plt.figure(figsize=(14, 8))

frequencies = np.linspace(0, sr/2, int(1 + n_fft//2))

# FFT de la señal de audio original
plt.plot(frequencies, np.mean(D, axis=1), label='FFT de la señal de audio original')
# Espectrograma después del banco de filtros de Mel
plt.plot(librosa.mel_frequencies(n_mels=n_mels, fmin=0, fmax=sr/2), mean_mel_spectrogram, label='Espectrograma con filtros de Mel', linestyle='--')

plt.title('Comparación entre la FFT de la Señal de Audio Original y el Espectrograma con Filtros de Mel')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Amplitud')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
"""
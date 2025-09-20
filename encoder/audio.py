from scipy.ndimage.morphology import binary_dilation
from encoder.params_data import *
from pathlib import Path
from typing import Optional, Union
from warnings import warn
import numpy as np
import librosa
import struct

try:
    import webrtcvad
except:
    warn("Não foi possível importar 'webrtcvad'. Este pacote permite a remoção de ruído e é recomendado.")
    webrtcvad=None

int16_max = (2 ** 15) - 1


def preprocess_wav(fpath_or_wav: Union[str, Path, np.ndarray],
                   source_sr: Optional[int] = None,
                   normalize: Optional[bool] = True,
                   trim_silence: Optional[bool] = True):
    """
    Aplica as operações de pré-processamento usadas no treinamento do Codificador de Locutor a uma forma de onda
    seja em disco ou na memória. A forma de onda será reamostrada para corresponder aos hiperparâmetros de dados.

    :param fpath_or_wav: um caminho de arquivo para um arquivo de áudio (muitas extensões são suportadas, não
    apenas .wav), ou a forma de onda como um array numpy de floats.
    :param source_sr: se passar uma forma de onda de áudio, a taxa de amostragem da forma de onda antes
    do pré-processamento. Após o pré-processamento, a taxa de amostragem da forma de onda corresponderá aos hiperparâmetros
    de dados. Se passar um caminho de arquivo, a taxa de amostragem será detectada automaticamente e
    este argumento será ignorado.
    """
    # Carregar o wav do disco, se necessário
    if isinstance(fpath_or_wav, str) or isinstance(fpath_or_wav, Path):
        wav, source_sr = librosa.load(str(fpath_or_wav), sr=None)
    else:
        wav = fpath_or_wav
    
    # Reamostrar o wav, se necessário
    if source_sr is not None and source_sr != sampling_rate:
        wav = librosa.resample(wav, source_sr, sampling_rate)
        
    # Aplicar o pré-processamento: normalizar o volume e encurtar os silêncios longos
    if normalize:
        wav = normalize_volume(wav, audio_norm_target_dBFS, increase_only=True)
    if webrtcvad and trim_silence:
        wav = trim_long_silences(wav)
    
    return wav


def wav_to_mel_spectrogram(wav):
    """
    Deriva um espectrograma mel pronto para ser usado pelo codificador a partir de uma forma de onda de áudio pré-processada.
    Nota: este não é um espectrograma log-mel.
    """
    frames = librosa.feature.melspectrogram(
        wav,
        sampling_rate,
        n_fft=int(sampling_rate * mel_window_length / 1000),
        hop_length=int(sampling_rate * mel_window_step / 1000),
        n_mels=mel_n_channels
    )
    return frames.astype(np.float32).T


def trim_long_silences(wav):
    """
    Garante que os segmentos sem voz na forma de onda não permaneçam mais longos que um
    limiar determinado pelos parâmetros VAD em params.py.

    :param wav: a forma de onda bruta como um array numpy de floats
    :return: a mesma forma de onda com os silêncios aparados (comprimento <= comprimento original do wav)
    """
    # Calcular o tamanho da janela de detecção de voz
    samples_per_window = (vad_window_length * sampling_rate) // 1000
    
    # Aparar o final do áudio para ter um múltiplo do tamanho da janela
    wav = wav[:len(wav) - (len(wav) % samples_per_window)]
    
    # Converter a forma de onda float para PCM mono de 16 bits
    pcm_wave = struct.pack("%dh" % len(wav), *(np.round(wav * int16_max)).astype(np.int16))
    
    # Realizar a detecção de ativação de voz
    voice_flags = []
    vad = webrtcvad.Vad(mode=3)
    for window_start in range(0, len(wav), samples_per_window):
        window_end = window_start + samples_per_window
        voice_flags.append(vad.is_speech(pcm_wave[window_start * 2:window_end * 2],
                                         sample_rate=sampling_rate))
    voice_flags = np.array(voice_flags)
    
    # Suavizar a detecção de voz com uma média móvel
    def moving_average(array, width):
        array_padded = np.concatenate((np.zeros((width - 1) // 2), array, np.zeros(width // 2)))
        ret = np.cumsum(array_padded, dtype=float)
        ret[width:] = ret[width:] - ret[:-width]
        return ret[width - 1:] / width
    
    audio_mask = moving_average(voice_flags, vad_moving_average_width)
    audio_mask = np.round(audio_mask).astype(np.bool)
    
    # Dilatar as regiões com voz
    audio_mask = binary_dilation(audio_mask, np.ones(vad_max_silence_length + 1))
    audio_mask = np.repeat(audio_mask, samples_per_window)
    
    return wav[audio_mask == True]


def normalize_volume(wav, target_dBFS, increase_only=False, decrease_only=False):
    if increase_only and decrease_only:
        raise ValueError("Tanto increase_only quanto decrease_only estão definidos")
    dBFS_change = target_dBFS - 10 * np.log10(np.mean(wav ** 2))
    if (dBFS_change < 0 and increase_only) or (dBFS_change > 0 and decrease_only):
        return wav
    return wav * (10 ** (dBFS_change / 20))

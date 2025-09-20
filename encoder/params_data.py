

## Mel-filterbank
mel_window_length = 25  # Em milissegundos
mel_window_step = 10    # Em milissegundos
mel_n_channels = 40


## Áudio
sampling_rate = 16000
# Número de quadros do espectrograma em uma declaração parcial
partials_n_frames = 160     # 1600 ms
# Número de quadros do espectrograma na inferência
inference_n_frames = 80     #  800 ms


## Detecção de Atividade de Voz (VAD)
# Tamanho da janela do VAD. Deve ser 10, 20 ou 30 milissegundos.
# Isso define a granularidade do VAD. Não deve precisar ser alterado.
vad_window_length = 30  # Em milissegundos
# Número de quadros para fazer a média ao realizar o suavização da média móvel.
# Quanto maior este valor, maiores devem ser as variações do VAD para não serem suavizadas.
vad_moving_average_width = 8
# Número máximo de quadros silenciosos consecutivos que um segmento pode ter.
vad_max_silence_length = 6


## Normalização de volume de áudio
audio_norm_target_dBFS = -30


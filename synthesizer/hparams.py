import ast
import pprint

class HParams(object):
    def __init__(self, **kwargs): self.__dict__.update(kwargs)
    def __setitem__(self, key, value): setattr(self, key, value)
    def __getitem__(self, key): return getattr(self, key)
    def __repr__(self): return pprint.pformat(self.__dict__)

    def parse(self, string):
        # Sobrescreve hparams de uma string de pares nome=valor separados por vírgula
        if len(string) > 0:
            overrides = [s.split("=") for s in string.split(",")]
            keys, values = zip(*overrides)
            keys = list(map(str.strip, keys))
            values = list(map(str.strip, values))
            for k in keys:
                self.__dict__[k] = ast.literal_eval(values[keys.index(k)])
        return self

hparams = HParams(
        ### Processamento de Sinal (usado tanto no sintetizador quanto no vocoder)
        sample_rate = 16000,
        n_fft = 800,
        num_mels = 80,
        hop_size = 200,                             # Tacotron usa deslocamento de quadro de 12.5 ms (definido como sample_rate * 0.0125)
        win_size = 800,                             # Tacotron usa comprimento de quadro de 50 ms (definido como sample_rate * 0.050)
        fmin = 55,
        min_level_db = -100,
        ref_level_db = 20,
        max_abs_value = 4.,                         # O gradiente explode se for muito grande, convergência prematura se for muito pequeno.
        preemphasis = 0.97,                         # Coeficiente de filtro a ser usado se preemphasize for True
        preemphasize = True,

        ### Tacotron Text-to-Speech (TTS)
        tts_embed_dims = 512,                       # Dimensão de embedding para as entradas de grafemas/fonemas
        tts_encoder_dims = 256,
        tts_decoder_dims = 128,
        tts_postnet_dims = 512,
        tts_encoder_K = 5,
        tts_lstm_dims = 1024,
        tts_postnet_K = 5,
        tts_num_highways = 4,
        tts_dropout = 0.5,
        tts_cleaner_names = ["english_cleaners"],
        tts_stop_threshold = -3.4,                  # Valor abaixo do qual a geração de áudio termina.
                                                    # Por exemplo, para um intervalo de [-4, 4], isso
                                                    # terminará a sequência no primeiro
                                                    # quadro que tem todos os valores < -3.4

        ### Treinamento do Tacotron
        tts_schedule = [(2,  1e-3,  20_000,  12),   # Cronograma de treinamento progressivo
                        (2,  5e-4,  40_000,  12),   # (r, lr, step, batch_size)
                        (2,  2e-4,  80_000,  12),   #
                        (2,  1e-4, 160_000,  12),   # r = fator de redução (# de quadros mel
                        (2,  3e-5, 320_000,  12),   #     sintetizados para cada iteração do decodificador)
                        (2,  1e-5, 640_000,  12)],  # lr = taxa de aprendizado

        tts_clip_grad_norm = 1.0,                   # limita a norma do gradiente para evitar explosão - defina como None se não for necessário
        tts_eval_interval = 500,                    # Número de passos entre a avaliação do modelo (geração de amostras)
                                                    # Defina como -1 para gerar após completar a época, ou 0 para desabilitar

        tts_eval_num_samples = 1,                   # Gera este número de amostras

        ### Pré-processamento de Dados
        max_mel_frames = 900,
        rescale = True,
        rescaling_max = 0.9,
        synthesis_batch_size = 16,                  # Para pré-processamento e inferência do vocoder.

        ### Visualização Mel e Griffin-Lim
        signal_normalization = True,
        power = 1.5,
        griffin_lim_iters = 60,

        ### Opções de processamento de áudio
        fmax = 7600,                                # Não deve exceder (sample_rate // 2)
        allow_clipping_in_normalization = True,     # Usado quando signal_normalization = True
        clip_mels_length = True,                    # Se verdadeiro, descarta amostras que excedem max_mel_frames
        use_lws = False,                            # "Recuperação rápida de fase de espectrograma usando somas ponderadas locais"
        symmetric_mels = True,                      # Define o intervalo mel para [-max_abs_value, max_abs_value] se True,
                                                    #               e [0, max_abs_value] se False
        trim_silence = True,                        # Use com sample_rate de 16000 para melhores resultados

        ### SV2TTS
        speaker_embedding_size = 256,               # Dimensão para o embedding do locutor
        silence_min_duration_split = 0.4,           # Duração em segundos de um silêncio para uma declaração ser dividida
        utterance_min_duration = 1.6,               # Duração em segundos abaixo da qual as declarações são descartadas
        )

def hparams_debug_string():
    return str(hparams)


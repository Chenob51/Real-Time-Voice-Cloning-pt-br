from synthesizer.hparams import hparams as _syn_hp


# Configurações de áudio------------------------------------------------------------------------
# Corresponde aos valores do sintetizador
sample_rate = _syn_hp.sample_rate
n_fft = _syn_hp.n_fft
num_mels = _syn_hp.num_mels
hop_length = _syn_hp.hop_size
win_length = _syn_hp.win_size
fmin = _syn_hp.fmin
min_level_db = _syn_hp.min_level_db
ref_level_db = _syn_hp.ref_level_db
mel_max_abs_value = _syn_hp.max_abs_value
preemphasis = _syn_hp.preemphasis
apply_preemphasis = _syn_hp.preemphasize

bits = 9                            # profundidade de bits do sinal
mu_law = True                       # Recomendado para suprimir ruído se usar bits brutos em hp.voc_mode
                                    # abaixo


# WAVERNN / VOCODER --------------------------------------------------------------------------------
voc_mode = 'RAW'                    # 'RAW' (softmax em bits brutos) ou 'MOL' (amostra de 
# mistura de logísticas)
voc_upsample_factors = (5, 5, 8)    # NB - isso precisa fatorar corretamente hop_length
voc_rnn_dims = 512
voc_fc_dims = 512
voc_compute_dims = 128
voc_res_out_dims = 128
voc_res_blocks = 10

# Treinamento
voc_batch_size = 100
voc_lr = 1e-4
voc_gen_at_checkpoint = 5           # número de amostras a serem geradas em cada checkpoint
voc_pad = 2                         # isso preencherá a entrada para que o resnet possa 'ver' mais 
                                    # do que o comprimento da entrada
voc_seq_len = hop_length * 5        # deve ser um múltiplo de hop_length

# Geração / Síntese
voc_gen_batched = True              # geração em lote de enunciado único muito rápida (tempo real+)
voc_target = 8000                   # número alvo de amostras a serem geradas em cada entrada de lote
voc_overlap = 400                   # número de amostras para crossfading entre lotes


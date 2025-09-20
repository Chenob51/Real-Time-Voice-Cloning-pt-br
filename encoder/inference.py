from encoder.params_data import *
from encoder.model import SpeakerEncoder
from encoder.audio import preprocess_wav   # Queremos expor esta função daqui
from matplotlib import cm
from encoder import audio
from pathlib import Path
import numpy as np
import torch

_model = None # type: SpeakerEncoder
_device = None # type: torch.device


def load_model(weights_fpath: Path, device=None):
    """
    Carrega o modelo na memória. Se esta função não for explicitamente chamada, ela será executada na
    primeira chamada para embed_frames() com o arquivo de pesos padrão.

    :param weights_fpath: o caminho para os pesos do modelo salvo.
    :param device: um dispositivo torch ou o nome de um dispositivo torch (por exemplo, "cpu", "cuda"). O
    modelo será carregado e executado neste dispositivo. As saídas, no entanto, sempre estarão na cpu.
    Se None, o padrão será sua GPU se estiver disponível, caso contrário, sua CPU.
    """
    # TODO: Acho que o carregamento lento do codificador pode ter algo a ver com o dispositivo em que
    #   foi salvo. Vale a pena investigar.
    global _model, _device
    if device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        _device = torch.device(device)
    _model = SpeakerEncoder(_device, torch.device("cpu"))
    checkpoint = torch.load(weights_fpath, _device)
    _model.load_state_dict(checkpoint["model_state"])
    _model.eval()
    print("Codificador \"%s\" carregado e treinado até o passo %d" % (weights_fpath.name, checkpoint["step"]))


def is_loaded():
    return _model is not None


def embed_frames_batch(frames_batch):
    """
    Calcula embeddings para um lote de espectrogramas mel.

    :param frames_batch: um lote mel de espectrograma como um array numpy de float32 com forma
    (batch_size, n_frames, n_channels)
    :return: os embeddings como um array numpy de float32 com forma (batch_size, model_embedding_size)
    """
    if _model is None:
        raise Exception("O modelo não foi carregado. Chame load_model() antes da inferência.")

    frames = torch.from_numpy(frames_batch).to(_device)
    embed = _model.forward(frames).detach().cpu().numpy()
    return embed


def compute_partial_slices(n_samples, partial_utterance_n_frames=partials_n_frames,
                           min_pad_coverage=0.75, overlap=0.5):
    """
    Calcula onde dividir uma forma de onda de declaração e seu espectrograma mel correspondente para obter
    declarações parciais de <partial_utterance_n_frames> cada. Tanto a forma de onda quanto as fatias do espectrograma mel
    são retornadas, para que cada forma de onda de declaração parcial corresponda ao
    seu espectrograma. Esta função assume que os parâmetros do espectrograma mel usados são aqueles
    definidos em params_data.py.

    Os intervalos retornados podem indexar além do comprimento da forma de onda. É
    recomendado que você preencha a forma de onda com zeros até wave_slices[-1].stop.

    :param n_samples: o número de amostras na forma de onda
    :param partial_utterance_n_frames: o número de quadros do espectrograma mel em cada declaração
    parcial
    :param min_pad_coverage: ao atingir a última declaração parcial, ela pode ou não ter
    quadros suficientes. Se pelo menos <min_pad_coverage> de <partial_utterance_n_frames> estiverem presentes,
    então a última declaração parcial será considerada, como se tivéssemos preenchido o áudio. Caso contrário,
    ela será descartada, como se tivéssemos cortado o áudio. Se não houver quadros suficientes para 1 declaração
    parcial, este parâmetro é ignorado para que a função sempre retorne pelo menos 1 fatia.
    :param overlap: o quanto a declaração parcial deve se sobrepor. Se definido como 0, as declarações
    parciais são inteiramente disjuntas.
    :return: as fatias da forma de onda e as fatias do espectrograma mel como listas de fatias de array. Indexe
    respectivamente a forma de onda e o espectrograma mel com essas fatias para obter as declarações
    parciais.
    """
    assert 0 <= overlap < 1
    assert 0 < min_pad_coverage <= 1

    samples_per_frame = int((sampling_rate * mel_window_step / 1000))
    n_frames = int(np.ceil((n_samples + 1) / samples_per_frame))
    frame_step = max(int(np.round(partial_utterance_n_frames * (1 - overlap))), 1)

    # Calcular as fatias
    wav_slices, mel_slices = [], []
    steps = max(1, n_frames - partial_utterance_n_frames + frame_step + 1)
    for i in range(0, steps, frame_step):
        mel_range = np.array([i, i + partial_utterance_n_frames])
        wav_range = mel_range * samples_per_frame
        mel_slices.append(slice(*mel_range))
        wav_slices.append(slice(*wav_range))

    # Avaliar se o preenchimento extra é justificado ou não
    last_wav_range = wav_slices[-1]
    coverage = (n_samples - last_wav_range.start) / (last_wav_range.stop - last_wav_range.start)
    if coverage < min_pad_coverage and len(mel_slices) > 1:
        mel_slices = mel_slices[:-1]
        wav_slices = wav_slices[:-1]

    return wav_slices, mel_slices


def embed_utterance(wav, using_partials=True, return_partials=False, **kwargs):
    """
    Calcula um embedding para uma única declaração.

    # TODO: lidar com múltiplos wavs para se beneficiar do batching na GPU
    :param wav: uma forma de onda de declaração pré-processada (veja audio.py) como um array numpy de float32
    :param using_partials: se True, a declaração é dividida em declarações parciais de
    <partial_utterance_n_frames> quadros e o embedding da declaração é calculado a partir de sua
    média normalizada. Se False, a declaração é calculada alimentando o espectrograma inteiro
    à rede.
    :param return_partials: se True, os embeddings parciais também serão retornados junto com as
    fatias wav que correspondem aos embeddings parciais.
    :param kwargs: argumentos adicionais para compute_partial_splits()
    :return: o embedding como um array numpy de float32 com forma (model_embedding_size,). Se
    <return_partials> for True, as declarações parciais como um array numpy de float32 com forma
    (n_partials, model_embedding_size) e as parciais wav como uma lista de fatias também serão
    retornadas. Se <using_partials> for simultaneamente definido como False, ambos esses valores serão None
    em vez disso.
    """
    # Processar a declaração inteira se não estiver usando parciais
    if not using_partials:
        frames = audio.wav_to_mel_spectrogram(wav)
        embed = embed_frames_batch(frames[None, ...])[0]
        if return_partials:
            return embed, None, None
        return embed

    # Calcular onde dividir a declaração em parciais e preencher se necessário
    wave_slices, mel_slices = compute_partial_slices(len(wav), **kwargs)
    max_wave_length = wave_slices[-1].stop
    if max_wave_length >= len(wav):
        wav = np.pad(wav, (0, max_wave_length - len(wav)), "constant")

    # Dividir a declaração em parciais
    frames = audio.wav_to_mel_spectrogram(wav)
    frames_batch = np.array([frames[s] for s in mel_slices])
    partial_embeds = embed_frames_batch(frames_batch)

    # Calcular o embedding da declaração a partir dos embeddings parciais
    raw_embed = np.mean(partial_embeds, axis=0)
    embed = raw_embed / np.linalg.norm(raw_embed, 2)

    if return_partials:
        return embed, partial_embeds, wave_slices
    return embed


def embed_speaker(wavs, **kwargs):
    raise NotImplemented()


def plot_embedding_as_heatmap(embed, ax=None, title="", shape=None, color_range=(0, 0.30)):
    import matplotlib.pyplot as plt
    if ax is None:
        ax = plt.gca()

    if shape is None:
        height = int(np.sqrt(len(embed)))
        shape = (height, -1)
    embed = embed.reshape(shape)

    cmap = cm.get_cmap()
    mappable = ax.imshow(embed, cmap=cmap)
    cbar = plt.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
    sm = cm.ScalarMappable(cmap=cmap)
    sm.set_clim(*color_range)

    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(title)


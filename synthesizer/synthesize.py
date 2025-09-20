import platform
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from synthesizer.hparams import hparams_debug_string
from synthesizer.models.tacotron import Tacotron
from synthesizer.synthesizer_dataset import SynthesizerDataset, collate_synthesizer
from synthesizer.utils import data_parallel_workaround
from synthesizer.utils.symbols import symbols


def run_synthesis(in_dir: Path, out_dir: Path, syn_model_fpath: Path, hparams):
    # Isso gera mels alinhados com a verdade fundamental para o treinamento do vocoder
    synth_dir = out_dir / "mels_gta"
    synth_dir.mkdir(exist_ok=True, parents=True)
    print(hparams_debug_string())

    # Verifica por GPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if hparams.synthesis_batch_size % torch.cuda.device_count() != 0:
            raise ValueError("`hparams.synthesis_batch_size` deve ser divisível uniformemente pelo número de GPUs!")
    else:
        device = torch.device("cpu")
    print("Sintetizador usando dispositivo:", device)

    # Instancia o modelo Tacotron
    model = Tacotron(embed_dims=hparams.tts_embed_dims,
                     num_chars=len(symbols),
                     encoder_dims=hparams.tts_encoder_dims,
                     decoder_dims=hparams.tts_decoder_dims,
                     n_mels=hparams.num_mels,
                     fft_bins=hparams.num_mels,
                     postnet_dims=hparams.tts_postnet_dims,
                     encoder_K=hparams.tts_encoder_K,
                     lstm_dims=hparams.tts_lstm_dims,
                     postnet_K=hparams.tts_postnet_K,
                     num_highways=hparams.tts_num_highways,
                     dropout=0., # Usa dropout zero para mels gta
                     stop_threshold=hparams.tts_stop_threshold,
                     speaker_embedding_size=hparams.speaker_embedding_size).to(device)

    # Carrega os pesos
    print("\nCarregando pesos em %s" % syn_model_fpath)
    model.load(syn_model_fpath)
    print("Pesos do Tacotron carregados do passo %d" % model.step)

    # Sintetiza usando o mesmo fator de redução que o modelo está atualmente treinado
    r = np.int32(model.r)

    # Define o modelo para o modo de avaliação (desabilita gradiente e zoneout)
    model.eval()

    # Inicializa o conjunto de dados
    metadata_fpath = in_dir.joinpath("train.txt")
    mel_dir = in_dir.joinpath("mels")
    embed_dir = in_dir.joinpath("embeds")

    dataset = SynthesizerDataset(metadata_fpath, mel_dir, embed_dir, hparams)
    collate_fn = partial(collate_synthesizer, r=r, hparams=hparams)
    data_loader = DataLoader(dataset, hparams.synthesis_batch_size, collate_fn=collate_fn, num_workers=2)

    # Gera mels GTA
    meta_out_fpath = out_dir / "synthesized.txt"
    with meta_out_fpath.open("w") as file:
        for i, (texts, mels, embeds, idx) in tqdm(enumerate(data_loader), total=len(data_loader)):
            texts, mels, embeds = texts.to(device), mels.to(device), embeds.to(device)

            # Paraleliza o modelo em GPUs usando workaround devido a bug do python
            if device.type == "cuda" and torch.cuda.device_count() > 1:
                _, mels_out, _ = data_parallel_workaround(model, texts, mels, embeds)
            else:
                _, mels_out, _, _ = model(texts, mels, embeds)

            for j, k in enumerate(idx):
                # Nota: os arquivos de saída de espectrograma mel e os de destino têm os mesmos nomes, apenas pastas diferentes
                mel_filename = Path(synth_dir).joinpath(dataset.metadata[k][1])
                mel_out = mels_out[j].detach().cpu().numpy().T

                # Usa o comprimento do mel da verdade fundamental para remover o preenchimento dos mels gerados
                mel_out = mel_out[:int(dataset.metadata[k][4])]

                # Grava o espectrograma no disco
                np.save(mel_filename, mel_out, allow_pickle=False)

                # Grava metadados no arquivo sintetizado
                file.write("|".join(dataset.metadata[k]))


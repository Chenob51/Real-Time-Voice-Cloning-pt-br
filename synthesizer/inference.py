import torch
from synthesizer import audio
from synthesizer.hparams import hparams
from synthesizer.models.tacotron import Tacotron
from synthesizer.utils.symbols import symbols
from synthesizer.utils.text import text_to_sequence
from vocoder.display import simple_table
from pathlib import Path
from typing import Union, List
import numpy as np
import librosa


class Synthesizer:
    sample_rate = hparams.sample_rate
    hparams = hparams

    def __init__(self, model_fpath: Path, verbose=True):
        """
        O modelo não é instanciado e carregado na memória até que seja necessário ou até que load() seja chamado.

        :param model_fpath: caminho para o arquivo do modelo treinado
        :param verbose: se False, imprime menos informações ao usar o modelo
        """
        self.model_fpath = model_fpath
        self.verbose = verbose

        # Verifica por GPU
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        if self.verbose:
            print("Sintetizador usando dispositivo:", self.device)

        # O modelo Tacotron será instanciado posteriormente no primeiro uso.
        self._model = None

    def is_loaded(self):
        """
        Se o modelo está carregado na memória.
        """
        return self._model is not None

    def load(self):
        """
        Instancia e carrega o modelo dado o arquivo de pesos que foi passado no construtor.
        """
        self._model = Tacotron(embed_dims=hparams.tts_embed_dims,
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
                               dropout=hparams.tts_dropout,
                               stop_threshold=hparams.tts_stop_threshold,
                               speaker_embedding_size=hparams.speaker_embedding_size).to(self.device)

        self._model.load(self.model_fpath)
        self._model.eval()

        if self.verbose:
            print("Sintetizador \"%s\" carregado e treinado até o passo %d" % (self.model_fpath.name, self._model.state_dict()["step"]))

    def synthesize_spectrograms(self, texts: List[str],
                                embeddings: Union[np.ndarray, List[np.ndarray]],
                                return_alignments=False):
        """
        Sintetiza espectrogramas mel a partir de textos e embeddings de locutor.

        :param texts: uma lista de N prompts de texto a serem sintetizados
        :param embeddings: um array numpy ou lista de embeddings de locutor com forma (N, 256)
        :param return_alignments: se True, uma matriz representando os alinhamentos entre os
        caracteres
        e cada passo de saída do decodificador será retornado para cada espectrograma
        :return: uma lista de N espectrogramas mel como arrays numpy com forma (80, Mi), onde Mi é o
        comprimento da sequência do espectrograma i, e possivelmente os alinhamentos.
        """
        # Carrega o modelo na primeira requisição.
        if not self.is_loaded():
            self.load()

        # Pré-processa as entradas de texto
        inputs = [text_to_sequence(text.strip(), hparams.tts_cleaner_names) for text in texts]
        if not isinstance(embeddings, list):
            embeddings = [embeddings]

        # Entradas em lote
        batched_inputs = [inputs[i:i+hparams.synthesis_batch_size]
                             for i in range(0, len(inputs), hparams.synthesis_batch_size)]
        batched_embeds = [embeddings[i:i+hparams.synthesis_batch_size]
                             for i in range(0, len(embeddings), hparams.synthesis_batch_size)]

        specs = []
        for i, batch in enumerate(batched_inputs, 1):
            if self.verbose:
                print(f"\n| Gerando {i}/{len(batched_inputs)}")

            # Preenche textos para que todos tenham o mesmo comprimento
            text_lens = [len(text) for text in batch]
            max_text_len = max(text_lens)
            chars = [pad1d(text, max_text_len) for text in batch]
            chars = np.stack(chars)

            # Empilha embeddings de locutor em um array 2D para processamento em lote
            speaker_embeds = np.stack(batched_embeds[i-1])

            # Converte para tensor
            chars = torch.tensor(chars).long().to(self.device)
            speaker_embeddings = torch.tensor(speaker_embeds).float().to(self.device)

            # Inferência
            _, mels, alignments = self._model.generate(chars, speaker_embeddings)
            mels = mels.detach().cpu().numpy()
            for m in mels:
                # Remove o silêncio do final de cada espectrograma
                while np.max(m[:, -1]) < hparams.tts_stop_threshold:
                    m = m[:, :-1]
                specs.append(m)

        if self.verbose:
            print("\n\nConcluído.\n")
        return (specs, alignments) if return_alignments else specs

    @staticmethod
    def load_preprocess_wav(fpath):
        """
        Carrega e pré-processa um arquivo de áudio sob as mesmas condições em que os arquivos de áudio foram usados para
        treinar o sintetizador.
        """
        wav = librosa.load(str(fpath), hparams.sample_rate)[0]
        if hparams.rescale:
            wav = wav / np.abs(wav).max() * hparams.rescaling_max
        return wav

    @staticmethod
    def make_spectrogram(fpath_or_wav: Union[str, Path, np.ndarray]):
        """
        Cria um espectrograma mel a partir de um arquivo de áudio da mesma maneira que os espectrogramas mel que
        foram alimentados ao sintetizador durante o treinamento.
        """
        if isinstance(fpath_or_wav, str) or isinstance(fpath_or_wav, Path):
            wav = Synthesizer.load_preprocess_wav(fpath_or_wav)
        else:
            wav = fpath_or_wav

        mel_spectrogram = audio.melspectrogram(wav, hparams).astype(np.float32)
        return mel_spectrogram

    @staticmethod
    def griffin_lim(mel):
        """
        Inverte um espectrograma mel usando Griffin-Lim. Espera-se que o espectrograma mel tenha sido construído
        com os mesmos parâmetros presentes em hparams.py.
        """
        return audio.inv_mel_spectrogram(mel, hparams)


def pad1d(x, max_len, pad_value=0):
    return np.pad(x, (0, max_len - len(x)), mode="constant", constant_values=pad_value)


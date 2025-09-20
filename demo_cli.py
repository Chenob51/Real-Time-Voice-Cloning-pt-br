import argparse
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from encoder import inference as encoder
from encoder.params_model import model_embedding_size as speaker_embedding_size
from synthesizer.inference import Synthesizer
from utils.argutils import print_args
from utils.default_models import ensure_default_models
from vocoder import inference as vocoder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("-e", "--enc_model_fpath", type=Path,
                        default="saved_models/default/encoder.pt",
                        help="Caminho para um codificador salvo")
    parser.add_argument("-s", "--syn_model_fpath", type=Path,
                        default="saved_models/default/synthesizer.pt",
                        help="Caminho para um sintetizador salvo")
    parser.add_argument("-v", "--voc_model_fpath", type=Path,
                        default="saved_models/default/vocoder.pt",
                        help="Caminho para um vocoder salvo")
    parser.add_argument("--cpu", action="store_true", help=\
        "Se True, o processamento é feito na CPU, mesmo quando uma GPU está disponível.")
    parser.add_argument("--no_sound", action="store_true", help=\
        "Se True, o áudio não será reproduzido.")
    parser.add_argument("--seed", type=int, default=None, help=\
        "Valor de semente de número aleatório opcional para tornar a toolbox determinística.")
    args = parser.parse_args()
    arg_dict = vars(args)
    print_args(args, parser)

    # Ocultar GPUs do Pytorch para forçar o processamento da CPU
    if arg_dict.pop("cpu"):
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    print("Executando um teste da sua configuração...\n")

    if torch.cuda.is_available():
        device_id = torch.cuda.current_device()
        gpu_properties = torch.cuda.get_device_properties(device_id)
        ## Imprimir algumas informações do ambiente (para fins de depuração)
        print("Encontradas %d GPUs disponíveis. Usando GPU %d (%s) com capacidade de computação %d.%d e "
            "%.1fGb de memória total.\n" %
            (torch.cuda.device_count(),
            device_id,
            gpu_properties.name,
            gpu_properties.major,
            gpu_properties.minor,
            gpu_properties.total_memory / 1e9))
    else:
        print("Usando CPU para inferência.\n")

    ## Carregar os modelos um por um.
    print("Preparando o codificador, o sintetizador e o vocoder...")
    ensure_default_models(Path("saved_models"))
    encoder.load_model(args.enc_model_fpath)
    synthesizer = Synthesizer(args.syn_model_fpath)
    vocoder.load_model(args.voc_model_fpath)


    ## Executar um teste
    print("Testando sua configuração com pequenas entradas.")
    # Encaminhar uma forma de onda de áudio de zeros que dura 1 segundo. Observe como podemos obter a taxa de amostragem
    # do codificador, que pode ser diferente.
    # Se você não está familiarizado com áudio digital, saiba que ele é codificado como um array de floats
    # (ou às vezes inteiros, mas principalmente floats neste projeto) variando de -1 a 1.
    # A taxa de amostragem é o número de valores (amostras) gravados por segundo, é definida como
    # 16000 para o codificador. Criar um array de comprimento <sampling_rate> sempre corresponderá
    # a um áudio de 1 segundo.
    print("\tTestando o codificador...")
    encoder.embed_utterance(np.zeros(encoder.sampling_rate))

    # Criar um embedding dummy. Normalmente você usaria o embedding que encoder.embed_utterance
    # retorna, mas aqui vamos criar um nós mesmos apenas para mostrar que é
    # possível.
    embed = np.random.rand(speaker_embedding_size)
    # Embeddings são normalizados L2 (isso não é importante aqui, mas se você quiser criar seus próprios
    # embeddings, será).
    embed /= np.linalg.norm(embed)
    # O sintetizador pode lidar com múltiplas entradas em lote. Vamos criar outro embedding para
    # ilustrar isso
    embeds = [embed, np.zeros(speaker_embedding_size)]
    texts = ["teste 1", "teste 2"]
    print("\tTestando o sintetizador... (carregar o modelo produzirá muito texto)")
    mels = synthesizer.synthesize_spectrograms(texts, embeds)

    # O vocoder sintetiza uma forma de onda por vez, mas é mais eficiente para as longas. Nós
    # podemos concatenar os espectrogramas mel em um único.
    mel = np.concatenate(mels, axis=1)
    # O vocoder pode receber uma função de callback para exibir a geração. Mais sobre isso depois. Por
    # enquanto, vamos simplesmente ocultá-lo assim:
    no_action = lambda *args: None
    print("\tTestando o vocoder...")
    # Para tornar este teste curto, passaremos um comprimento de destino curto. O comprimento do destino
    # é o comprimento dos segmentos wav que são processados em paralelo. Por exemplo, para áudio amostrado
    # a 16000 Hertz, um comprimento de destino de 8000 significa que o áudio de destino será cortado em pedaços de
    # 0.5 segundos que serão todos gerados juntos. Os parâmetros aqui são absurdamente curtos, e
    # isso tem um efeito prejudicial na qualidade do áudio. Os parâmetros padrão são
    # recomendados em geral.
    vocoder.infer_waveform(mel, target=200, overlap=50, progress_callback=no_action)

    print("Todos os testes passaram! Agora você pode sintetizar fala.\n\n")


    ## Geração interativa de fala
    print("Este é um exemplo de interface sem GUI para SV2TTS. O objetivo deste script é "
          "mostrar como você pode interligar este projeto facilmente com o seu próprio. Veja o código-fonte para "
          "uma explicação do que está acontecendo.\n")

    print("Loop de geração interativa")
    num_generated = 0
    while True:
        try:
            # Obter o caminho do arquivo de áudio de referência
            message = "Voz de referência: insira um caminho de arquivo de áudio de uma voz a ser clonada (mp3, " \
                      "wav, m4a, flac, ...):\n"
            in_fpath = Path(input(message).replace("\"", "").replace("\\'", ""))

            ## Calculando o embedding
            # Primeiro, carregamos o wav usando a função que o codificador de locutor fornece. Isso é
            # importante: há pré-processamento que deve ser aplicado.

            # Os dois métodos a seguir são equivalentes:
            # - Carregar diretamente do caminho do arquivo:
            preprocessed_wav = encoder.preprocess_wav(in_fpath)
            # - Se o wav já estiver carregado:
            original_wav, sampling_rate = librosa.load(str(in_fpath))
            preprocessed_wav = encoder.preprocess_wav(original_wav, sampling_rate)
            print("Arquivo carregado com sucesso")

            # Então derivamos o embedding. Existem muitas funções e parâmetros que o
            # codificador de locutor interfaceia. Estes são principalmente para pesquisa aprofundada. Você normalmente
            # usará apenas esta função (com seus parâmetros padrão):
            embed = encoder.embed_utterance(preprocessed_wav)
            print("Embedding criado")


            ## Gerando o espectrograma
            text = input("Escreva uma frase (+-20 palavras) para ser sintetizada:\n")

            # Se a semente for especificada, redefina a semente do torch e force o recarregamento do sintetizador
            if args.seed is not None:
                torch.manual_seed(args.seed)
                synthesizer = Synthesizer(args.syn_model_fpath)

            # O sintetizador funciona em lote, então você precisa colocar seus dados em uma lista ou array numpy
            texts = [text]
            embeds = [embed]
            # Se você souber quais são os alinhamentos da camada de atenção, pode recuperá-los aqui
            # passando return_alignments=True
            specs = synthesizer.synthesize_spectrograms(texts, embeds)
            spec = specs[0]
            print("Espectrograma mel criado")


            ## Gerando a forma de onda
            print("Sintetizando a forma de onda:")

            # Se a semente for especificada, redefina a semente do torch e recarregue o vocoder
            if args.seed is not None:
                torch.manual_seed(args.seed)
                vocoder.load_model(args.voc_model_fpath)

            # Sintetizar a forma de onda é bastante simples. Lembre-se de que quanto mais longo o
            # espectrograma, mais eficiente em termos de tempo o vocoder.
            generated_wav = vocoder.infer_waveform(spec)


            ## Pós-geração
            # Há um bug com sounddevice que faz com que o áudio corte um segundo antes, então nós
            # o preenchemos.
            generated_wav = np.pad(generated_wav, (0, synthesizer.sample_rate), mode="constant")

            # Cortar silêncios em excesso para compensar lacunas nos espectrogramas (problema #53)
            generated_wav = encoder.preprocess_wav(generated_wav)

            # Reproduzir o áudio (não bloqueante)
            if not args.no_sound:
                import sounddevice as sd
                try:
                    sd.stop()
                    sd.play(generated_wav, synthesizer.sample_rate)
                except sd.PortAudioError as e:
                    print("\nExceção capturada: %s" % repr(e))
                    print("Continuando sem reprodução de áudio. Suprima esta mensagem com a flag \"--no_sound\".\n")
                except:
                    raise

            # Salvar no disco
            filename = "demo_output_%02d.wav" % num_generated
            print(generated_wav.dtype)
            sf.write(filename, generated_wav.astype(np.float32), synthesizer.sample_rate)
            num_generated += 1
            print("\nSaída salva como %s\n\n" % filename)


        except Exception as e:
            print("Exceção capturada: %s" % repr(e))
            print("Reiniciando\n")

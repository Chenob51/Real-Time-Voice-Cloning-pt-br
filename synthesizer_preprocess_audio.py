from synthesizer.preprocess import preprocess_dataset
from synthesizer.hparams import hparams
from utils.argutils import print_args
from pathlib import Path
import argparse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pré-processa arquivos de áudio de conjuntos de dados, os codifica como espectrogramas mel "
                    "e os grava no disco. Arquivos de áudio também são salvos, para serem usados pelo "
                    "vocoder para treinamento.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("datasets_root", type=Path, help=\
        "Caminho para o diretório contendo seus conjuntos de dados LibriSpeech/TTS.")
    parser.add_argument("-o", "--out_dir", type=Path, default=argparse.SUPPRESS, help=\
        "Caminho para o diretório de saída que conterá os espectrogramas mel, os áudios e os "
        "embeddings. O padrão é <datasets_root>/SV2TTS/synthesizer/")
    parser.add_argument("-n", "--n_processes", type=int, default=4, help=\
        "Número de processos em paralelo.")
    parser.add_argument("-s", "--skip_existing", action="store_true", help=\
        "Se deve sobrescrever arquivos existentes com o mesmo nome. Útil se o pré-processamento foi "
        "interrompido.")
    parser.add_argument("--hparams", type=str, default="", help=\
        "Sobrescrições de hiperparâmetros como uma lista de pares nome-valor separados por vírgulas")
    parser.add_argument("--no_alignments", action="store_true", help=\
        "Use esta opção quando o conjunto de dados não incluir alinhamentos\
        (estes são usados para dividir arquivos de áudio longos em sub-enunciados.)")
    parser.add_argument("--datasets_name", type=str, default="LibriSpeech", help=\
        "Nome do diretório do conjunto de dados a ser processado.")
    parser.add_argument("--subfolders", type=str, default="train-clean-100,train-clean-360", help=\
        "Lista separada por vírgulas de subpastas a serem processadas dentro do diretório do seu conjunto de dados")
    args = parser.parse_args()

    # Processa os argumentos
    if not hasattr(args, "out_dir"):
        args.out_dir = args.datasets_root.joinpath("SV2TTS", "synthesizer")

    # Cria diretórios
    assert args.datasets_root.exists()
    args.out_dir.mkdir(exist_ok=True, parents=True)

    # Pré-processa o conjunto de dados
    print_args(args, parser)
    args.hparams = hparams.parse(args.hparams)
    preprocess_dataset(**vars(args))


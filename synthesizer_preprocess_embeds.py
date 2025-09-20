from synthesizer.preprocess import create_embeddings
from utils.argutils import print_args
from pathlib import Path
import argparse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cria embeddings para o sintetizador a partir dos enunciados do LibriSpeech.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("synthesizer_root", type=Path, help=\
        "Caminho para os dados de treinamento do sintetizador que contêm os áudios e o arquivo train.txt. "
        "Se você deixou tudo como padrão, deve ser <datasets_root>/SV2TTS/synthesizer/.")
    parser.add_argument("-e", "--encoder_model_fpath", type=Path,
                        default="saved_models/default/encoder.pt", help=\
        "Caminho para o seu modelo de codificador treinado.")
    parser.add_argument("-n", "--n_processes", type=int, default=4, help= \
        "Número de processos paralelos. Um codificador é criado para cada um, então você pode precisar diminuir "
        "este valor em GPUs com pouca memória. Defina-o como 1 se o CUDA não estiver feliz.")
    args = parser.parse_args()

    # Pré-processa o conjunto de dados
    print_args(args, parser)
    create_embeddings(**vars(args))


from pathlib import Path

from synthesizer.hparams import hparams
from synthesizer.train import train
from utils.argutils import print_args
import argparse


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id", type=str, help= \
        "Nome para este modelo. Por padrão, as saídas de treinamento serão armazenadas em saved_models/<run_id>/. Se um estado de modelo "
        "com o mesmo ID de execução foi salvo anteriormente, o treinamento será reiniciado a partir daí. Passe -f para sobrescrever os estados salvos "
        "e reiniciar do zero.")
    parser.add_argument("syn_dir", type=Path, help= \
        "Caminho para o diretório do sintetizador que contém os espectrogramas mel da verdade fundamental, "
        "os wavs e os embeddings.")
    parser.add_argument("-m", "--models_dir", type=Path, default="saved_models", help=\
        "Caminho para o diretório de saída que conterá os pesos do modelo salvo e os logs.")
    parser.add_argument("-s", "--save_every", type=int, default=1000, help= \
        "Número de passos entre as atualizações do modelo no disco. Defina como 0 para nunca salvar o "
        "modelo.")
    parser.add_argument("-b", "--backup_every", type=int, default=25000, help= \
        "Número de passos entre os backups do modelo. Defina como 0 para nunca fazer backups do "
        "modelo.")
    parser.add_argument("-f", "--force_restart", action="store_true", help= \
        "Não carrega nenhum modelo salvo e reinicia do zero.")
    parser.add_argument("--hparams", default="", help=\
        "Sobrescrições de hiperparâmetros como uma lista de pares nome=valor separados por vírgulas")
    args = parser.parse_args()
    print_args(args, parser)

    args.hparams = hparams.parse(args.hparams)

    # Executa o treinamento
    train(**vars(args))


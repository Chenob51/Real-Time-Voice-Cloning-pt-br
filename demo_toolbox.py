import argparse
import os
from pathlib import Path

from toolbox import Toolbox
from utils.argutils import print_args
from utils.default_models import ensure_default_models


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Executa a toolbox.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("-d", "--datasets_root", type=Path, help= \
        "Caminho para o diretório contendo seus conjuntos de dados. Veja toolbox/__init__.py para uma lista de "
        "conjuntos de dados suportados.", default=None)
    parser.add_argument("-m", "--models_dir", type=Path, default="saved_models",
                        help="Diretório contendo todos os modelos salvos")
    parser.add_argument("--cpu", action="store_true", help=\
        "Se True, toda a inferência será feita na CPU")
    parser.add_argument("--seed", type=int, default=None, help=\
        "Valor de semente de número aleatório opcional para tornar a toolbox determinística.")
    args = parser.parse_args()
    arg_dict = vars(args)
    print_args(args, parser)

    # Ocultar GPUs do Pytorch para forçar o processamento da CPU
    if arg_dict.pop("cpu"):
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    # Lembrar o usuário de baixar modelos pré-treinados se necessário
    ensure_default_models(args.models_dir)

    # Iniciar a toolbox
    Toolbox(**arg_dict)


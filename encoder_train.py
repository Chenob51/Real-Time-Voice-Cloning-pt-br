from utils.argutils import print_args
from encoder.train import train
from pathlib import Path
import argparse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Treina o codificador de locutor. Você deve ter executado encoder_preprocess.py primeiro.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("run_id", type=str, help= \
        "Nome para este modelo. Por padrão, as saídas de treinamento serão armazenadas em saved_models/<run_id>/. Se um estado de modelo "
        "com o mesmo ID de execução foi salvo anteriormente, o treinamento será reiniciado a partir daí. Passe -f para sobrescrever os estados salvos "
        "e reiniciar do zero.")
    parser.add_argument("clean_data_root", type=Path, help= \
        "Caminho para o diretório de saída de encoder_preprocess.py. Se você deixou o diretório de saída padrão "
        "ao pré-processar, deve ser <datasets_root>/SV2TTS/encoder/.")
    parser.add_argument("-m", "--models_dir", type=Path, default="saved_models", help=\
        "Caminho para o diretório raiz que contém todos os modelos. Um diretório <run_name> será criado sob esta raiz." \
        "Ele conterá os pesos do modelo salvos, bem como backups desses pesos e gráficos gerados durante "
        "o treinamento.")
    parser.add_argument("-v", "--vis_every", type=int, default=10, help= \
        "Número de passos entre as atualizações da perda e dos gráficos.")
    parser.add_argument("-u", "--umap_every", type=int, default=100, help= \
        "Número de passos entre as atualizações da projeção umap. Defina como 0 para nunca atualizar as "
        "projeções.")
    parser.add_argument("-s", "--save_every", type=int, default=500, help= \
        "Número de passos entre as atualizações do modelo no disco. Defina como 0 para nunca salvar o "
        "modelo.")
    parser.add_argument("-b", "--backup_every", type=int, default=7500, help= \
        "Número de passos entre os backups do modelo. Defina como 0 para nunca fazer backups do "
        "modelo.")
    parser.add_argument("-f", "--force_restart", action="store_true", help= \
        "Não carrega nenhum modelo salvo.")
    parser.add_argument("--visdom_server", type=str, default="http://localhost")
    parser.add_argument("--no_visdom", action="store_true", help= \
        "Desabilita o visdom.")
    args = parser.parse_args()

    # Executa o treinamento
    print_args(args, parser)
    train(**vars(args))


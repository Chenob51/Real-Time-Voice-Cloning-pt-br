import argparse
from pathlib import Path

from utils.argutils import print_args
from vocoder.train import train


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Treina o vocoder a partir dos áudios do sintetizador e dos mels sintetizados GTA, "
                    "ou mels de verdade fundamental.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("run_id", type=str, help= \
        "Nome para este modelo. Por padrão, as saídas de treinamento serão armazenadas em saved_models/<run_id>/. Se um estado de modelo "
        "com o mesmo ID de execução foi salvo anteriormente, o treinamento será reiniciado a partir daí. Passe -f para sobrescrever os estados salvos "
        "e reiniciar do zero.")
    parser.add_argument("datasets_root", type=Path, help= \
        "Caminho para o diretório contendo seu diretório SV2TTS. A especificação de --syn_dir ou --voc_dir "
        "terá prioridade sobre este argumento.")
    parser.add_argument("--syn_dir", type=Path, default=argparse.SUPPRESS, help= \
        "Caminho para o diretório do sintetizador que contém os espectrogramas mel de verdade fundamental, "
        "os wavs e os embeds. O padrão é <datasets_root>/SV2TTS/synthesizer/.")
    parser.add_argument("--voc_dir", type=Path, default=argparse.SUPPRESS, help= \
        "Caminho para o diretório do vocoder que contém os espectrogramas mel sintetizados GTA. "
        "Não utilizado se --ground_truth for passado.")
    parser.add_argument("-m", "--models_dir", type=Path, default="saved_models", help=\
        "Caminho para o diretório que conterá os pesos do modelo salvo, bem como backups "
        "desses pesos e wavs gerados durante o treinamento.")
    parser.add_argument("-g", "--ground_truth", action="store_true", help= \
        "Treinar em espectrogramas de verdade fundamental (<datasets_root>/SV2TTS/synthesizer/mels).")
    parser.add_argument("-s", "--save_every", type=int, default=1000, help= \
        "Número de passos entre as atualizações do modelo no disco. Defina como 0 para nunca salvar o "
        "modelo.")
    parser.add_argument("-b", "--backup_every", type=int, default=25000, help= \
        "Número de passos entre os backups do modelo. Defina como 0 para nunca fazer backups do "
        "modelo.")
    parser.add_argument("-f", "--force_restart", action="store_true", help= \
        "Não carregar nenhum modelo salvo e reiniciar do zero.")
    args = parser.parse_args()

    # Processa os argumentos
    if not hasattr(args, "syn_dir"):
        args.syn_dir = args.datasets_root / "SV2TTS" / "synthesizer"
    if not hasattr(args, "voc_dir"):
        args.voc_dir = args.datasets_root / "SV2TTS" / "vocoder"
    del args.datasets_root
    args.models_dir.mkdir(exist_ok=True)

    # Executa o treinamento
    print_args(args, parser)
    train(**vars(args))


from encoder.preprocess import preprocess_librispeech, preprocess_voxceleb1, preprocess_voxceleb2
from utils.argutils import print_args
from pathlib import Path
import argparse


if __name__ == "__main__":
    class MyFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
        pass

    parser = argparse.ArgumentParser(
        description="Pré-processa arquivos de áudio de conjuntos de dados, os codifica como espectrogramas mel e "
                    "os grava no disco. Isso permitirá que você treine o codificador. Os "
                    "conjuntos de dados necessários são pelo menos um de VoxCeleb1, VoxCeleb2 e LibriSpeech. "
                    "Idealmente, você deve ter todos os três. Você deve extraí-los como estão "
                    "depois de baixá-los e colocá-los em um mesmo diretório, por exemplo:\n"
                    "-[datasets_root]\n"
                    "  -LibriSpeech\n"
                    "    -train-other-500\n"
                    "  -VoxCeleb1\n"
                    "    -wav\n"
                    "    -vox1_meta.csv\n"
                    "  -VoxCeleb2\n"
                    "    -dev",
        formatter_class=MyFormatter
    )
    parser.add_argument("datasets_root", type=Path, help=\
        "Caminho para o diretório contendo seus conjuntos de dados LibriSpeech/TTS e VoxCeleb.")
    parser.add_argument("-o", "--out_dir", type=Path, default=argparse.SUPPRESS, help=\
        "Caminho para o diretório de saída que conterá os espectrogramas mel. Se omitido, "
        "o padrão é <datasets_root>/SV2TTS/encoder/")
    parser.add_argument("-d", "--datasets", type=str,
                        default="librispeech_other,voxceleb1,voxceleb2", help=\
        "Lista separada por vírgulas dos nomes dos conjuntos de dados que você deseja pré-processar. Apenas o conjunto de "
        "treinamento desses conjuntos de dados será usado. Nomes possíveis: librispeech_other, voxceleb1, "
        "voxceleb2.")
    parser.add_argument("-s", "--skip_existing", action="store_true", help=\
        "Se deve pular arquivos de saída existentes com o mesmo nome. Útil se este script foi "
        "interrompido.")
    parser.add_argument("--no_trim", action="store_true", help=\
        "Pré-processa áudio sem cortar silêncios (não recomendado).")
    args = parser.parse_args()

    # Verifica se webrtcvad está disponível
    if not args.no_trim:
        try:
            import webrtcvad
        except:
            raise ModuleNotFoundError("Pacote \'webrtcvad\' não encontrado. Este pacote permite a "
                "remoção de ruído e é recomendado. Por favor, instale e tente novamente. Se a instalação falhar, "
                "use --no_trim para desabilitar esta mensagem de erro.")
    del args.no_trim

    # Processa os argumentos
    args.datasets = args.datasets.split(",")
    if not hasattr(args, "out_dir"):
        args.out_dir = args.datasets_root.joinpath("SV2TTS", "encoder")
    assert args.datasets_root.exists()
    args.out_dir.mkdir(exist_ok=True, parents=True)

    # Pré-processa os conjuntos de dados
    print_args(args, parser)
    preprocess_func = {
        "librispeech_other": preprocess_librispeech,
        "voxceleb1": preprocess_voxceleb1,
        "voxceleb2": preprocess_voxceleb2,
    }
    args = vars(args)
    for dataset in args.pop("datasets"):
        print("Pré-processando %s" % dataset)
        preprocess_func[dataset](**args)


import argparse
import os
from pathlib import Path

from synthesizer.hparams import hparams
from synthesizer.synthesize import run_synthesis
from utils.argutils import print_args



if __name__ == "__main__":
    class MyFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
        pass

    parser = argparse.ArgumentParser(
        description="Cria espectrogramas alinhados à verdade fundamental (GTA) a partir do vocoder.",
        formatter_class=MyFormatter
    )
    parser.add_argument("datasets_root", type=Path, help=\
        "Caminho para o diretório contendo seu diretório SV2TTS. Se você especificar ambos --in_dir e "
        "--out_dir, este argumento não será usado.")
    parser.add_argument("-s", "--syn_model_fpath", type=Path,
                        default="saved_models/default/synthesizer.pt",
                        help="Caminho para um sintetizador salvo")
    parser.add_argument("-i", "--in_dir", type=Path, default=argparse.SUPPRESS, help= \
        "Caminho para o diretório do sintetizador que contém os espectrogramas mel, os wavs e os "
        "embeds. O padrão é <datasets_root>/SV2TTS/synthesizer/.")
    parser.add_argument("-o", "--out_dir", type=Path, default=argparse.SUPPRESS, help= \
        "Caminho para o diretório de saída do vocoder que conterá os espectrogramas mel alinhados à verdade "
        "fundamental. O padrão é <datasets_root>/SV2TTS/vocoder/.")
    parser.add_argument("--hparams", default="", help=\
        "Sobrescritas de hiperparâmetros como uma lista separada por vírgulas de pares nome=valor")
    parser.add_argument("--cpu", action="store_true", help=\
        "Se True, o processamento é feito na CPU, mesmo quando uma GPU está disponível.")
    args = parser.parse_args()
    print_args(args, parser)
    modified_hp = hparams.parse(args.hparams)

    if not hasattr(args, "in_dir"):
        args.in_dir = args.datasets_root / "SV2TTS" / "synthesizer"
    if not hasattr(args, "out_dir"):
        args.out_dir = args.datasets_root / "SV2TTS" / "vocoder"

    if args.cpu:
        # Oculta GPUs do Pytorch para forçar o processamento da CPU
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    run_synthesis(args.in_dir, args.out_dir, args.syn_model_fpath, modified_hp)


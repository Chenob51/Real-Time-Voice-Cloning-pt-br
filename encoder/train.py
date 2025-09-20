from pathlib import Path

import torch

from encoder.data_objects import SpeakerVerificationDataLoader, SpeakerVerificationDataset
from encoder.model import SpeakerEncoder
from encoder.params_model import *
from encoder.visualizations import Visualizations
from utils.profiler import Profiler


def sync(device: torch.device):
    # Para profiling correto (operações cuda são assíncronas)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train(run_id: str, clean_data_root: Path, models_dir: Path, umap_every: int, save_every: int,
          backup_every: int, vis_every: int, force_restart: bool, visdom_server: str,
          no_visdom: bool):
    # Cria um conjunto de dados e um dataloader
    dataset = SpeakerVerificationDataset(clean_data_root)
    loader = SpeakerVerificationDataLoader(
        dataset,
        speakers_per_batch,
        utterances_per_speaker,
        num_workers=4,
    )

    # Configura o dispositivo no qual executar o forward pass e a perda. Estes podem ser diferentes,
    # porque o forward pass é mais rápido na GPU, enquanto a perda é frequentemente (dependendo dos seus
    # hiperparâmetros) mais rápida na CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # FIXME: atualmente, o gradiente é None se loss_device for cuda
    loss_device = torch.device("cpu")

    # Cria o modelo e o otimizador
    model = SpeakerEncoder(device, loss_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate_init)
    init_step = 1

    # Configura o caminho do arquivo para o modelo
    model_dir = models_dir / run_id
    model_dir.mkdir(exist_ok=True, parents=True)
    state_fpath = model_dir / "encoder.pt"

    # Carrega qualquer modelo existente
    if not force_restart:
        if state_fpath.exists():
            print("Modelo existente \"%s\" encontrado, carregando-o e retomando o treinamento." % run_id)
            checkpoint = torch.load(state_fpath)
            init_step = checkpoint["step"]
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            optimizer.param_groups[0]["lr"] = learning_rate_init
        else:
            print("Nenhum modelo \"%s\" encontrado, iniciando o treinamento do zero." % run_id)
    else:
        print("Iniciando o treinamento do zero.")
    model.train()

    # Inicializa o ambiente de visualização
    vis = Visualizations(run_id, vis_every, server=visdom_server, disabled=no_visdom)
    vis.log_dataset(dataset)
    vis.log_params()
    device_name = str(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    vis.log_implementation({"Dispositivo": device_name})

    # Loop de treinamento
    profiler = Profiler(summarize_every=10, disabled=False)
    for step, speaker_batch in enumerate(loader, init_step):
        profiler.tick("Bloqueando, esperando pelo lote (threaded)")

        # Forward pass
        inputs = torch.from_numpy(speaker_batch.data).to(device)
        sync(device)
        profiler.tick("Dados para %s" % device)
        embeds = model(inputs)
        sync(device)
        profiler.tick("Forward pass")
        embeds_loss = embeds.view((speakers_per_batch, utterances_per_speaker, -1)).to(loss_device)
        loss, eer = model.loss(embeds_loss)
        sync(loss_device)
        profiler.tick("Perda")

        # Backward pass
        model.zero_grad()
        loss.backward()
        profiler.tick("Backward pass")
        model.do_gradient_ops()
        optimizer.step()
        profiler.tick("Atualização de parâmetros")

        # Atualiza visualizações
        # learning_rate = optimizer.param_groups[0]["lr"]
        vis.update(loss.item(), eer, step)

        # Desenha projeções e as salva na pasta de backup
        if umap_every != 0 and step % umap_every == 0:
            print("Desenhando e salvando projeções (passo %d)" % step)
            projection_fpath = model_dir / f"umap_{step:06d}.png"
            embeds = embeds.detach().cpu().numpy()
            vis.draw_projections(embeds, utterances_per_speaker, step, projection_fpath)
            vis.save()

        # Sobrescreve a versão mais recente do modelo
        if save_every != 0 and step % save_every == 0:
            print("Salvando o modelo (passo %d)" % step)
            torch.save({
                "step": step + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }, state_fpath)

        # Faz um backup
        if backup_every != 0 and step % backup_every == 0:
            print("Fazendo um backup (passo %d)" % step)
            backup_fpath = model_dir / f"encoder_{step:06d}.bak"
            torch.save({
                "step": step + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }, backup_fpath)

        profiler.tick("Extras (visualizações, salvamento)")


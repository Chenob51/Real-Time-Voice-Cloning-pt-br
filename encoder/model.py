from encoder.params_model import *
from encoder.params_data import *
from scipy.interpolate import interp1d
from sklearn.metrics import roc_curve
from torch.nn.utils import clip_grad_norm_
from scipy.optimize import brentq
from torch import nn
import numpy as np
import torch


class SpeakerEncoder(nn.Module):
    def __init__(self, device, loss_device):
        super().__init__()
        self.loss_device = loss_device
        
        # Definição da rede
        self.lstm = nn.LSTM(input_size=mel_n_channels,
                            hidden_size=model_hidden_size, 
                            num_layers=model_num_layers, 
                            batch_first=True).to(device)
        self.linear = nn.Linear(in_features=model_hidden_size, 
                                out_features=model_embedding_size).to(device)
        self.relu = torch.nn.ReLU().to(device)
        
        # Escala de similaridade de cosseno (com valores de parâmetros iniciais fixos)
        self.similarity_weight = nn.Parameter(torch.tensor([10.])).to(loss_device)
        self.similarity_bias = nn.Parameter(torch.tensor([-5.])).to(loss_device)

        # Perda
        self.loss_fn = nn.CrossEntropyLoss().to(loss_device)
        
    def do_gradient_ops(self):
        # Escala do gradiente
        self.similarity_weight.grad *= 0.01
        self.similarity_bias.grad *= 0.01
            
        # Clipping do gradiente
        clip_grad_norm_(self.parameters(), 3, norm_type=2)
    
    def forward(self, utterances, hidden_init=None):
        """
        Calcula os embeddings de um lote de espectrogramas de declaração.
        
        :param utterances: lote de filterbanks em escala mel da mesma duração como um tensor de forma 
        (batch_size, n_frames, n_channels) 
        :param hidden_init: estado oculto inicial do LSTM como um tensor de forma (num_layers, 
        batch_size, hidden_size). O padrão será um tensor de zeros se None.
        :return: os embeddings como um tensor de forma (batch_size, embedding_size)
        """
        # Passa a entrada pelas camadas LSTM e recupera todas as saídas, o estado oculto final
        # e o estado da célula final.
        out, (hidden, cell) = self.lstm(utterances, hidden_init)
        
        # Pegamos apenas o estado oculto da última camada
        embeds_raw = self.relu(self.linear(hidden[-1]))
        
        # Normaliza L2
        embeds = embeds_raw / (torch.norm(embeds_raw, dim=1, keepdim=True) + 1e-5)        

        return embeds
    
    def similarity_matrix(self, embeds):
        """
        Calcula a matriz de similaridade de acordo com a seção 2.1 do GE2E.

        :param embeds: os embeddings como um tensor de forma (speakers_per_batch, 
        utterances_per_speaker, embedding_size)
        :return: a matriz de similaridade como um tensor de forma (speakers_per_batch,
        utterances_per_speaker, speakers_per_batch)
        """
        speakers_per_batch, utterances_per_speaker = embeds.shape[:2]
        
        # Centróides inclusivos (1 por locutor). A clonagem é necessária para diferenciação reversa
        centroids_incl = torch.mean(embeds, dim=1, keepdim=True)
        centroids_incl = centroids_incl.clone() / (torch.norm(centroids_incl, dim=2, keepdim=True) + 1e-5)

        # Centróides exclusivos (1 por declaração)
        centroids_excl = (torch.sum(embeds, dim=1, keepdim=True) - embeds)
        centroids_excl /= (utterances_per_speaker - 1)
        centroids_excl = centroids_excl.clone() / (torch.norm(centroids_excl, dim=2, keepdim=True) + 1e-5)

        # Matriz de similaridade. A similaridade de cosseno de vetores já normalizados por L2 é simplesmente o produto
        # escalar desses vetores (que é apenas uma multiplicação elemento a elemento reduzida por uma soma).
        # Vetorizamos o cálculo para eficiência.
        sim_matrix = torch.zeros(speakers_per_batch, utterances_per_speaker,
                                 speakers_per_batch).to(self.loss_device)
        mask_matrix = 1 - np.eye(speakers_per_batch, dtype=np.int)
        for j in range(speakers_per_batch):
            mask = np.where(mask_matrix[j])[0]
            sim_matrix[mask, :, j] = (embeds[mask] * centroids_incl[j]).sum(dim=2)
            sim_matrix[j, :, j] = (embeds[j] * centroids_excl[j]).sum(dim=1)
        
        ## Versão ainda mais vetorizada (talvez mais lenta por causa da transposição)
        # sim_matrix2 = torch.zeros(speakers_per_batch, speakers_per_batch, utterances_per_speaker
        #                           ).to(self.loss_device)
        # eye = np.eye(speakers_per_batch, dtype=np.int)
        # mask = np.where(1 - eye)
        # sim_matrix2[mask] = (embeds[mask[0]] * centroids_incl[mask[1]]).sum(dim=2)
        # mask = np.where(eye)
        # sim_matrix2[mask] = (embeds * centroids_excl).sum(dim=2)
        # sim_matrix2 = sim_matrix2.transpose(1, 2)
        
        sim_matrix = sim_matrix * self.similarity_weight + self.similarity_bias
        return sim_matrix
    
    def loss(self, embeds):
        """
        Calcula a perda softmax de acordo com a seção 2.1 do GE2E.
        
        :param embeds: os embeddings como um tensor de forma (speakers_per_batch, 
        utterances_per_speaker, embedding_size)
        :return: a perda e o EER para este lote de embeddings.
        """
        speakers_per_batch, utterances_per_speaker = embeds.shape[:2]
        
        # Perda
        sim_matrix = self.similarity_matrix(embeds)
        sim_matrix = sim_matrix.reshape((speakers_per_batch * utterances_per_speaker, 
                                         speakers_per_batch))
        ground_truth = np.repeat(np.arange(speakers_per_batch), utterances_per_speaker)
        target = torch.from_numpy(ground_truth).long().to(self.loss_device)
        loss = self.loss_fn(sim_matrix, target)
        
        # EER (não retropropagado)
        with torch.no_grad():
            inv_argmax = lambda i: np.eye(1, speakers_per_batch, i, dtype=np.int)[0]
            labels = np.array([inv_argmax(i) for i in ground_truth])
            preds = sim_matrix.detach().cpu().numpy()

            # Trecho de https://yangcha.github.io/EER-ROC/
            fpr, tpr, thresholds = roc_curve(labels.flatten(), preds.flatten())           
            eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
            
        return loss, eer


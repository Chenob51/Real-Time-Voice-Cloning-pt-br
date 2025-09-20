# Clonagem de Voz em Tempo Real
Este repositório é uma implementação de [Transfer Learning from Speaker Verification to Multispeaker Text-To-Speech Synthesis](https://arxiv.org/pdf/1806.04558.pdf) (SV2TTS) com um vocoder que funciona em tempo real. Este foi o meu [trabalho de mestrado](https://matheo.uliege.be/handle/2268.2/6801).

SV2TTS é uma estrutura de aprendizado profundo em três estágios. No primeiro estágio, cria-se uma representação digital de uma voz a partir de alguns segundos de áudio. Nos segundo e terceiro estágios, essa representação é usada como referência para gerar fala a partir de um texto arbitrário.

**Demonstração em vídeo** (clique na imagem):

[![Demonstração da Toolbox](https://i.imgur.com/8lFUlgz.png)](https://www.youtube.com/watch?v=-O_hYhToKoA)



### Artigos implementados  
| URL | Designação | Título | Fonte da implementação |
| --- | ----------- | ----- | --------------------- |
|[**1806.04558**](https://arxiv.org/pdf/1806.04558.pdf) | **SV2TTS** | **Transfer Learning from Speaker Verification to Multispeaker Text-To-Speech Synthesis** | Este repositório |
|[1802.08435](https://arxiv.org/pdf/1802.08435.pdf) | WaveRNN (vocoder) | Efficient Neural Audio Synthesis | [fatchord/WaveRNN](https://github.com/fatchord/WaveRNN) |
|[1703.10135](https://arxiv.org/pdf/1703.10135.pdf) | Tacotron (sintetizador) | Tacotron: Towards End-to-End Speech Synthesis | [fatchord/WaveRNN](https://github.com/fatchord/WaveRNN)
|[1710.10467](https://arxiv.org/pdf/1710.10467.pdf) | GE2E (codificador)| Generalized End-To-End Loss for Speaker Verification | Este repositório |

## Atenção
Como tudo em Deep Learning, este repositório rapidamente se tornou "antigo". Muitos aplicativos SaaS (muitas vezes pagos) oferecerão uma qualidade de áudio melhor do que este repositório. Se você deseja uma solução de código aberto com alta qualidade de voz:
- Verifique [paperswithcode](https://paperswithcode.com/task/speech-synthesis/) para outros repositórios e pesquisas recentes na área de síntese de fala.
- Verifique [Chatterbox](https://github.com/resemble-ai/chatterbox) para um projeto similar atualizado com o SOTA de 2025 em clonagem de voz.

## Configuração

### 1. Instalar Requisitos
1. Tanto Windows quanto Linux são suportados. Uma GPU é recomendada para treinamento e velocidade de inferência, mas não é obrigatória.
2. Python 3.7 é recomendado. Python 3.5 ou superior deve funcionar, mas você provavelmente terá que ajustar as versões das dependências. Recomendo configurar um ambiente virtual usando `venv`, mas isso é opcional.
3. Instale [ffmpeg](https://ffmpeg.org/download.html#get-packages). Isso é necessário para ler arquivos de áudio.
4. Instale [PyTorch](https://pytorch.org/get-started/locally/). Escolha a versão estável mais recente, seu sistema operacional, seu gerenciador de pacotes (pip por padrão) e, finalmente, escolha qualquer uma das versões CUDA propostas se você tiver uma GPU, caso contrário, escolha CPU. Execute o comando fornecido.
5. Instale os requisitos restantes com `pip install -r requirements.txt`

### 2. (Opcional) Baixar Modelos Pré-treinados
Os modelos pré-treinados agora são baixados automaticamente. Se isso não funcionar para você, você pode baixá-los manualmente [aqui](https://github.com/CorentinJ/Real-Time-Voice-Cloning/wiki/Pretrained-models).

### 3. (Opcional) Testar Configuração
Antes de baixar qualquer conjunto de dados, você pode começar testando sua configuração com:

`python demo_cli.py`

Se todos os testes passarem, você está pronto para prosseguir.

### 4. (Opcional) Baixar Conjuntos de Dados
Para usar apenas a toolbox, recomendo baixar apenas [`LibriSpeech/train-clean-100`](https://www.openslr.org/resources/12/train-clean-100.tar.gz). Extraia o conteúdo como `<datasets_root>/LibriSpeech/train-clean-100` onde `<datasets_root>` é um diretório de sua escolha. Outros conjuntos de dados são suportados na toolbox, veja [aqui](https://github.com/CorentinJ/Real-Time-Voice-Cloning/wiki/Training#datasets). Você é livre para não baixar nenhum conjunto de dados, mas então precisará de seus próprios dados como arquivos de áudio ou terá que gravá-los com a toolbox.

### 5. Iniciar a Toolbox
Você pode então experimentar a toolbox:

`python demo_toolbox.py -d <datasets_root>`  
ou  
`python demo_toolbox.py`  

dependendo se você baixou algum conjunto de dados. Se você estiver executando um servidor X ou se tiver o erro `Aborted (core dumped)`, consulte [este problema](https://github.com/CorentinJ/Real-Time-Voice-Cloning/issues/11#issuecomment-504733590).

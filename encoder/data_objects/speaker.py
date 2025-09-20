from encoder.data_objects.random_cycler import RandomCycler
from encoder.data_objects.utterance import Utterance
from pathlib import Path

# Contém o conjunto de declarações de um único locutor
class Speaker:
    def __init__(self, root: Path):
        self.root = root
        self.name = root.name
        self.utterances = None
        self.utterance_cycler = None
        
    def _load_utterances(self):
        with self.root.joinpath("_sources.txt").open("r") as sources_file:
            sources = [l.split(",") for l in sources_file]
        sources = {frames_fname: wave_fpath for frames_fname, wave_fpath in sources}
        self.utterances = [Utterance(self.root.joinpath(f), w) for f, w in sources.items()]
        self.utterance_cycler = RandomCycler(self.utterances)
               
    def random_partial(self, count, n_frames):
        """
        Amostra um lote de <count> declarações parciais únicas do disco de forma que todas
        as declarações apareçam pelo menos uma vez a cada dois ciclos e em ordem aleatória a cada vez.
        
        :param count: O número de declarações parciais a serem amostradas do conjunto de declarações daquele
        locutor. As declarações são garantidas de não serem repetidas se <count> não for maior que
        o número de declarações disponíveis.
        :param n_frames: O número de quadros na declaração parcial.
        :return: Uma lista de tuplas (declaração, quadros, intervalo) onde declaração é uma Utterance,
        quadros são os quadros das declarações parciais e intervalo é o intervalo da declaração parcial
        em relação à declaração completa.
        """
        if self.utterances is None:
            self._load_utterances()

        utterances = self.utterance_cycler.sample(count)

        a = [(u,) + u.random_partial(n_frames) for u in utterances]

        return a


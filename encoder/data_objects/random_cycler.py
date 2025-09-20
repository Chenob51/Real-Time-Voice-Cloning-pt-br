import random

class RandomCycler:
    """
    Cria uma cópia interna de uma sequência e permite o acesso aos seus itens em uma ordem aleatória restrita.
    Para uma sequência de origem de n itens e uma ou várias consultas consecutivas de um total de m itens,
    as seguintes garantias são válidas (uma implica a outra):
        - Cada item será retornado entre m // n e ((m - 1) // n) + 1 vezes.
        - Entre duas aparições do mesmo item, pode haver no máximo 2 * (n - 1) outros itens.
    """
    
    def __init__(self, source):
        if len(source) == 0:
            raise Exception("Não é possível criar RandomCycler a partir de uma coleção vazia")
        self.all_items = list(source)
        self.next_items = []
    
    def sample(self, count: int):
        shuffle = lambda l: random.sample(l, len(l))
        
        out = []
        while count > 0:
            if count >= len(self.all_items):
                out.extend(shuffle(list(self.all_items)))
                count -= len(self.all_items)
                continue
            n = min(count, len(self.next_items))
            out.extend(self.next_items[:n])
            count -= n
            self.next_items = self.next_items[n:]
            if len(self.next_items) == 0:
                self.next_items = shuffle(list(self.all_items))
        return out
    
    def __next__(self):
        return self.sample(1)[0]



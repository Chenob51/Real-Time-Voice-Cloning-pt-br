from synthesizer.utils.symbols import symbols
from synthesizer.utils import cleaners
import re


# Mapeamentos de símbolo para ID numérico e vice-versa:
_symbol_to_id = {s: i for i, s in enumerate(symbols)}
_id_to_symbol = {i: s for i, s in enumerate(symbols)}

# Expressão regular que corresponde a texto entre chaves:
_curly_re = re.compile(r"(.*?)\{(.+?)\}(.*)")


def text_to_sequence(text, cleaner_names):
    """Converte uma string de texto em uma sequência de IDs correspondentes aos símbolos no texto.

      O texto pode opcionalmente ter sequências ARPAbet entre chaves incorporadas
      nele. Por exemplo, "Vire à esquerda na {HH AW1 S S T AH0 N} Street."

      Args:
        text: string a ser convertida em uma sequência
        cleaner_names: nomes das funções de limpeza para executar no texto

      Returns:
        Lista de inteiros correspondentes aos símbolos no texto
    """
    sequence = []

    # Verifica por chaves e trata seu conteúdo como ARPAbet:
    while len(text):
        m = _curly_re.match(text)
        if not m:
            sequence += _symbols_to_sequence(_clean_text(text, cleaner_names))
            break
        sequence += _symbols_to_sequence(_clean_text(m.group(1), cleaner_names))
        sequence += _arpabet_to_sequence(m.group(2))
        text = m.group(3)

    # Adiciona o token EOS
    sequence.append(_symbol_to_id["~"])
    return sequence


def sequence_to_text(sequence):
    """Converte uma sequência de IDs de volta para uma string"""
    result = ""
    for symbol_id in sequence:
        if symbol_id in _id_to_symbol:
            s = _id_to_symbol[symbol_id]
            # Coloca ARPAbet de volta entre chaves:
            if len(s) > 1 and s[0] == "@":
                s = "{%s}" % s[1:]
            result += s
    return result.replace("}{", " ")


def _clean_text(text, cleaner_names):
    for name in cleaner_names:
        cleaner = getattr(cleaners, name)
        if not cleaner:
            raise Exception("Limpador desconhecido: %s" % name)
        text = cleaner(text)
    return text


def _symbols_to_sequence(symbols):
    return [_symbol_to_id[s] for s in symbols if _should_keep_symbol(s)]


def _arpabet_to_sequence(text):
    return _symbols_to_sequence(["@" + s for s in text.split()])


def _should_keep_symbol(s):
    return s in _symbol_to_id and s not in ("_", "~")


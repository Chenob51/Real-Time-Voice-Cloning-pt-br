"""
Os limpadores são transformações que são executadas no texto de entrada tanto no treinamento quanto na avaliação.

Os limpadores podem ser selecionados passando uma lista de nomes de limpadores delimitada por vírgulas como o "cleaners"
hiperparâmetro. Alguns limpadores são específicos do inglês. Você normalmente desejará usar:
  1. "english_cleaners" para texto em inglês
  2. "transliteration_cleaners" para texto não-inglês que pode ser transliterado para ASCII usando
     a biblioteca Unidecode (https://pypi.python.org/pypi/Unidecode)
  3. "basic_cleaners" se você não quiser transliterar (neste caso, você também deve atualizar
     os símbolos em symbols.py para corresponder aos seus dados).
"""
import re
from unidecode import unidecode
from synthesizer.utils.numbers import normalize_numbers


# Expressão regular que corresponde a espaços em branco:
_whitespace_re = re.compile(r"\s+")

# Lista de pares (expressão regular, substituição) para abreviações:
_abbreviations = [(re.compile("\\b%s\\." % x[0], re.IGNORECASE), x[1]) for x in [
    ("mrs", "senhora"),
    ("mr", "senhor"),
    ("dr", "doutor"),
    ("st", "santo"),
    ("co", "companhia"),
    ("jr", "júnior"),
    ("maj", "major"),
    ("gen", "general"),
    ("drs", "doutores"),
    ("rev", "reverendo"),
    ("lt", "tenente"),
    ("hon", "honorável"),
    ("sgt", "sargento"),
    ("capt", "capitão"),
    ("esq", "escudeiro"),
    ("ltd", "limitada"),
    ("col", "coronel"),
    ("ft", "forte"),
]]


def expand_abbreviations(text):
    for regex, replacement in _abbreviations:
        text = re.sub(regex, replacement, text)
    return text


def expand_numbers(text):
    return normalize_numbers(text)


def lowercase(text):
    """Converte tokens de entrada para minúsculas."""
    return text.lower()


def collapse_whitespace(text):
    return re.sub(_whitespace_re, " ", text)


def convert_to_ascii(text):
    return unidecode(text)


def basic_cleaners(text):
    """Pipeline básico que converte para minúsculas e colapsa espaços em branco sem transliteração."""
    text = lowercase(text)
    text = collapse_whitespace(text)
    return text


def transliteration_cleaners(text):
    """Pipeline para texto não-inglês que translitera para ASCII."""
    text = convert_to_ascii(text)
    text = lowercase(text)
    text = collapse_whitespace(text)
    return text


def english_cleaners(text):
    """Pipeline para texto em inglês, incluindo expansão de números e abreviações."""
    text = convert_to_ascii(text)
    text = lowercase(text)
    text = expand_numbers(text)
    text = expand_abbreviations(text)
    text = collapse_whitespace(text)
    return text


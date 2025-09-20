"""
Define o conjunto de símbolos usados na entrada de texto para o modelo.

O padrão é um conjunto de caracteres ASCII que funciona bem para inglês ou texto que foi processado
com Unidecode. Para outros dados, você pode modificar _characters. Veja TRAINING_DATA.md para detalhes.
"""
# from . import cmudict

_pad        = "_"
_eos        = "~"
_characters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!\"(),-.:;? "

# Precede "@" aos símbolos ARPAbet para garantir a unicidade (alguns são os mesmos que letras maiúsculas):
#_arpabet = ["@" + s for s in cmudict.valid_symbols]

# Exporta todos os símbolos:
symbols = [_pad, _eos] + list(_characters) #+ _arpabet


from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def create_tokenizer(captions):
    all_captions = []
    for caps in captions.values():
        all_captions.extend(caps)

    tokenizer = Tokenizer(oov_token="<unk>")
    tokenizer.fit_on_texts(all_captions)
    return tokenizer

def max_length(captions):
    return max(len(c.split()) for caps in captions.values() for c in caps)

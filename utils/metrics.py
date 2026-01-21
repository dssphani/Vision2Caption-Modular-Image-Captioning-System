from nltk.translate.bleu_score import sentence_bleu

def bleu_score(reference, prediction):
    return sentence_bleu([reference.split()], prediction.split())

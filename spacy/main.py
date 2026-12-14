from datasets import load_dataset
import spacy

dataset = load_dataset('stanfordnlp/imdb')
train_data = dataset['train']

model = spacy.load('en_core_web_sm',disable=['ner'])

def get_aspect(token):
    compounds = [
        i for i in token.lefts
        if i.dep_ == 'compound'
    ]

    full_tokens = sorted(compounds + [token], key=lambda t: t.i)
    return ' '.join(t.text.lower() for t in full_tokens)

def extract_aspect(texts):
    results = []
    for doc in model.pipe(texts, batch_size=64):
        pairs=[]
        for token in doc:
            if token.dep_ == 'amod' and token.head.pos_ == 'NOUN':
                aspect = get_aspect(token.head)
                pairs.append((aspect,token.text.lower()))

            elif token.dep_ == 'acomp' and token.head.pos_ in ('AUX','VERB'):
                for child in token.head.lefts:
                    if child.dep_ == 'nsubj' and child.pos_ == 'NOUN':
                        aspect = get_aspect(child)
                        pairs.append((aspect,token.text.lower()))
        results.append(pairs)
    return results

review = [train_data[0]['text']]

for review, aspects in zip(review, extract_aspect(review)):
    print(f'Review: {review},\n,Aspects: {aspects}\n')
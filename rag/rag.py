from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

with open('text.txt','r',encoding='utf-8') as f:
    text = f.read()

chunks = [chunk.strip() for chunk in text.split('\n## ') if chunk.strip()]
model = SentenceTransformer('BAAI/bge-base-en-v1.5')
embeds = model.encode(chunks,
                      convert_to_tensor=True,
                      normalize_embeddings=True)
qry = 'Compare Ronaldo and Messi'
qry_embed = model.encode(qry,
                         convert_to_tensor=True,
                         normalize_embeddings=True)
sim = embeds@qry_embed
match = sim.topk(3)

name = 'google/flan-t5-small'
tokenizer = AutoTokenizer.from_pretrained(name)
generator = AutoModelForSeq2SeqLM.from_pretrained(name)

context = '\n'.join(chunks[index] for index in match.indices)
#print(context)
prompt = f"""Compare Cristiano Ronaldo and Lionel Messi using the information in the context.
Mention their nationalities, playing styles, and career highlights.
Use only the information provided. Do not invent facts.

Context:
{context}

Answer:"""
inputs = tokenizer(prompt,
                   return_tensors='pt',
                   truncation=True,
                   max_length=512)
outputs = generator.generate(**inputs,
                             max_new_tokens=100)
answer = tokenizer.decode(outputs[0],
                          skip_special_tokens=True)
print(answer)
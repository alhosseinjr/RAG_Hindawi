!pip install -q sentence-transformers faiss-cpu transformers pdfplumber

# [Cell 2] Import libraries and define the knowledge base
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM





import pdfplumber

pdf_text = ""
with pdfplumber.open('/content/Tips Hindawi University Info.pdf') as pdf:
    for page in pdf.pages:
        pdf_text += page.extract_text() + "\n"





def chunk_text(text, chunk_size=400, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += (chunk_size - overlap)
    return [c for c in chunks if c]

chunks = chunk_text(pdf_text)
print(f"✅ Created {len(chunks)} text chunks.")




print("🧠 Loading embedding model...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embeddings = embedder.encode(chunks, convert_to_numpy=True, show_progress_bar=False)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
print("✅ FAISS retriever index created.")




print("🤖 Loading generator model (Flan-T5)...")
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
print("✅ RAG System Ready!\n")





def rag_query(question, top_k=3):
    # 1. Retrieve relevant chunks
    q_emb = embedder.encode([question], convert_to_numpy=True)
    distances, indices = index.search(q_emb, top_k)
    retrieved_chunks = [chunks[i] for i in indices[0]]
    context = "\n\n".join(retrieved_chunks)

    # 2. Generate answer using prompt engineering
    prompt = f"""Answer the question based ONLY on the provided context. If the answer is not explicitly stated in the context, say "The provided text does not contain this information."
Context:
{context}

Question: {question}
Answer:"""

    # Encode the prompt
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    # Generate the output
    outputs = model.generate(input_ids, max_new_tokens=150, do_sample=False)

    # Decode the output and strip any extra whitespace
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    return answer





questions = [
    "Where is Tips Hindawi University located?",
    "Does the university offer online programs?",
    "Is there financial aid for international students?",
    "What languages are used for instruction?"
]




print("--- RAG SYSTEM OUTPUT ---\n")
for q in questions:
    print(f"Q: {q}")
    ans = rag_query(q)
    print(f"A: {ans}\n")
    print("-" * 40)








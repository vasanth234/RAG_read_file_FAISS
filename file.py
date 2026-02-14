import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
import faiss  # <-- new import for vector storage
import pickle  # to save/load FAISS index

# Load environment variables from .env
load_dotenv()

# Initialize the OpenAI client
client = OpenAI()

# Prepare FAISS index
dim = 1536  # embedding dimension for text-embedding-3-small
index = faiss.IndexFlatL2(dim)  # L2 distance
texts = []  # to store original text chunks

# Read your text file
with open(r"C:\Python_Agents_projects\my_file.txt", "r", encoding="utf-8") as file:
    data = file.read()

    # Chunk the text
    data = [data[i:i+200] for i in range(0, len(data), 200)]

    for char in data:
        response = client.embeddings.create(
            model='text-embedding-3-small',
            input=char
        )

        embedding = np.array(response.data[0].embedding, dtype=np.float32).reshape(1, -1)

        # Add to FAISS index
        index.add(embedding)
        texts.append(char)  # store the original text

        #print(response)

# Optional: save FAISS index and texts for later
with open("faiss_index.pkl", "wb") as f:
    pickle.dump((index, texts), f)

# Correct Python main check
if __name__ == "__main__":
    # Load FAISS index and texts
    with open("faiss_index.pkl", "rb") as f:
        index, texts = pickle.load(f)

    # Get user input
    question = input("Enter the question: ")

    # Create embedding for the question
    response = client.embeddings.create(
        model='text-embedding-3-small',
        input=question
    )
    #print(response)

    query_embedding = np.array(response.data[0].embedding, dtype=np.float32).reshape(1, -1)

    # Search FAISS index for top 3 similar chunks
    distances, indices = index.search(query_embedding, k=3)
    print("Top matches:")
    for idx in indices[0]:
        print(texts[idx])

"""
Crop To Plant - RAG vs Base Gemini comparison
This script demonstrates how to use a retrieval-augmented generation (RAG) approach to improve crop recommendation accuracy based on soil data.
It compares the performance of a base Gemini model against a RAG system that leverages a vector database of soil reports.
"""

import os
import time
import shutil
from getpass import getpass

import pandas as pd

# ---------------------------------------------------------------------------
# 1. Install dependencies
# ---------------------------------------------------------------------------
# If you are running this in Colab, uncomment the line below.
# In a normal terminal, run this once from the shell instead:
#   pip install -qU opentelemetry-exporter-otlp-proto-http==1.38.0 \
#       opentelemetry-api==1.38.0 opentelemetry-sdk==1.38.0 \
#       langchain-chroma langchain-google-genai
#
# import subprocess, sys
# subprocess.run([sys.executable, "-m", "pip", "install", "-qU",
#     "opentelemetry-exporter-otlp-proto-http==1.38.0",
#     "opentelemetry-api==1.38.0", "opentelemetry-sdk==1.38.0",
#     "langchain-chroma", "langchain-google-genai"])

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma


# Get Gemini API key

def get_api_key():
    key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if key:
        use_existing = input("A GOOGLE_API_KEY is already set in the environment. Use it? (y/n): ").strip().lower()
        if use_existing == "y":
            return key

    while True:
        key = getpass("Enter your Gemini API key: ").strip()
        if key:
            return key
        print("That was empty, try again.")


os.environ["GOOGLE_API_KEY"] = get_api_key()


# Config - change these if your paths or model names differ
DATA_URL = "https://raw.githubusercontent.com/arzzahid66/Optimizing_Agricultural_Production/master/Crop_recommendation.csv"
DB_PATH = "./soil_db"          # local folder that stores the vector database
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "models/gemini-3-flash-preview"
TEST_SIZE = 20
BATCH_SIZE = 30
REQUEST_DELAY_SECONDS = 5      # pause between batches/queries to avoid rate limits

# 4. Load the dataset

print("Loading dataset...")
df = pd.read_csv(DATA_URL)
print(df.describe())
print(f"Total rows available: {len(df)}")


# Set up the embedding model and LLM
embedding_model = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
chain = llm | StrOutputParser()

# Build or load the vector database

def row_to_document(row):
    content = (
        f"Soil Report: Nitrogen={row['N']}, Phosphorus={row['P']}, "
        f"Potassium={row['K']}, pH={row['ph']:.2f}, "
        f"Rainfall={row['rainfall']:.2f}mm. Recommended Crop: {row['label']}."
    )
    return Document(page_content=content)


def build_vector_db(source_df, persist_directory):
    print("Building vector database, this can take a while...")
    documents = [row_to_document(r) for _, r in source_df.iterrows()]

    vector_db = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
    )

    total = len(documents)
    for i in range(0, total, BATCH_SIZE):
        batch = documents[i: i + BATCH_SIZE]
        success = False
        while not success:
            try:
                vector_db.add_documents(batch)
                success = True
                print(f"Indexed {min(i + BATCH_SIZE, total)} / {total} records")
                time.sleep(REQUEST_DELAY_SECONDS)
            except Exception as e:
                if "429" in str(e):
                    print("Rate limit hit, waiting 60 seconds before retrying...")
                    time.sleep(60)
                else:
                    raise

    print(f"Database saved to folder: {persist_directory}")
    return vector_db


if os.path.exists(DB_PATH) and os.listdir(DB_PATH):
    print(f"Found existing vector database at {DB_PATH}, loading it...")
    vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_model)
    print(f"Records loaded: {vector_db._collection.count()}")
else:
    # Reserve the last TEST_SIZE rows for testing so we never train on what we test.
    train_df = df.iloc[: len(df) - TEST_SIZE]
    vector_db = build_vector_db(train_df, DB_PATH)

retriever = vector_db.as_retriever(search_kwargs={"k": 1})



# Backup to Google Drive (only in Colab)
def backup_to_drive(destination="/content/drive/MyDrive/soil_db_backup"):
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=True)
    except ImportError:
        print("Not running in Colab, skipping Drive backup.")
        return

    if os.path.exists(DB_PATH):
        if os.path.exists(destination):
            shutil.rmtree(destination)
        shutil.copytree(DB_PATH, destination)
        print(f"Backup complete. Your database is saved at: {destination}")
    else:
        print("Local database folder not found, nothing to back up.")


# Uncomment the line below if you want to back up the database to Drive.
# backup_to_drive()


# Accuracy test: plain Gemini vs Gemini + RAG

test_df = df.iloc[len(df) - TEST_SIZE:]
rag_correct = 0
base_correct = 0
total_tested = 0

print(f"\nComparing {TEST_SIZE} samples...")
print("-" * 60)

for i, (_, row) in enumerate(test_df.iterrows()):
    real_crop = str(row["label"]).lower().strip()
    query = (
        f"Soil Data: N={row['N']}, P={row['P']}, K={row['K']}, "
        f"pH={row['ph']:.1f}. What crop? (ONE WORD ONLY)"
    )

    try:
        base_ans = chain.invoke(query).strip().lower()

        docs = retriever.invoke(query)
        if docs:
            context = docs[0].page_content
            rag_ans = chain.invoke(f"Fact: {context}\nQuestion: {query}").strip().lower()
        else:
            rag_ans = "no knowledge found"

        if real_crop in base_ans:
            base_correct += 1
        if real_crop in rag_ans:
            rag_correct += 1

        total_tested = i + 1
        print(f"[{i + 1}/{TEST_SIZE}] REAL: {real_crop:<10} RAG: {rag_ans:<15} BASE: {base_ans}")
        time.sleep(REQUEST_DELAY_SECONDS)

    except Exception as e:
        if "429" in str(e):
            print("Daily quota exhausted, stopping the loop to save current progress.")
            break
        print(f"Error on row {i}: {e}")

# Final score
print("\n" + "=" * 40)
print(f"COMPARISON RESULTS (n={total_tested})")
if total_tested > 0:
    print(f"Base Gemini Accuracy: {(base_correct / total_tested) * 100:.1f}%")
    print(f"RAG System Accuracy:  {(rag_correct / total_tested) * 100:.1f}%")
else:
    print("No samples were successfully tested.")
print("=" * 40)
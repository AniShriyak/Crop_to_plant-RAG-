# 🌱 Crop Recommendation using RAG with Gemini

A Retrieval-Augmented Generation (RAG) system that recommends crops based on soil properties and compares its performance against a standalone Gemini model.

The project demonstrates how augmenting an LLM with a vector database of historical soil reports can improve prediction accuracy for agricultural recommendations.

---

# Overview

This project compares two approaches for crop recommendation:

* **Base Gemini Model** – Receives only the soil parameters.
* **Gemini + RAG** – Retrieves the most relevant historical soil report from a vector database before generating a recommendation.

The comparison measures how retrieval improves the model's ability to recommend the correct crop.

---

# Features

* Uses **Google Gemini** as the Large Language Model.
* Generates embeddings using **Gemini Embedding API**.
* Stores historical soil reports inside a **Chroma Vector Database**.
* Retrieves the nearest matching soil report before answering.
* Automatically compares:

  * Base Gemini
  * Gemini + RAG
* Computes recommendation accuracy on unseen test samples.
* Handles API rate limits with automatic retry delays.
* Supports persistent vector database storage.

---

# Project Workflow

```
Crop Dataset
      │
      ▼
Convert each row into a document
      │
      ▼
Generate Embeddings
      │
      ▼
Store in Chroma Vector Database
      │
      ▼
User Query
      │
      ├──────────────► Base Gemini
      │
      ▼
Retrieve Similar Soil Report
      │
      ▼
Gemini + Retrieved Context
      │
      ▼
Crop Recommendation
      │
      ▼
Compare Accuracy
```

---

# Technologies Used

* Python
* Google Gemini API
* LangChain
* ChromaDB
* Pandas

---

# Dataset

Dataset used:

**Crop Recommendation Dataset**

https://raw.githubusercontent.com/arzzahid66/Optimizing_Agricultural_Production/master/Crop_recommendation.csv

Each record contains:

* Nitrogen (N)
* Phosphorus (P)
* Potassium (K)
* pH
* Rainfall
* Recommended Crop

---

# Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/<repository-name>.git

cd <repository-name>
```

Install dependencies

```bash
pip install -qU \
opentelemetry-exporter-otlp-proto-http==1.38.0 \
opentelemetry-api==1.38.0 \
opentelemetry-sdk==1.38.0 \
langchain-chroma \
langchain-google-genai \
pandas
```

---

# API Key Setup

The program requires a Google Gemini API key.

You can either:

### Option 1

Set an environment variable

```bash
export GOOGLE_API_KEY="YOUR_API_KEY"
```

Windows

```cmd
set GOOGLE_API_KEY=YOUR_API_KEY
```

### Option 2

Run the program and enter the API key when prompted.

---

# Running the Project

```bash
python main.py
```

The script will

1. Load the crop dataset.
2. Build (or load) the vector database.
3. Generate embeddings.
4. Retrieve similar soil reports.
5. Compare:

   * Base Gemini
   * Gemini + RAG
6. Display final accuracy.

---

# Vector Database

The vector database is stored locally in

```
soil_db/
```

On the first execution:

* Documents are embedded.
* Chroma database is created.

On later executions:

* Existing embeddings are loaded automatically.
* No rebuilding is required.

---

# Example Query

Input

```
N = 90
P = 42
K = 43
pH = 6.5
```

Base Gemini

```
rice
```

Retrieved Context

```
Soil Report:
Nitrogen=90
Phosphorus=42
Potassium=43
pH=6.5
Rainfall=210 mm
Recommended Crop: rice
```

RAG Output

```
rice
```

---

# Accuracy Evaluation

The final `TEST_SIZE` samples of the dataset are reserved for testing.

Training and testing data remain separate to avoid data leakage.

The program reports:

```
Base Gemini Accuracy: XX.X%

RAG Accuracy: XX.X%
```

---

# Project Structure

```
.
├── soil_db/                 # Chroma vector database
├── main.py                  # Main script
├── README.md
└── requirements.txt
```

---

# Configuration

The following parameters can be modified inside the script.

```python
TEST_SIZE = 20
BATCH_SIZE = 30
REQUEST_DELAY_SECONDS = 5
DB_PATH = "./soil_db"
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "models/gemini-3-flash-preview"
```

---

# Future Improvements

* Web interface using Streamlit or Flask
* Multiple retrieved documents (Top-K retrieval)
* Better prompt engineering
* Support for additional soil features
* Larger agricultural datasets
* Hybrid retrieval methods
* FAISS support
* Evaluation on custom datasets

---

# Acknowledgements

* Google Gemini API
* LangChain
* ChromaDB
* Crop Recommendation Dataset by arzzahid66

---

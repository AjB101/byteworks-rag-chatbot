# 💬 ByteWorks RAG Customer Support Chatbot

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)
![ChromaDB](https://img.shields.io/badge/Vector-Database-green)
![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek-purple)


An AI-powered customer support chatbot built with **Retrieval-Augmented Generation (RAG)** using **Python, Streamlit, ChromaDB, TF-IDF, and the DeepSeek API**.

Instead of relying solely on a large language model, this chatbot retrieves relevant information from a ByteWorks company knowledge base before generating responses. This approach produces more accurate, grounded, and reliable answers while minimizing hallucinations.

---

# Project Overview

## Why RAG?

Unlike a traditional chatbot that relies only on a language model's general knowledge, this project retrieves relevant company documents before generating a response. This Retrieval-Augmented Generation (RAG) approach helps produce accurate, context-aware answers while reducing AI hallucinations.

ByteBot is an intelligent customer support assistant designed for the fictional company **ByteWorks**.

Customers can ask questions about company policies such as:

- 📦 Shipping
- 🔄 Returns & Refunds
- 💳 Payment Methods
- 🛡️ Warranty
- 🌍 International Shipping
- 🛠️ Technical Support

The chatbot searches the ByteWorks knowledge base for the most relevant documents and uses those retrieved documents to generate responses.

If information is not available in the knowledge base, the chatbot politely informs the user instead of making up an answer.

---

# Features

- AI-powered customer support chatbot
- Retrieval-Augmented Generation (RAG)
- TF-IDF document embeddings
- ChromaDB vector database
- DeepSeek LLM integration
- Streamlit web interface
- Multi-turn conversation memory
- Grounded responses using company documentation
- Protection against hallucinated answers

---

# Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Backend development |
| Streamlit | Web application |
| ChromaDB | Vector database |
| scikit-learn | TF-IDF embeddings |
| DeepSeek API | Large Language Model |
| python-dotenv | Environment variables |

---

# How the RAG Pipeline Works

```text
User Question
      │
      ▼
TF-IDF Embedding
      │
      ▼
ChromaDB Vector Search
      │
      ▼
Retrieve Relevant Documents
      │
      ▼
Build Prompt
      │
      ▼
DeepSeek API
      │
      ▼
Grounded AI Response
```

This workflow ensures that the chatbot answers questions using information from the ByteWorks knowledge base instead of relying solely on the language model's general knowledge.

---

# Application Preview

## Home Page

![Home Page](assets/home_page.png)

---

## Chatbot Conversation

![Chat Demo](assets/chat_demo.png)

---

# Project Structure

```text
RAG_CHATBOT/
│
├── assets/
│   ├── home_page.png
│   └── chat_demo.png
│
├── app.py
├── llm_with_rag.py
├── customer_service_rag_assignment.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

Navigate into the project:

```bash
cd YOUR_REPOSITORY
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root and add your DeepSeek API key:

```env
DEEPSEEK_API_KEY=your_api_key_here
```

---

# Running the Application

Launch the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser at:

```
http://localhost:8501
```

---

# Example Questions

Try asking questions such as:

- What is the return policy?
- How long does standard shipping take?
- What payment methods do you accept?
- Tell me about international shipping.
- What does the warranty cover?
- Does the warranty cover accidental damage?

The chatbot will answer using the ByteWorks knowledge base.

---

# Key Learning Outcomes

Through this project I learned how to:

- Build a Retrieval-Augmented Generation (RAG) pipeline
- Store and retrieve documents using ChromaDB
- Generate TF-IDF embeddings with scikit-learn
- Engineer prompts for grounded AI responses
- Integrate the DeepSeek API into a Python application
- Build an interactive Streamlit chatbot
- Maintain conversation history using Streamlit Session State
- Reduce AI hallucinations by retrieving relevant documents before generation

---

# Author

**Precious Ajayi**

AI Business Solutions Fellow | Python Developer | Cloud & AI Enthusiast

GitHub: https://github.com/AjB101

---

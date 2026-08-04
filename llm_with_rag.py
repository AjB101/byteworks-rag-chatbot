"""
rag_utils.py

Once you've completed and tested Parts 1-5 in the assignment notebook,
paste your finished code into the matching sections below. This file is
what your Streamlit app (app.py) will import from.
"""

import os
import chromadb
from sklearn.feature_extraction.text import TfidfVectorizer
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# --- Part 1: your knowledge base ---
documents = [
    # TODO: paste your 10 finished documents from Part 1 here

    """Return Policy:
    ByteWorks accepts returns within 30 days of delivery for unopened products in their original packaging.
    Opened products may qualify for store credit after inspection and are subject to a 15% restocking fee.
    Customers must provide the original receipt or order confirmation.""",
    
    """Shipping Policy:
    Standard shipping within the United States takes approximately 3 to 5 business days.
    Expedited shipping options are available during checkout.
    Customers receive a tracking email once an order has been shipped.""",
    
    """Warranty Policy:
    All ByteWorks products include a one-year limited warranty covering manufacturing defects.
    The warranty does not cover accidental damage, misuse, or unauthorized repairs.""",
    
    """Payment Methods:
    ByteWorks accepts Visa, Mastercard, American Express, Discover, PayPal, Apple Pay, and Google Pay.
    Payment is processed securely at the time an order is placed.""",
    
    """Customer Support:
    Customer support is available Monday through Friday from 9:00 AM to 6:00 PM Eastern Time.
    Customers can contact support through live chat, email, or phone.
    Most support requests receive a response within one business day.""",
    
    """Order Tracking:
    Customers receive an email containing a tracking number once an order ships.
    Tracking information may take up to 24 hours to become available on the carrier's website.""",
    
    """Account Management:
    Customers can update their personal information, shipping addresses, saved payment methods, and passwords by logging into their ByteWorks account dashboard.""",
    
    """International Shipping:
    ByteWorks currently ships to the United States, Canada, and the United Kingdom.
    International shipping fees and delivery estimates are calculated during checkout.""",
    
    """Refund Policy:
    Approved refunds are issued to the original payment method within 5 to 10 business days after the returned item has been inspected and approved.""",
    
    """Technical Support:
    Customers experiencing technical issues should contact ByteWorks Technical Support with their product serial number and a detailed description of the issue.
    Support specialists will provide troubleshooting assistance or warranty service if applicable."""

]
doc_ids = [f"doc_{i}" for i in range(len(documents))]


# --- Part 2: build the vector store ---
def build_vector_store(documents, doc_ids):
    """Create a ChromaDB collection and populate it with TF-IDF embeddings."""

    client = chromadb.CloudClient(
        api_key=os.getenv("CHROMADB_API_KEY"),
        tenant=os.getenv("CHROMADB_TENANT"),
        database=os.getenv("CHROMADB_DB")
    )

    # Create (or reuse) the ChromaDB collection
    collection = client.get_or_create_collection(
        name="byteworks_knowledge_base",
        embedding_function=None
    )

    # Create TF-IDF vectors for each document
    vectorizer = TfidfVectorizer()
    doc_embeddings = (
        vectorizer
        .fit_transform(documents)
        .toarray()
        .tolist()
    )

    # Store documents, IDs, and embeddings
    collection.add(
        documents=documents,
        embeddings=doc_embeddings,
        ids=doc_ids
    )

    return collection, vectorizer

# --- Part 3: retrieval ---
def retrieve(collection, vectorizer, question, n_results=3):
    """Retrieve the most relevant documents for a customer question."""

    # Convert the question into a TF-IDF vector
    question_embedding = (
        vectorizer
        .transform([question])
        .toarray()
        .tolist()
    )

    # Search ChromaDB for similar documents
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=n_results
    )

    return results["documents"][0]



# --- Part 4: prompt building + generation ---

SYSTEM_PROMPT = """
You are ByteBot, the AI customer service assistant for ByteWorks.

Answer customer questions using ONLY the information provided in the retrieved context.
Do not make up information or rely on outside knowledge.
If the answer is not contained in the provided context, politely say that you do not know and recommend contacting ByteWorks Customer Support.

Be professional, concise, and friendly.
"""  


def build_prompt(question, retrieved_docs):
    """Create the prompt using the retrieved context and customer question."""

    context = "\n".join(f"- {doc}" for doc in retrieved_docs)

    return f"""
Context:
{context}

Customer Question:
{question}

Answer:
"""


def generate_answer(messages):
    """Generate a grounded response using the DeepSeek API."""

    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key:
        return "(No DEEPSEEK_API_KEY found -- check your .env file)"

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com"
    )

    response = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=messages,
        temperature=0.2
    )

    return response.choices[0].message.content




# --- Part 5: end-to-end chat ---
def chat(collection, vectorizer, question, history=None, n_results=3):
    """Run the complete RAG pipeline with optional conversation memory."""

    # Retrieve relevant documents
    retrieved_docs = retrieve(
        collection,
        vectorizer,
        question,
        n_results
    )

    # Build the current prompt
    prompt = build_prompt(
        question,
        retrieved_docs
    )

    # Start the conversation with the system prompt
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    # Include previous conversation if available
    if history:
        messages.extend(history)

    # Add the current user question
    messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    # Generate and return the final answer
    return generate_answer(messages)
    
   
    
    
   

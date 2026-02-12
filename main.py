import os
from dotenv import load_dotenv
import openai

# Authentication
from azure.core.credentials import AzureKeyCredential

# Azure AI Search
from azure.search.documents import SearchClient

# -------------------------------------------------------------------------
# SETUP
# -------------------------------------------------------------------------

load_dotenv()

# Storage Config
STORAGE_ACCOUNT_URL = os.getenv("AZURE_STORAGE_ACCOUNT_URL")
CONTAINER_NAME = os.getenv("BLOB_CONTAINER_NAME")

# Search Config
SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
SEARCH_INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX_NAME")
SEARCH_API_KEY = os.getenv("AZURE_SEARCH_API_KEY")

# Azure OpenAI Config
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")

# ---------------- CONFIGURE AZURE OPENAI (0.28.0 STYLE) ----------------

openai.api_type = "azure"
openai.api_base = AZURE_ENDPOINT
openai.api_version = "2023-07-01-preview"
openai.api_key = AZURE_API_KEY

# -------------------------------------------------------------------------
# CORE FUNCTIONS
# -------------------------------------------------------------------------

def search_documents(username: str, query: str, top_k: int = 3):
    """
    Searches Azure AI Search using SERVER-SIDE FILTERING.
    """
    try:
        print(f"--- Searching index '{SEARCH_INDEX_NAME}' for: '{query}' ---")

        search_client = SearchClient(
            endpoint=SEARCH_ENDPOINT,
            index_name=SEARCH_INDEX_NAME,
            credential=AzureKeyCredential(SEARCH_API_KEY)
        )

        user_folder_url_prefix = f"{STORAGE_ACCOUNT_URL}/{CONTAINER_NAME}/{username}/"
        upper_bound = user_folder_url_prefix + "~"

        filter_expression = (
            f"metadata_storage_path ge '{user_folder_url_prefix}' and "
            f"metadata_storage_path lt '{upper_bound}'"
        )

        print(f"Applying Server Filter: {filter_expression}")

        results = search_client.search(
            search_text=query,
            filter=filter_expression,
            select=["content", "metadata_storage_path"],
            top=top_k
        )

        documents = []
        for result in results:
            documents.append({
                "content": result["content"],
                "source": result["metadata_storage_path"]
            })

        print(f"Found {len(documents)} relevant documents for user '{username}'.")
        return documents

    except Exception as e:
        print(f"ERROR: Search failed. Details: {e}")
        return []


def generate_rag_answer(user_question: str, context_docs: list):
    try:
        print("--- Generating answer with Azure OpenAI... ---")

        if not context_docs:
            return "I don't know based on the provided documents."

        context_text = "\n\n".join(
            [f"Source: {doc['source']}\nContent: {doc['content']}" for doc in context_docs]
        )

        system_prompt = (
            "You are a strict question-answering assistant.\n"
            "Answer the user's question using ONLY the provided context.\n"
            "If the context does NOT clearly contain the answer, respond with exactly:\n"
            "'I don't know based on the provided documents.'\n"
            "Do NOT guess. Do NOT use outside knowledge."
        )
        print("------ CONTEXT SENT TO MODEL ------")
        print(context_text[:1500])
        print("-----------------------------------")

        response = openai.ChatCompletion.create(
            engine=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Context:\n{context_text}\n\nQuestion: {user_question}"
                }
            ],
            temperature=0.3,
            max_tokens=200
        )

        return response["choices"][0]["message"]["content"]

    except Exception as e:
        print(f"ERROR: OpenAI generation failed. Details: {e}")
        return "Error generating answer."


# -------------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------------

def main():
    current_username = "Mesha"

    # 🔹 Take query from terminal
    user_query = input("Enter your question: ").strip()

    if not user_query:
        print("Query cannot be empty.")
        return

    print(f"\nUser: {current_username}")
    print(f"Query: {user_query}")

    # 1. Search
    context_docs = search_documents(current_username, user_query)

    # 2. Generate
    final_answer = generate_rag_answer(user_query, context_docs)

    # 3. Output
    print("\n" + "=" * 50)
    print("ANSWER:")
    print(final_answer)
    print("=" * 50)


if __name__ == "__main__":
    main()

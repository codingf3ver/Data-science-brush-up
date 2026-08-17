"""
Module 4: Simple RAG System
Build your first Retrieval Augmented Generation system from scratch
"""

import os
from dotenv import load_dotenv
from anthropic import Anthropic
import chromadb
from sentence_transformers import SentenceTransformer

load_dotenv()


class SimpleRAG:
    """
    A simple RAG system that demonstrates the core concepts:
    1. Document storage
    2. Embedding generation
    3. Similarity search
    4. Context-aware generation
    """

    def __init__(self, collection_name="simple_rag"):
        """Initialize RAG components"""
        print("🚀 Initializing Simple RAG System...")

        # LLM client
        self.llm_client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

        # Embedding model
        print("📦 Loading embedding model...")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')

        # Vector database
        print("💾 Setting up vector database...")
        self.chroma_client = chromadb.Client()
        self.collection = self.chroma_client.create_collection(
            name=collection_name,
            metadata={"description": "Simple RAG knowledge base"}
        )

        print("✅ RAG system ready!\n")

    def add_documents(self, documents):
        """
        Add documents to the knowledge base.

        Args:
            documents: List of text documents
        """
        print(f"📝 Adding {len(documents)} documents to knowledge base...")

        # Generate embeddings
        embeddings = self.embedder.encode(documents).tolist()

        # Add to vector database
        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            ids=[f"doc_{i}" for i in range(len(documents))]
        )

        print("✅ Documents added successfully!\n")

    def retrieve(self, query, top_k=3):
        """
        Retrieve relevant documents for a query.

        Args:
            query: User's question
            top_k: Number of documents to retrieve

        Returns:
            List of relevant documents
        """
        print(f"🔍 Searching for: '{query}'")

        # Generate query embedding
        query_embedding = self.embedder.encode([query]).tolist()

        # Search vector database
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k
        )

        documents = results['documents'][0]
        print(f"✅ Found {len(documents)} relevant documents\n")

        return documents

    def generate(self, query, context_docs):
        """
        Generate answer using retrieved context.

        Args:
            query: User's question
            context_docs: List of relevant documents

        Returns:
            Generated answer
        """
        print("💭 Generating answer...")

        # Build context
        context = "\n\n".join([f"Document {i+1}:\n{doc}" for i, doc in enumerate(context_docs)])

        # Create prompt
        prompt = f"""You are a helpful assistant. Answer the question based on the provided context.
If the answer cannot be found in the context, say so.

Context:
{context}

Question: {query}

Answer:"""

        # Generate response
        response = self.llm_client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response.content[0].text
        print("✅ Answer generated!\n")

        return answer

    def query(self, question, top_k=3, show_context=False):
        """
        Complete RAG pipeline: retrieve and generate.

        Args:
            question: User's question
            top_k: Number of documents to retrieve
            show_context: Whether to display retrieved context

        Returns:
            Generated answer
        """
        print("=" * 70)
        print("RAG QUERY PIPELINE")
        print("=" * 70)

        # Step 1: Retrieve
        relevant_docs = self.retrieve(question, top_k)

        if show_context:
            print("📄 Retrieved Context:")
            print("-" * 70)
            for i, doc in enumerate(relevant_docs, 1):
                print(f"\nDocument {i}:")
                print(doc[:200] + "..." if len(doc) > 200 else doc)
            print("\n" + "-" * 70 + "\n")

        # Step 2: Generate
        answer = self.generate(question, relevant_docs)

        return answer


def demo_simple_rag():
    """Demonstrate basic RAG functionality"""

    # Sample knowledge base about Python
    knowledge_base = [
        """Python is a high-level, interpreted programming language created by Guido van Rossum
        and first released in 1991. It emphasizes code readability with significant whitespace.
        Python supports multiple programming paradigms including procedural, object-oriented,
        and functional programming.""",

        """Python lists are ordered, mutable collections that can contain items of different types.
        You create a list using square brackets: my_list = [1, 2, 3]. Lists support indexing,
        slicing, and various methods like append(), extend(), and remove().""",

        """Python dictionaries are unordered collections of key-value pairs. They are created using
        curly braces: my_dict = {'key': 'value'}. Dictionaries provide fast lookup times and are
        mutable. You can access values using keys: my_dict['key'].""",

        """List comprehensions in Python provide a concise way to create lists. The syntax is:
        [expression for item in iterable if condition]. For example: squares = [x**2 for x in range(10)]
        creates a list of squares from 0 to 81.""",

        """Python's for loop iterates over items in a sequence. The syntax is: for item in iterable:
        You can iterate over lists, tuples, dictionaries, strings, and other iterables. The range()
        function is commonly used with for loops to repeat actions a specific number of times.""",

        """Python functions are defined using the 'def' keyword followed by the function name and
        parentheses. They can accept parameters and return values. Functions help organize code
        into reusable blocks. Example: def greet(name): return f'Hello, {name}!'""",

        """Machine learning is a subset of artificial intelligence that enables systems to learn
        and improve from experience without being explicitly programmed. Python is widely used
        for machine learning with libraries like scikit-learn, TensorFlow, and PyTorch.""",

        """NumPy is a fundamental Python library for numerical computing. It provides support for
        large multi-dimensional arrays and matrices, along with a collection of mathematical
        functions to operate on these arrays efficiently. NumPy is the foundation for many
        scientific computing libraries in Python."""
    ]

    # Initialize RAG system
    rag = SimpleRAG(collection_name="python_knowledge")

    # Add documents
    rag.add_documents(knowledge_base)

    # Test queries
    queries = [
        "What is Python and who created it?",
        "How do I create a list in Python?",
        "What are list comprehensions?",
        "Tell me about Python dictionaries",
        "What is machine learning?"
    ]

    print("\n" + "=" * 70)
    print("TESTING RAG SYSTEM")
    print("=" * 70)

    for i, query in enumerate(queries, 1):
        print(f"\n{'=' * 70}")
        print(f"QUERY {i}: {query}")
        print("=" * 70)

        answer = rag.query(query, top_k=2, show_context=True)

        print("\n💡 ANSWER:")
        print("-" * 70)
        print(answer)
        print()

        if i < len(queries):
            input("Press Enter to continue to next query...")


def demo_rag_comparison():
    """Compare RAG vs non-RAG responses"""

    print("\n" + "=" * 70)
    print("COMPARISON: RAG vs Non-RAG")
    print("=" * 70)

    # Custom knowledge (not in Claude's training data)
    custom_knowledge = [
        """Acme Corp's return policy: All items can be returned within 30 days of purchase
        for a full refund. Items must be in original condition with tags attached. Electronics
        require original packaging. Refunds are processed within 5-7 business days.""",

        """Acme Corp office hours: Monday-Friday 9 AM to 6 PM EST. Customer support is available
        via phone at 1-800-ACME-HELP or email at support@acmecorp.com. Live chat is available
        during business hours on our website.""",

        """Acme Corp shipping information: Standard shipping takes 5-7 business days and costs $5.99.
        Express shipping takes 2-3 business days and costs $12.99. Free shipping on orders over $50.
        International shipping available to select countries."""
    ]

    # Initialize RAG
    rag = SimpleRAG(collection_name="acme_corp")
    rag.add_documents(custom_knowledge)

    query = "What is Acme Corp's return policy?"

    # Without RAG (Claude alone)
    print("\n1️⃣ WITHOUT RAG (Claude alone):")
    print("-" * 70)
    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=512,
        messages=[{"role": "user", "content": query}]
    )
    print(response.content[0].text)

    # With RAG
    print("\n2️⃣ WITH RAG (Claude + Retrieved Context):")
    print("-" * 70)
    answer = rag.query(query, top_k=1, show_context=False)
    print(answer)


def exercise_build_your_rag():
    """Exercise: Build your own RAG system"""

    print("\n" + "=" * 70)
    print("EXERCISE: Build Your Own RAG System")
    print("=" * 70)

    print("""
Task: Create a RAG system for a domain you're interested in!

Steps:
1. Choose a domain (movies, sports, cooking, history, etc.)
2. Create 10-15 documents about that domain
3. Initialize a RAG system
4. Add your documents
5. Test with 5 different queries

Example domains:
- Movie database: Information about different movies
- Recipe collection: Different recipes and cooking techniques
- Historical facts: Important events and figures
- Tech concepts: Programming concepts and definitions
- Company knowledge: Internal policies and procedures

Complete the code below:
    """)

    print("""
# Your code here
knowledge_base = [
    # Add your documents here
    "Your first document...",
    "Your second document...",
    # ... more documents
]

# Initialize RAG
rag = SimpleRAG(collection_name="your_domain")

# Add documents
rag.add_documents(knowledge_base)

# Test queries
queries = [
    "Your first question",
    "Your second question",
    # ... more questions
]

for query in queries:
    answer = rag.query(query, top_k=3, show_context=True)
    print(f"\\nQ: {query}")
    print(f"A: {answer}\\n")
    """)


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("MODULE 4: SIMPLE RAG SYSTEM")
    print("Learn to build Retrieval Augmented Generation systems")
    print("=" * 70)

    # Check API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("\n⚠️  Please set ANTHROPIC_API_KEY in your .env file")
        exit(1)

    try:
        # Demo 1: Basic RAG
        print("\n📚 DEMO 1: Basic RAG System")
        demo_simple_rag()

        # Demo 2: RAG vs Non-RAG
        print("\n\n📊 DEMO 2: RAG vs Non-RAG Comparison")
        demo_rag_comparison()

        # Exercise
        print("\n\n🎯 YOUR TURN")
        exercise_build_your_rag()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 70)
    print("KEY CONCEPTS")
    print("=" * 70)
    print("""
1. RAG = Retrieval + Generation
2. Embeddings convert text to vectors
3. Vector databases enable similarity search
4. Retrieved context improves answer quality
5. RAG solves the knowledge cutoff problem
6. RAG reduces hallucinations
7. RAG enables custom knowledge bases
    """)

    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("""
1. Complete the exercise above
2. Experiment with different embedding models
3. Try different numbers of retrieved documents (top_k)
4. Add metadata filtering
5. Implement hybrid search (keywords + semantic)
6. Move on to: 02_advanced_rag.py
    """)

# Generative AI Learning Journey

This repository contains a complete course on Generative AI, LLMs, AI Agents, and RAG systems.

## 📁 Structure

```
genai/
├── COURSE_CURRICULUM.md      # Complete course outline
├── foundations/               # Module 1: Neural networks, transformers
├── generative_ai/            # Module 2: Generative models, fine-tuning
├── llms/                     # Module 3: LLM APIs, prompt engineering
├── rag/                      # Module 4: RAG systems, vector DBs
├── agents/                   # Module 5: AI agents, tool use
├── agentic_ai/              # Module 6: Multi-agent systems
├── production/              # Module 7: Deployment, monitoring
├── evaluation/              # Testing and evaluation tools
└── projects/                # Capstone projects
```

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Basic understanding of Python and ML concepts
- **Choose ONE**: Anthropic API key OR AWS Bedrock access

### Setup

1. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install anthropic boto3 python-dotenv
# Later: pip install -r requirements.txt (for full course)
```

3. Set up API access - **Choose ONE method**:

#### Option A: Anthropic API (Simplest)
```bash
cp .env.example .env
# Edit .env and add: ANTHROPIC_API_KEY=sk-ant-your-key-here
```

#### Option B: AWS Bedrock (For AWS Users)
```bash
cp .env.example .env
# Edit .env and add:
#   AWS_ACCESS_KEY_ID=your_key
#   AWS_SECRET_ACCESS_KEY=your_secret
#   AWS_DEFAULT_REGION=us-east-1
```
📖 **See [AWS_BEDROCK_SETUP.md](AWS_BEDROCK_SETUP.md) for detailed AWS setup**

4. Test your setup:
```bash
# For Anthropic API:
python test_setup.py

# For AWS Bedrock:
python test_bedrock.py
```

5. Start learning!

## 📚 Learning Path

Follow the detailed curriculum in [COURSE_CURRICULUM.md](COURSE_CURRICULUM.md)

### Recommended Order:
1. **Week 1-2**: Foundations - Neural networks and transformers
2. **Week 3-4**: Generative AI - Pre-training, fine-tuning, sampling
3. **Week 5-6**: LLMs - APIs, prompt engineering, advanced techniques
4. **Week 7-8**: RAG - Embeddings, vector DBs, retrieval systems
5. **Week 9-10**: Agents - Tool use, ReAct, memory systems
6. **Week 11-12**: Agentic AI - Multi-agent systems, orchestration
7. **Week 13-14**: Production - Evaluation, monitoring, deployment
8. **Week 15-16**: Capstone Projects

## 🎯 Module Overview

### Module 1: Foundations
- Neural network basics
- Attention mechanisms
- Transformer architecture

### Module 2: Generative AI
- Sampling strategies
- Fine-tuning techniques (LoRA, PEFT)
- Tokenization

### Module 3: Large Language Models
- LLM architectures and APIs
- Prompt engineering
- Advanced prompting (CoT, ToT, ReAct)

### Module 4: RAG Systems
- Embeddings and vector search
- Vector databases
- Document processing
- Advanced RAG patterns

### Module 5: AI Agents
- Agent architectures
- Tool use and function calling
- Agent memory
- Production agents

### Module 6: Agentic AI
- Multi-agent systems
- Agent orchestration
- Specialized agents
- Agentic RAG

### Module 7: Production
- Evaluation and testing
- Observability
- Safety and alignment
- Deployment

## 🛠️ Tools & Technologies

- **LLM APIs**: Anthropic Claude, OpenAI
- **Frameworks**: LangChain, LlamaIndex, LangGraph
- **Vector DBs**: ChromaDB, FAISS, Pinecone
- **Monitoring**: LangSmith, Phoenix, Weights & Biases
- **Deployment**: FastAPI, Docker

## 📖 Resources

### Essential Papers
- Attention Is All You Need (Transformers)
- GPT-3: Language Models are Few-Shot Learners
- ReAct: Reasoning and Acting in LLMs
- RAG: Retrieval-Augmented Generation
- LoRA: Low-Rank Adaptation

### Documentation
- [Anthropic Claude API](https://docs.anthropic.com)
- [LangChain Docs](https://python.langchain.com)
- [LlamaIndex Docs](https://docs.llamaindex.ai)

## 🎓 Projects

### Beginner
- Text classifier with transformers
- Domain-specific text generator
- Simple RAG Q&A system

### Intermediate
- Production RAG system
- Customer support agent
- Research assistant

### Advanced
- Multi-agent research system
- Code assistant with tool use
- Enterprise knowledge management system

## 📝 Notes

- Each module includes theory, practice exercises, and projects
- Complete exercises before moving to the next module
- Build projects to solidify understanding
- Join communities to ask questions and share progress

## 🤝 Contributing

Feel free to:
- Add your own examples
- Improve documentation
- Share your projects
- Help others learn

## 📄 License

This educational material is for learning purposes.

---

**Start your journey today!** Open [COURSE_CURRICULUM.md](COURSE_CURRICULUM.md) and begin with Module 1.

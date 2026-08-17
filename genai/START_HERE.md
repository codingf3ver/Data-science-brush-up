# 🚀 START HERE - Your First 30 Minutes

Welcome to the Generative AI Course! This guide will get you started in the next 30 minutes.

---

## ⚡ Quick Setup (10 minutes)

### Step 1: Check Python Version
```bash
python --version
# Should be Python 3.9 or higher
```

### Step 2: Create Virtual Environment
```bash
cd genai
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Essential Packages (Start Small)
```bash
# Install core packages first
pip install anthropic python-dotenv

# Later, install full requirements when needed:
# pip install -r requirements.txt
```

### Step 4: Set Up API Key
```bash
# Copy the example file
cp .env.example .env

# Edit .env and add your Anthropic API key
# Get your key from: https://console.anthropic.com
```

Your `.env` should look like:
```
ANTHROPIC_API_KEY=sk-ant-your-actual-key-here
```

---

## 🎯 Your First LLM Call (5 minutes)

Run this simple script to verify everything works:

```python
# test_setup.py
import os
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

response = client.messages.create(
    model="claude-sonnet-4-5",
    max_tokens=100,
    messages=[{
        "role": "user",
        "content": "Say 'Hello! I'm ready to learn about AI!' in a fun way."
    }]
)

print(response.content[0].text)
```

Run it:
```bash
python test_setup.py
```

✅ If you see a response, you're all set!

---

## 📚 Three Learning Paths (Choose One)

### 🏃 Path 1: Fast Track (Skip Theory, Build Projects)
**For**: Developers who want to build AI apps quickly

**Timeline**: 4-6 weeks

**Focus**:
1. Week 1: `llms/01_first_api_call.py` + `llms/02_prompt_engineering.py`
2. Week 2: `rag/01_simple_rag.py` + Build custom RAG
3. Week 3: `agents/01_simple_agent.py` + Add tools
4. Week 4-6: Build real project

**Skip**: Deep neural network theory, transformer implementation from scratch

---

### 🎓 Path 2: Comprehensive (Full Course)
**For**: Those who want deep understanding

**Timeline**: 12-16 weeks

**Focus**:
- All modules in order
- Complete all exercises
- Build all projects
- Read research papers

**Start**: Module 1 - Foundations

---

### 🔬 Path 3: Research-Focused
**For**: Academic or research-oriented learners

**Timeline**: 12-16 weeks

**Focus**:
- Deep dive into fundamentals
- Implement papers from scratch
- Experiment with techniques
- Contribute to research

**Start**: Module 1, but read papers first

---

## 🎬 Recommended First Day

### Morning (2 hours)
1. ☕ Read `COURSE_CURRICULUM.md` overview (30 min)
2. 🔧 Complete setup above (30 min)
3. 🚀 Run `llms/01_first_api_call.py` (1 hour)

### Afternoon (2 hours)
1. 📝 Run `llms/02_prompt_engineering.py` (1 hour)
2. 🧪 Experiment with your own prompts (30 min)
3. 💡 Start planning your first project (30 min)

### Evening (Optional 1 hour)
1. 📖 Read papers or watch videos
2. 🌐 Join AI communities
3. 🗒️ Journal what you learned

---

## 💡 Three Key Files to Master First

### 1. `llms/01_first_api_call.py`
**What**: Learn to call LLM APIs  
**Why**: Foundation of everything  
**Time**: 30 minutes  

### 2. `llms/02_prompt_engineering.py`
**What**: Master prompt engineering  
**Why**: 80% of LLM success is good prompts  
**Time**: 1-2 hours  

### 3. `rag/01_simple_rag.py`
**What**: Build your first RAG system  
**Why**: Most common real-world use case  
**Time**: 1 hour  

---

## 🎯 First Week Goals

By end of week 1, you should be able to:

- [ ] Make API calls to Claude
- [ ] Write effective prompts
- [ ] Understand temperature and sampling
- [ ] Have multi-turn conversations
- [ ] Build a simple chatbot
- [ ] Understand when to use RAG vs fine-tuning

**Proof of Learning**: Build a simple Q&A bot about your favorite topic

---

## 🏗️ Project Ideas for Week 1

Choose one to build:

### 1. Personal Study Assistant
- Upload your notes
- Ask questions about them
- Get study tips

### 2. Code Explainer
- Paste code
- Get line-by-line explanation
- Learn programming concepts

### 3. Writing Coach
- Input your writing
- Get feedback on style, clarity
- Improve your writing

### 4. Fun Chatbot
- Movie recommender
- Recipe generator  
- Travel planner

---

## 📖 Essential Reading (Pick 1-2)

### For Beginners
- "What Is ChatGPT Doing?" by Stephen Wolfram
- "The Illustrated Transformer" (blog post)

### For Developers
- Anthropic Claude API Documentation
- LangChain Documentation intro

### For Researchers
- "Attention Is All You Need" paper
- "Language Models are Few-Shot Learners"

---

## 🆘 Troubleshooting

### "ModuleNotFoundError: No module named 'anthropic'"
```bash
pip install anthropic
```

### "API key not found"
- Check `.env` file exists
- Check key format: `ANTHROPIC_API_KEY=sk-ant-...`
- Make sure `load_dotenv()` is called

### "Rate limit exceeded"
- You're making too many requests
- Add delays between calls
- Upgrade your API plan

### "Model not found"
- Use `claude-sonnet-4-5` (current)
- Check model availability in your region
- Update `anthropic` package

### "Import errors"
```bash
# Reinstall packages
pip install --upgrade anthropic python-dotenv
```

---

## 💰 Cost Expectations

### API Costs (Approximate)
- **Learning/Testing**: $5-10/month
- **Building Projects**: $20-50/month  
- **Production Apps**: Varies widely

### Tips to Save Money
1. Use Haiku for simple tasks (cheaper)
2. Cache system prompts
3. Limit max_tokens
4. Test with small datasets first
5. Use free tier limits wisely

---

## 🎓 Learning Resources

### Official Docs
- [Anthropic Claude Docs](https://docs.anthropic.com)
- [OpenAI API Docs](https://platform.openai.com/docs)

### Communities
- Reddit: r/LocalLLaMA, r/ClaudeAI
- Discord: LangChain, AI Engineering
- Twitter: Follow @AnthropicAI, @OpenAI

### Video Resources
- 3Blue1Brown (Neural Networks)
- Andrej Karpathy (GPT explanations)
- Fast.ai courses

---

## ✅ Quick Checklist

Before moving forward, make sure:

- [ ] Python 3.9+ installed
- [ ] Virtual environment created
- [ ] `anthropic` package installed
- [ ] API key in `.env` file
- [ ] Ran first test successfully
- [ ] Read `COURSE_CURRICULUM.md` overview
- [ ] Chosen your learning path
- [ ] Set aside learning time (3-5 hours/week minimum)

---

## 🚀 Next Steps

### Today
1. Complete setup
2. Run first example
3. Experiment with prompts

### This Week
1. Complete LLM module (Module 3)
2. Build simple chatbot
3. Start learning RAG

### This Month
1. Complete Modules 3-4
2. Build RAG project
3. Start agents module

---

## 🎉 You're Ready!

### Choose Your Starting Point:

**🏃 Want to build fast?**  
→ Go to `llms/01_first_api_call.py`

**🎓 Want deep understanding?**  
→ Go to `foundations/01_neural_networks_basics.py`

**🔍 Want to see what's possible?**  
→ Read `COURSE_CURRICULUM.md` first

**📊 Want structured plan?**  
→ Check `LEARNING_GUIDE.md`

---

## 💬 Final Words

**Remember**:
- It's okay to feel overwhelmed at first
- You don't need to know everything
- Focus on building projects
- Learning by doing is most effective
- The AI field evolves fast - stay curious!

**Most Important**: Just start! Open the first file and run it. You'll learn as you go.

---

## 🎯 Your Mission Today

Pick ONE of these:

```bash
# Option 1: Make your first API call
python llms/01_first_api_call.py

# Option 2: Learn prompt engineering  
python llms/02_prompt_engineering.py

# Option 3: Build simple RAG
python rag/01_simple_rag.py

# Option 4: Create an agent
python agents/01_simple_agent.py
```

**Which will you choose?** 🚀

---

**Need Help?**
- Check the troubleshooting section
- Review error messages carefully
- Google the error (you're not alone!)
- Ask in communities

**Ready to begin?** Let's go! 🎉

---

*Start with `llms/01_first_api_call.py` - it's the easiest entry point!*

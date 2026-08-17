# ⚡ AWS Bedrock Quick Start (5 Minutes)

Get started with Claude on AWS Bedrock in 5 minutes.

---

## ✅ Prerequisites Checklist

- [ ] AWS Account created
- [ ] AWS CLI installed
- [ ] Python 3.9+ installed

---

## 🚀 Setup (5 Steps)

### 1. Install Packages (30 seconds)

```bash
pip install anthropic boto3 python-dotenv
```

### 2. Configure AWS Credentials (1 minute)

```bash
aws configure
```

Enter when prompted:
- AWS Access Key ID: `your_access_key_id`
- AWS Secret Access Key: `your_secret_key`
- Default region: `us-east-1`
- Default output format: `json`

### 3. Enable Bedrock Models (2 minutes)

1. Go to: https://console.aws.amazon.com/bedrock/
2. Click "Model access" (left sidebar)
3. Click "Manage model access"
4. Check these boxes:
   - ✅ Claude 3.5 Sonnet
   - ✅ Claude 3 Haiku
5. Click "Request model access"
6. Wait for approval (usually instant)

### 4. Create .env File (30 seconds)

```bash
cd genai
cp .env.example .env
```

Edit `.env`:
```bash
AWS_ACCESS_KEY_ID=your_access_key_id_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_DEFAULT_REGION=us-east-1
```

### 5. Test Connection (1 minute)

```bash
python test_bedrock.py
```

✅ If you see a response from Claude, you're done!

---

## 💻 Your First API Call

```python
from anthropic import AnthropicBedrock

client = AnthropicBedrock()

response = client.messages.create(
    model="anthropic.claude-3-5-sonnet-20241022-v2:0",
    max_tokens=100,
    messages=[{
        "role": "user",
        "content": "Hello!"
    }]
)

print(response.content[0].text)
```

---

## 📚 Course Files for AWS Bedrock

All course files have AWS Bedrock versions:

```bash
# Original (Anthropic API)
python llms/01_first_api_call.py
python rag/01_simple_rag.py
python agents/01_simple_agent.py

# AWS Bedrock versions
python llms/01_first_api_call_bedrock.py
python rag/01_simple_rag_bedrock.py
python agents/01_simple_agent_bedrock.py
```

**Use the `*_bedrock.py` files for AWS!**

---

## 🔧 Common Issues

### "Could not connect"
- ✅ Check region: Use `us-east-1` or `us-west-2`
- ✅ Verify AWS credentials are set

### "Access denied"
- ✅ Enable model access in Bedrock console
- ✅ Check IAM permissions

### "Model not found"
- ✅ Use full model ID: `anthropic.claude-3-5-sonnet-20241022-v2:0`

---

## 💰 Costs

Same pricing as Anthropic API:
- **Haiku**: $0.25/$1.25 per million tokens (cheapest)
- **Sonnet 3.5**: $3/$15 per million tokens (recommended)
- **Opus**: $15/$75 per million tokens (most capable)

**For learning: ~$5-10/month**

---

## 🎯 Next Steps

1. ✅ Run `test_bedrock.py` to verify setup
2. ✅ Try `agents/01_simple_agent_bedrock.py`
3. ✅ Build your first project!

---

## 📖 Full Documentation

For detailed information, see:
- [AWS_BEDROCK_SETUP.md](AWS_BEDROCK_SETUP.md) - Complete guide
- [AWS Bedrock Docs](https://docs.aws.amazon.com/bedrock/)

---

**You're ready! Start building with Claude on AWS! 🚀**

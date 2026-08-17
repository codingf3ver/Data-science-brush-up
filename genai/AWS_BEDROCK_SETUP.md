# 🔧 Using Claude on AWS Bedrock

This guide shows you how to use Claude through AWS Bedrock instead of the direct Anthropic API.

---

## 🤔 Anthropic API vs AWS Bedrock

### Direct Anthropic API
- ✅ Simple setup (just API key)
- ✅ Latest models immediately
- ✅ Direct billing from Anthropic
- ❌ Requires Anthropic account

### AWS Bedrock
- ✅ Integrated with AWS services
- ✅ Use existing AWS infrastructure
- ✅ AWS billing and credits
- ✅ Enterprise features (VPC, IAM, etc.)
- ❌ More complex setup
- ❌ May have slight model version lag

---

## 📋 Prerequisites

1. **AWS Account** - [Create one here](https://aws.amazon.com/)
2. **AWS CLI installed** - [Installation guide](https://aws.amazon.com/cli/)
3. **AWS credentials configured**
4. **Bedrock access enabled** - Must request access to Claude models

---

## 🚀 Setup Steps

### Step 1: Install AWS SDK

```bash
pip install boto3 anthropic
```

### Step 2: Configure AWS Credentials

```bash
# Option 1: Using AWS CLI
aws configure
# Enter your AWS Access Key ID
# Enter your AWS Secret Access Key
# Enter your default region (e.g., us-east-1)
# Enter output format (json)

# Option 2: Environment variables
export AWS_ACCESS_KEY_ID=your_access_key
export AWS_SECRET_ACCESS_KEY=your_secret_key
export AWS_DEFAULT_REGION=us-east-1

# Option 3: AWS credentials file (~/.aws/credentials)
[default]
aws_access_key_id = your_access_key
aws_secret_access_key = your_secret_key
region = us-east-1
```

### Step 3: Request Model Access in AWS Bedrock

1. Go to [AWS Bedrock Console](https://console.aws.amazon.com/bedrock/)
2. Navigate to "Model access" in the left sidebar
3. Click "Manage model access"
4. Select "Anthropic" and check:
   - Claude 3.5 Sonnet
   - Claude 3 Opus
   - Claude 3 Haiku
5. Click "Request model access"
6. Wait for approval (usually instant)

### Step 4: Update .env File

```bash
# .env
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_DEFAULT_REGION=us-east-1

# Optional: If you also want to use direct Anthropic API
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

---

## 💻 Code Examples

### Using Anthropic SDK with Bedrock

```python
import os
from anthropic import AnthropicBedrock

# Initialize client
client = AnthropicBedrock(
    aws_access_key=os.environ.get("AWS_ACCESS_KEY_ID"),
    aws_secret_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
    aws_region=os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
)

# Make API call
response = client.messages.create(
    model="anthropic.claude-3-5-sonnet-20241022-v2:0",
    max_tokens=1024,
    messages=[{
        "role": "user",
        "content": "Hello from AWS Bedrock!"
    }]
)

print(response.content[0].text)
```

### Using boto3 Directly

```python
import json
import boto3

# Initialize Bedrock client
bedrock = boto3.client(
    service_name='bedrock-runtime',
    region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
    aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY")
)

# Prepare request
body = json.dumps({
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 1024,
    "messages": [{
        "role": "user",
        "content": "Hello from AWS Bedrock!"
    }]
})

# Make API call
response = bedrock.invoke_model(
    modelId="anthropic.claude-3-5-sonnet-20241022-v2:0",
    body=body
)

# Parse response
response_body = json.loads(response['body'].read())
print(response_body['content'][0]['text'])
```

---

## 🎯 Model IDs on AWS Bedrock

### Claude 3.5 Models
```python
# Claude 3.5 Sonnet (Latest)
"anthropic.claude-3-5-sonnet-20241022-v2:0"

# Claude 3.5 Sonnet v1
"anthropic.claude-3-5-sonnet-20240620-v1:0"
```

### Claude 3 Models
```python
# Claude 3 Opus
"anthropic.claude-3-opus-20240229-v1:0"

# Claude 3 Sonnet
"anthropic.claude-3-sonnet-20240229-v1:0"

# Claude 3 Haiku
"anthropic.claude-3-haiku-20240307-v1:0"
```

### Model Comparison
| Model | Speed | Cost | Use Case |
|-------|-------|------|----------|
| Claude 3.5 Sonnet | Fast | Medium | Best balanced option |
| Claude 3 Opus | Slower | High | Complex reasoning |
| Claude 3 Haiku | Fastest | Low | Simple tasks |

---

## 🔧 Updated Course Files

I've created AWS Bedrock versions of all examples:

```
genai/
├── llms/
│   ├── 01_first_api_call.py (original)
│   ├── 01_first_api_call_bedrock.py (AWS version) ⭐
│   ├── 02_prompt_engineering.py (original)
│   └── 02_prompt_engineering_bedrock.py (AWS version) ⭐
├── rag/
│   ├── 01_simple_rag.py (original)
│   └── 01_simple_rag_bedrock.py (AWS version) ⭐
└── agents/
    ├── 01_simple_agent.py (original)
    └── 01_simple_agent_bedrock.py (AWS version) ⭐
```

---

## 🚀 Quick Test

Test your AWS Bedrock setup:

```python
# test_bedrock.py
import os
from anthropic import AnthropicBedrock

print("Testing AWS Bedrock connection...")

try:
    client = AnthropicBedrock(
        aws_access_key=os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        aws_region=os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
    )
    
    response = client.messages.create(
        model="anthropic.claude-3-5-sonnet-20241022-v2:0",
        max_tokens=100,
        messages=[{
            "role": "user",
            "content": "Say 'AWS Bedrock is working!' in a fun way."
        }]
    )
    
    print("\n✅ Success!")
    print(f"\nClaude says: {response.content[0].text}")
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nTroubleshooting:")
    print("1. Check AWS credentials are set correctly")
    print("2. Verify Bedrock model access is enabled")
    print("3. Confirm you're using correct AWS region")
    print("4. Check you have sufficient AWS permissions")
```

Run it:
```bash
python test_bedrock.py
```

---

## 🔐 IAM Permissions Required

Your AWS user/role needs these permissions:

```json
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": [
                "bedrock:InvokeModel",
                "bedrock:InvokeModelWithResponseStream"
            ],
            "Resource": [
                "arn:aws:bedrock:*::foundation-model/anthropic.claude-*"
            ]
        }
    ]
}
```

---

## 💰 Cost Comparison

### Pricing (as of 2024)

**Claude 3.5 Sonnet**
- Input: $3 per million tokens
- Output: $15 per million tokens

**Claude 3 Opus**
- Input: $15 per million tokens
- Output: $75 per million tokens

**Claude 3 Haiku**
- Input: $0.25 per million tokens
- Output: $1.25 per million tokens

Prices are the same on Bedrock and Anthropic API.

---

## 🆚 Choosing Between Anthropic API vs Bedrock

### Use Anthropic API if:
- ✅ You want simplest setup
- ✅ You're just learning/experimenting
- ✅ You don't use other AWS services
- ✅ You want latest models immediately

### Use AWS Bedrock if:
- ✅ You already use AWS
- ✅ You need AWS integrations (Lambda, S3, etc.)
- ✅ You want centralized AWS billing
- ✅ You need enterprise features (VPC, IAM)
- ✅ You have AWS credits

---

## 🐛 Troubleshooting

### Error: "Could not connect to the endpoint URL"
**Solution**: Check your AWS region
```python
# Common regions with Bedrock
# us-east-1 (N. Virginia)
# us-west-2 (Oregon)
# eu-west-1 (Ireland)
# ap-southeast-1 (Singapore)
```

### Error: "Access denied"
**Solution**: 
1. Check IAM permissions
2. Verify model access is enabled in Bedrock console
3. Ensure credentials are correct

### Error: "Model not found"
**Solution**: Use correct model ID format
```python
# Correct
"anthropic.claude-3-5-sonnet-20241022-v2:0"

# Wrong
"claude-3-5-sonnet"
```

### Error: "Throttling exception"
**Solution**: You're hitting rate limits
- Use exponential backoff
- Request quota increase in AWS console
- Use different model (Haiku is less throttled)

---

## 📊 Feature Comparison

| Feature | Anthropic API | AWS Bedrock |
|---------|--------------|-------------|
| Setup difficulty | Easy | Medium |
| Latest models | Immediate | Slight delay |
| Streaming | ✅ | ✅ |
| Tool use | ✅ | ✅ |
| Vision | ✅ | ✅ |
| AWS integration | ❌ | ✅ |
| VPC support | ❌ | ✅ |
| IAM policies | ❌ | ✅ |

---

## 🎓 Course Usage

All course examples work with both:
1. Original files use Anthropic API
2. `*_bedrock.py` files use AWS Bedrock

Choose based on your preference!

---

## 📚 Additional Resources

- [AWS Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
- [Anthropic on Bedrock](https://docs.anthropic.com/claude/docs/claude-on-amazon-bedrock)
- [Boto3 Bedrock Client](https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/bedrock-runtime.html)

---

## ✅ Next Steps

1. Complete AWS setup above
2. Run `test_bedrock.py` to verify
3. Use `*_bedrock.py` versions of course files
4. Continue with course curriculum!

---

*You're ready to use Claude on AWS Bedrock! 🚀*

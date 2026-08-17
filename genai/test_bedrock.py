"""
Test AWS Bedrock Connection
Quick test to verify your AWS Bedrock setup is working
"""

import os
from dotenv import load_dotenv
from anthropic import AnthropicBedrock

load_dotenv()


def test_bedrock_connection():
    """Test basic connection to AWS Bedrock"""
    print("=" * 70)
    print("Testing AWS Bedrock Connection")
    print("=" * 70)

    # Check environment variables
    print("\n1. Checking AWS credentials...")
    aws_key = os.environ.get("AWS_ACCESS_KEY_ID")
    aws_secret = os.environ.get("AWS_SECRET_ACCESS_KEY")
    aws_region = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")

    if not aws_key:
        print("❌ AWS_ACCESS_KEY_ID not found")
        print("   Set it in .env file or environment")
        return False
    else:
        print(f"✅ AWS_ACCESS_KEY_ID: {aws_key[:10]}...")

    if not aws_secret:
        print("❌ AWS_SECRET_ACCESS_KEY not found")
        print("   Set it in .env file or environment")
        return False
    else:
        print(f"✅ AWS_SECRET_ACCESS_KEY: {aws_secret[:10]}...")

    print(f"✅ AWS_DEFAULT_REGION: {aws_region}")

    # Initialize client
    print("\n2. Initializing Bedrock client...")
    try:
        client = AnthropicBedrock(
            aws_access_key=aws_key,
            aws_secret_key=aws_secret,
            aws_region=aws_region
        )
        print("✅ Client initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize client: {e}")
        return False

    # Test API call
    print("\n3. Making test API call...")
    try:
        response = client.messages.create(
            model="anthropic.claude-3-5-sonnet-20241022-v2:0",
            max_tokens=100,
            messages=[{
                "role": "user",
                "content": "Say 'AWS Bedrock is working!' in a fun, enthusiastic way."
            }]
        )

        print("✅ API call successful!")
        print("\n" + "=" * 70)
        print("Response from Claude:")
        print("=" * 70)
        print(response.content[0].text)
        print("=" * 70)

        print(f"\n📊 Usage:")
        print(f"   Input tokens: {response.usage.input_tokens}")
        print(f"   Output tokens: {response.usage.output_tokens}")

        return True

    except Exception as e:
        print(f"❌ API call failed: {e}")
        print("\n🔧 Troubleshooting:")
        print("   1. Verify Bedrock model access is enabled in AWS Console")
        print("   2. Check IAM permissions for bedrock:InvokeModel")
        print("   3. Confirm region supports Bedrock (try us-east-1)")
        print("   4. Verify AWS credentials are correct")
        return False


def test_available_models():
    """Test different Claude models on Bedrock"""
    print("\n\n" + "=" * 70)
    print("Testing Available Models")
    print("=" * 70)

    client = AnthropicBedrock(
        aws_access_key=os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        aws_region=os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
    )

    models = [
        ("Claude 3.5 Sonnet", "anthropic.claude-3-5-sonnet-20241022-v2:0"),
        ("Claude 3 Haiku", "anthropic.claude-3-haiku-20240307-v1:0"),
        # ("Claude 3 Opus", "anthropic.claude-3-opus-20240229-v1:0"),  # Expensive, uncomment if needed
    ]

    for name, model_id in models:
        print(f"\nTesting {name}...")
        try:
            response = client.messages.create(
                model=model_id,
                max_tokens=50,
                messages=[{
                    "role": "user",
                    "content": "Say hello in 5 words or less."
                }]
            )
            print(f"✅ {name}: {response.content[0].text}")
        except Exception as e:
            print(f"❌ {name}: {str(e)[:100]}...")


def test_streaming():
    """Test streaming responses"""
    print("\n\n" + "=" * 70)
    print("Testing Streaming")
    print("=" * 70)

    client = AnthropicBedrock(
        aws_access_key=os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        aws_region=os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
    )

    print("\nClaude (streaming): ", end="", flush=True)

    try:
        with client.messages.stream(
            model="anthropic.claude-3-5-sonnet-20241022-v2:0",
            max_tokens=100,
            messages=[{
                "role": "user",
                "content": "Count from 1 to 5 with a comment after each number."
            }]
        ) as stream:
            for text in stream.text_stream:
                print(text, end="", flush=True)

        print("\n✅ Streaming works!")

    except Exception as e:
        print(f"\n❌ Streaming failed: {e}")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("AWS BEDROCK SETUP TEST")
    print("=" * 70)

    # Check for environment file
    if not os.path.exists(".env"):
        print("\n⚠️  Warning: .env file not found")
        print("   Create one from .env.example")

    # Run basic test
    success = test_bedrock_connection()

    if success:
        print("\n\n🎉 SUCCESS! Your AWS Bedrock setup is working!")

        # Run additional tests
        try:
            test_available_models()
            test_streaming()
        except Exception as e:
            print(f"\n⚠️  Additional tests failed: {e}")

        print("\n" + "=" * 70)
        print("NEXT STEPS")
        print("=" * 70)
        print("✅ Your setup is complete!")
        print("✅ You can now use any *_bedrock.py course file")
        print("\nTry:")
        print("  python llms/01_first_api_call_bedrock.py")
        print("  python rag/01_simple_rag_bedrock.py")
        print("  python agents/01_simple_agent_bedrock.py")

    else:
        print("\n\n❌ Setup incomplete. Please fix the errors above.")
        print("\n📖 For detailed setup instructions, see:")
        print("   AWS_BEDROCK_SETUP.md")

"""
Module 3.2: Your First LLM API Call
Learn to interact with Claude and OpenAI APIs
"""

import os
from dotenv import load_dotenv
from anthropic import Anthropic
# from openai import OpenAI  # Uncomment if you want to use OpenAI

# Load environment variables
load_dotenv()


def call_claude_simple():
    """
    Make a simple API call to Claude.
    This is your first interaction with a real LLM!
    """
    print("=" * 60)
    print("Example 1: Simple Claude API Call")
    print("=" * 60)

    # Initialize the client
    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    # Create a message
    response = client.messages.create(
        model="claude-sonnet-4-5",  # Claude Sonnet 4.5 - fast and capable
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": "Explain what a large language model is in simple terms."
            }
        ]
    )

    # Print the response
    print(f"\nUser: Explain what a large language model is in simple terms.")
    print(f"\nClaude: {response.content[0].text}")
    print(f"\nTokens used: {response.usage.input_tokens} input, {response.usage.output_tokens} output")


def call_claude_with_system_prompt():
    """
    Use a system prompt to control Claude's behavior.
    System prompts are powerful for setting context and tone.
    """
    print("\n" + "=" * 60)
    print("Example 2: Using System Prompts")
    print("=" * 60)

    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        system="You are a pirate captain. Speak like a pirate in all your responses.",
        messages=[
            {
                "role": "user",
                "content": "Tell me about machine learning."
            }
        ]
    )

    print(f"\nSystem: You are a pirate captain. Speak like a pirate in all your responses.")
    print(f"\nUser: Tell me about machine learning.")
    print(f"\nClaude: {response.content[0].text}")


def call_claude_with_parameters():
    """
    Experiment with different parameters.
    Temperature controls randomness: 0 = deterministic, 1 = creative
    """
    print("\n" + "=" * 60)
    print("Example 3: Controlling Temperature")
    print("=" * 60)

    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    prompt = "Write a creative opening line for a science fiction story."

    # Low temperature (deterministic)
    print("\nWith temperature=0 (deterministic):")
    response_low = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=100,
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}]
    )
    print(response_low.content[0].text)

    # High temperature (creative)
    print("\nWith temperature=1.0 (creative):")
    response_high = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=100,
        temperature=1.0,
        messages=[{"role": "user", "content": prompt}]
    )
    print(response_high.content[0].text)


def call_claude_streaming():
    """
    Stream responses in real-time.
    Essential for building responsive user interfaces.
    """
    print("\n" + "=" * 60)
    print("Example 4: Streaming Responses")
    print("=" * 60)

    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    print("\nUser: Count from 1 to 10 slowly.")
    print("\nClaude (streaming): ", end="", flush=True)

    with client.messages.stream(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": "Count from 1 to 10, adding a short comment after each number."
            }
        ]
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)

    print("\n")


def multi_turn_conversation():
    """
    Have a multi-turn conversation with Claude.
    Shows how to maintain context across multiple exchanges.
    """
    print("\n" + "=" * 60)
    print("Example 5: Multi-Turn Conversation")
    print("=" * 60)

    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    # Conversation history
    conversation = [
        {
            "role": "user",
            "content": "My name is Alex and I'm learning about AI."
        }
    ]

    # First turn
    response1 = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        messages=conversation
    )

    print("\nUser: My name is Alex and I'm learning about AI.")
    print(f"Claude: {response1.content[0].text}")

    # Add to conversation history
    conversation.append({
        "role": "assistant",
        "content": response1.content[0].text
    })

    conversation.append({
        "role": "user",
        "content": "What's my name? And what am I learning about?"
    })

    # Second turn
    response2 = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        messages=conversation
    )

    print("\nUser: What's my name? And what am I learning about?")
    print(f"Claude: {response2.content[0].text}")


def compare_models():
    """
    Compare different Claude models.
    Each model has different capabilities and cost.
    """
    print("\n" + "=" * 60)
    print("Example 6: Comparing Claude Models")
    print("=" * 60)

    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    prompt = "Explain quantum computing in one sentence."

    models = [
        "claude-haiku-4-5",      # Fast and cost-effective
        "claude-sonnet-4-5",     # Balanced performance
        "claude-opus-4-8",       # Most capable
    ]

    for model in models:
        print(f"\n{model}:")
        try:
            response = client.messages.create(
                model=model,
                max_tokens=200,
                messages=[{"role": "user", "content": prompt}]
            )
            print(response.content[0].text)
            print(f"Tokens: {response.usage.input_tokens} in, {response.usage.output_tokens} out")
        except Exception as e:
            print(f"Error: {e}")


# Exercise functions for you to complete
def exercise_1_custom_prompt():
    """
    EXERCISE 1: Create your own prompt
    Task: Ask Claude to help you understand a concept you're curious about
    """
    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    # TODO: Replace with your own prompt
    your_prompt = "YOUR PROMPT HERE"

    # TODO: Make the API call and print the response
    print("\n" + "=" * 60)
    print("EXERCISE 1: Your Custom Prompt")
    print("=" * 60)
    # Your code here


def exercise_2_system_prompt():
    """
    EXERCISE 2: Experiment with system prompts
    Task: Create a system prompt that makes Claude act as a specific character or expert
    """
    print("\n" + "=" * 60)
    print("EXERCISE 2: Custom System Prompt")
    print("=" * 60)
    # Your code here


def exercise_3_temperature():
    """
    EXERCISE 3: Test temperature effects
    Task: Run the same prompt with temperature 0, 0.5, and 1.0
    Compare the outputs
    """
    print("\n" + "=" * 60)
    print("EXERCISE 3: Temperature Experiments")
    print("=" * 60)
    # Your code here


def exercise_4_conversation():
    """
    EXERCISE 4: Build a chatbot
    Task: Create a 5-turn conversation on any topic
    Make sure context is preserved
    """
    print("\n" + "=" * 60)
    print("EXERCISE 4: Multi-Turn Chatbot")
    print("=" * 60)
    # Your code here


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Module 3.2: Working with LLM APIs")
    print("Learn to interact with Claude API")
    print("=" * 70)

    # Check for API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("\n⚠️  Warning: ANTHROPIC_API_KEY not found in environment variables")
        print("Please set it in your .env file or environment")
        print("\nTo get an API key:")
        print("1. Visit https://console.anthropic.com")
        print("2. Create an account or sign in")
        print("3. Generate an API key")
        print("4. Add it to your .env file: ANTHROPIC_API_KEY=your_key_here")
        exit(1)

    # Run all examples
    try:
        call_claude_simple()
        call_claude_with_system_prompt()
        call_claude_with_parameters()
        call_claude_streaming()
        multi_turn_conversation()
        compare_models()

        # Exercises (uncomment to test)
        # exercise_1_custom_prompt()
        # exercise_2_system_prompt()
        # exercise_3_temperature()
        # exercise_4_conversation()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nCommon issues:")
        print("- Invalid API key")
        print("- No API credits")
        print("- Network connectivity")

    print("\n" + "=" * 70)
    print("Next Steps:")
    print("=" * 70)
    print("1. Complete the exercises above")
    print("2. Try different prompts and see how Claude responds")
    print("3. Experiment with system prompts for different personas")
    print("4. Build a simple CLI chatbot")
    print("5. Move on to 02_prompt_engineering.py")

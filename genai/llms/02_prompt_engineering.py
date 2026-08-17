"""
Module 3.3: Prompt Engineering Fundamentals
Master the art of crafting effective prompts for LLMs
"""

import os
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()


class PromptExamples:
    """Collection of prompt engineering examples and patterns"""

    def __init__(self):
        self.client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def run_prompt(self, title, system=None, user_prompt=None):
        """Helper to run a prompt and display results"""
        print("\n" + "=" * 70)
        print(title)
        print("=" * 70)

        if system:
            print(f"\n[SYSTEM]: {system}")
        if user_prompt:
            print(f"\n[USER]: {user_prompt}")

        response = self.client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=2048,
            system=system if system else "You are a helpful AI assistant.",
            messages=[{"role": "user", "content": user_prompt}]
        )

        print(f"\n[ASSISTANT]: {response.content[0].text}")
        print(f"\n[TOKENS]: {response.usage.input_tokens} in, {response.usage.output_tokens} out")
        return response.content[0].text


def example_1_clear_instructions():
    """Example 1: Be Clear and Specific"""
    examples = PromptExamples()

    # Bad: Vague prompt
    examples.run_prompt(
        "BAD: Vague Prompt",
        user_prompt="Tell me about Python"
    )

    # Good: Specific prompt
    examples.run_prompt(
        "GOOD: Clear and Specific Prompt",
        user_prompt="""Explain Python list comprehensions in the following format:
1. What they are (2-3 sentences)
2. Basic syntax with an example
3. When to use them vs. regular loops
4. One advanced example with filtering"""
    )


def example_2_provide_context():
    """Example 2: Provide Sufficient Context"""
    examples = PromptExamples()

    # Bad: No context
    examples.run_prompt(
        "BAD: No Context",
        user_prompt="Should I use microservices?"
    )

    # Good: Rich context
    examples.run_prompt(
        "GOOD: Rich Context",
        user_prompt="""I'm building a food delivery app with the following characteristics:
- Team of 3 developers
- MVP launching in 3 months
- Expected: 1000 users in first 6 months
- Simple features: ordering, payments, delivery tracking
- Limited budget

Should I use a microservices architecture? Explain your reasoning."""
    )


def example_3_few_shot_learning():
    """Example 3: Few-Shot Learning"""
    examples = PromptExamples()

    # Zero-shot (no examples)
    examples.run_prompt(
        "ZERO-SHOT: No Examples",
        user_prompt="Classify the sentiment: 'The movie was okay, nothing special.'"
    )

    # Few-shot (with examples)
    examples.run_prompt(
        "FEW-SHOT: With Examples",
        user_prompt="""Classify the sentiment of movie reviews as positive, negative, or neutral.

Examples:
Review: "This movie was absolutely amazing! Best film of the year."
Sentiment: positive

Review: "Terrible waste of time. I want my money back."
Sentiment: negative

Review: "It was fine. Nothing memorable but not bad either."
Sentiment: neutral

Now classify this review:
Review: "The movie was okay, nothing special."
Sentiment:"""
    )


def example_4_chain_of_thought():
    """Example 4: Chain of Thought Prompting"""
    examples = PromptExamples()

    # Without CoT
    examples.run_prompt(
        "WITHOUT Chain of Thought",
        user_prompt="""Roger has 5 tennis balls. He buys 2 more cans of tennis balls.
Each can has 3 tennis balls. How many tennis balls does he have now?"""
    )

    # With CoT
    examples.run_prompt(
        "WITH Chain of Thought",
        user_prompt="""Roger has 5 tennis balls. He buys 2 more cans of tennis balls.
Each can has 3 tennis balls. How many tennis balls does he have now?

Let's think step by step:"""
    )


def example_5_role_prompting():
    """Example 5: Role Prompting"""
    examples = PromptExamples()

    # Generic assistant
    examples.run_prompt(
        "GENERIC: No Role",
        user_prompt="How do I improve my code quality?"
    )

    # Expert role
    examples.run_prompt(
        "EXPERT ROLE: Senior Software Architect",
        system="""You are a senior software architect with 15 years of experience at companies like Google and Amazon.
You specialize in writing clean, maintainable, and scalable code. You provide practical,
actionable advice based on industry best practices.""",
        user_prompt="How do I improve my code quality?"
    )


def example_6_structured_output():
    """Example 6: Request Structured Output"""
    examples = PromptExamples()

    # Unstructured
    examples.run_prompt(
        "UNSTRUCTURED OUTPUT",
        user_prompt="Analyze the pros and cons of using TypeScript vs JavaScript"
    )

    # Structured
    examples.run_prompt(
        "STRUCTURED OUTPUT",
        user_prompt="""Analyze TypeScript vs JavaScript and provide output in this exact format:

## TypeScript
### Pros
- [point 1]
- [point 2]
- [point 3]

### Cons
- [point 1]
- [point 2]
- [point 3]

## JavaScript
### Pros
- [point 1]
- [point 2]
- [point 3]

### Cons
- [point 1]
- [point 2]
- [point 3]

## Recommendation
[When to use TypeScript vs JavaScript - 2-3 sentences]"""
    )


def example_7_constraints_and_guidelines():
    """Example 7: Set Clear Constraints"""
    examples = PromptExamples()

    examples.run_prompt(
        "WITH CONSTRAINTS",
        user_prompt="""Explain neural networks to a 10-year-old.

Requirements:
- Use simple language (5th grade reading level)
- Include 1-2 real-world analogies
- Maximum 150 words
- No technical jargon
- Make it fun and engaging"""
    )


def example_8_prompt_chaining():
    """Example 8: Prompt Chaining for Complex Tasks"""
    examples = PromptExamples()
    client = examples.client

    # Step 1: Brainstorm
    print("\n" + "=" * 70)
    print("STEP 1: Brainstorm Ideas")
    print("=" * 70)

    response1 = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": "Brainstorm 5 unique mobile app ideas for busy professionals. Just list the ideas, no details yet."
        }]
    )
    ideas = response1.content[0].text
    print(ideas)

    # Step 2: Analyze best idea
    print("\n" + "=" * 70)
    print("STEP 2: Analyze Best Idea")
    print("=" * 70)

    response2 = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        messages=[
            {"role": "user", "content": "Brainstorm 5 unique mobile app ideas for busy professionals. Just list the ideas, no details yet."},
            {"role": "assistant", "content": ideas},
            {"role": "user", "content": "Pick the most promising idea and explain why it would succeed. Include target audience and key features."}
        ]
    )
    print(response2.content[0].text)


def example_9_task_decomposition():
    """Example 9: Break Down Complex Tasks"""
    examples = PromptExamples()

    # Without decomposition
    examples.run_prompt(
        "WITHOUT Task Decomposition",
        user_prompt="Create a marketing strategy for a new AI-powered writing tool."
    )

    # With decomposition
    examples.run_prompt(
        "WITH Task Decomposition",
        user_prompt="""Create a marketing strategy for a new AI-powered writing tool.
Address each section separately:

1. TARGET AUDIENCE
   - Who is the primary audience?
   - What are their pain points?

2. UNIQUE VALUE PROPOSITION
   - What makes this tool different?
   - Key benefits in one sentence

3. MARKETING CHANNELS
   - List 3-5 most effective channels
   - Brief reasoning for each

4. CONTENT STRATEGY
   - Types of content to create
   - Frequency and topics

5. SUCCESS METRICS
   - How to measure success
   - Key KPIs to track"""
    )


def example_10_negative_prompting():
    """Example 10: Use Negative Instructions"""
    examples = PromptExamples()

    examples.run_prompt(
        "WITH NEGATIVE INSTRUCTIONS",
        user_prompt="""Explain how REST APIs work.

Instructions:
- DO NOT use technical jargon without explaining it first
- DO NOT assume the reader knows HTTP methods
- DO NOT write more than 200 words
- DO use simple analogies
- DO include a practical example"""
    )


# Advanced patterns
def advanced_pattern_1_self_consistency():
    """Advanced: Self-Consistency Pattern"""
    print("\n" + "=" * 70)
    print("ADVANCED PATTERN: Self-Consistency")
    print("Generate multiple reasoning paths and pick the most consistent answer")
    print("=" * 70)

    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    problem = """A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball.
How much does the ball cost?"""

    # Generate 3 different reasoning paths
    for i in range(3):
        print(f"\n--- Reasoning Path {i + 1} ---")
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=512,
            temperature=0.7,  # Higher temperature for diversity
            messages=[{
                "role": "user",
                "content": f"{problem}\n\nLet's approach this step by step:"
            }]
        )
        print(response.content[0].text)


def advanced_pattern_2_meta_prompting():
    """Advanced: Meta-Prompting"""
    examples = PromptExamples()

    examples.run_prompt(
        "META-PROMPTING: Generate Better Prompts",
        user_prompt="""I want to use an LLM to help me write better Python code.

Generate 3 different system prompts I could use, each with a different approach:
1. One focused on code quality and best practices
2. One focused on performance optimization
3. One focused on readability and maintainability

For each prompt, explain when to use it."""
    )


# Exercises
def exercise_prompts():
    """Exercises for practicing prompt engineering"""
    print("\n" + "=" * 70)
    print("EXERCISES: Practice Prompt Engineering")
    print("=" * 70)

    exercises = [
        {
            "title": "Exercise 1: Improve This Prompt",
            "bad_prompt": "Tell me about databases",
            "task": "Rewrite this vague prompt to be specific, provide context, and request structured output"
        },
        {
            "title": "Exercise 2: Few-Shot Classification",
            "task": "Create a few-shot prompt to classify programming questions by difficulty (beginner, intermediate, advanced)"
        },
        {
            "title": "Exercise 3: Chain of Thought",
            "task": "Write a CoT prompt to solve this: 'If a train travels 120 km in 2 hours, and another train travels 180 km in 3 hours, which train is faster and by how much?'"
        },
        {
            "title": "Exercise 4: Role-Based Expert",
            "task": "Create a system prompt for an AI that acts as a senior data scientist reviewing code"
        },
        {
            "title": "Exercise 5: Complex Task Decomposition",
            "task": "Break down 'Launch a SaaS product' into a detailed step-by-step prompt"
        }
    ]

    for i, exercise in enumerate(exercises, 1):
        print(f"\n{exercise['title']}")
        print("-" * 70)
        if 'bad_prompt' in exercise:
            print(f"Bad Prompt: {exercise['bad_prompt']}")
        print(f"Task: {exercise['task']}")
        print()


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("MODULE 3.3: PROMPT ENGINEERING FUNDAMENTALS")
    print("Master the art of crafting effective prompts")
    print("=" * 70)

    # Check API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("\n⚠️  Please set ANTHROPIC_API_KEY in your .env file")
        exit(1)

    # Run all examples
    try:
        print("\n🎯 BASIC PATTERNS")
        example_1_clear_instructions()
        example_2_provide_context()
        example_3_few_shot_learning()
        example_4_chain_of_thought()
        example_5_role_prompting()
        example_6_structured_output()
        example_7_constraints_and_guidelines()
        example_8_prompt_chaining()
        example_9_task_decomposition()
        example_10_negative_prompting()

        print("\n\n🚀 ADVANCED PATTERNS")
        advanced_pattern_1_self_consistency()
        advanced_pattern_2_meta_prompting()

        print("\n\n📝 NOW IT'S YOUR TURN")
        exercise_prompts()

    except Exception as e:
        print(f"\n❌ Error: {e}")

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
1. Be clear and specific in your instructions
2. Provide sufficient context for the task
3. Use few-shot examples for classification/extraction tasks
4. Request step-by-step reasoning for complex problems
5. Set clear constraints and output format
6. Use role prompting for expert advice
7. Break complex tasks into smaller steps
8. Use negative instructions to avoid unwanted outputs
9. Chain prompts for multi-step tasks
10. Experiment and iterate on your prompts
    """)

    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("1. Complete the exercises above")
    print("2. Experiment with different prompting techniques")
    print("3. Try combining multiple patterns")
    print("4. Build a prompt template library")
    print("5. Move on to Module 4: RAG Systems")

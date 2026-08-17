"""
Module 5: Simple AI Agent with Tool Use (AWS Bedrock Version)
Build your first AI agent that can use tools to accomplish tasks
Using Claude through AWS Bedrock
"""

import os
import json
from dotenv import load_dotenv
from anthropic import AnthropicBedrock

load_dotenv()


# Define tools that the agent can use
TOOLS = [
    {
        "name": "calculator",
        "description": "Performs basic arithmetic operations. Use this when you need to calculate numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide"],
                    "description": "The arithmetic operation to perform"
                },
                "a": {
                    "type": "number",
                    "description": "The first number"
                },
                "b": {
                    "type": "number",
                    "description": "The second number"
                }
            },
            "required": ["operation", "a", "b"]
        }
    },
    {
        "name": "get_weather",
        "description": "Gets the current weather for a given city. Use this when asked about weather conditions.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The city name"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit",
                    "default": "celsius"
                }
            },
            "required": ["city"]
        }
    },
    {
        "name": "search_database",
        "description": "Searches a product database. Use this to find information about products.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                },
                "category": {
                    "type": "string",
                    "enum": ["electronics", "clothing", "books", "all"],
                    "description": "Product category to search in",
                    "default": "all"
                }
            },
            "required": ["query"]
        }
    }
]


# Tool implementations
def calculator(operation, a, b):
    """Execute calculator operations"""
    operations = {
        "add": a + b,
        "subtract": a - b,
        "multiply": a * b,
        "divide": a / b if b != 0 else "Error: Division by zero"
    }
    result = operations[operation]
    return {"result": result}


def get_weather(city, unit="celsius"):
    """Simulate getting weather (in real app, would call weather API)"""
    # Simulated weather data
    weather_data = {
        "New York": {"temp_c": 22, "temp_f": 72, "condition": "Sunny"},
        "London": {"temp_c": 15, "temp_f": 59, "condition": "Cloudy"},
        "Tokyo": {"temp_c": 26, "temp_f": 79, "condition": "Partly cloudy"},
        "Paris": {"temp_c": 18, "temp_f": 64, "condition": "Rainy"},
        "Sydney": {"temp_c": 25, "temp_f": 77, "condition": "Clear"}
    }

    weather = weather_data.get(city, {"temp_c": 20, "temp_f": 68, "condition": "Unknown"})

    temp = weather[f"temp_{unit[0]}"]  # temp_c or temp_f
    return {
        "city": city,
        "temperature": temp,
        "unit": unit,
        "condition": weather["condition"]
    }


def search_database(query, category="all"):
    """Simulate searching a product database"""
    # Simulated product database
    products = [
        {"name": "Laptop Pro", "category": "electronics", "price": 1299, "stock": 15},
        {"name": "Wireless Mouse", "category": "electronics", "price": 29, "stock": 50},
        {"name": "Blue Jeans", "category": "clothing", "price": 59, "stock": 30},
        {"name": "T-Shirt", "category": "clothing", "price": 19, "stock": 100},
        {"name": "Python Programming", "category": "books", "price": 45, "stock": 25},
        {"name": "AI Fundamentals", "category": "books", "price": 55, "stock": 20},
    ]

    # Filter by category
    if category != "all":
        products = [p for p in products if p["category"] == category]

    # Search by query
    query_lower = query.lower()
    results = [p for p in products if query_lower in p["name"].lower()]

    return {"results": results, "count": len(results)}


# Tool execution dispatcher
def execute_tool(tool_name, tool_input):
    """Execute the requested tool"""
    tools_map = {
        "calculator": calculator,
        "get_weather": get_weather,
        "search_database": search_database
    }

    if tool_name in tools_map:
        return tools_map[tool_name](**tool_input)
    else:
        return {"error": f"Unknown tool: {tool_name}"}


class SimpleAgent:
    """
    A simple AI agent that can use tools to accomplish tasks.
    Demonstrates the ReAct (Reasoning + Acting) pattern.
    Uses AWS Bedrock to access Claude.
    """

    def __init__(self, max_iterations=5):
        """
        Initialize the agent with AWS Bedrock.

        Args:
            max_iterations: Maximum number of reasoning loops
        """
        self.client = AnthropicBedrock(
            aws_access_key=os.environ.get("AWS_ACCESS_KEY_ID"),
            aws_secret_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
            aws_region=os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        )
        self.max_iterations = max_iterations
        self.conversation_history = []

    def run(self, user_message, verbose=True):
        """
        Run the agent to accomplish a task.

        Args:
            user_message: The user's request
            verbose: Whether to print detailed logs

        Returns:
            Final response from the agent
        """
        if verbose:
            print("=" * 70)
            print("🤖 AGENT STARTED (AWS Bedrock)")
            print("=" * 70)
            print(f"\n👤 User: {user_message}\n")

        # Initialize conversation
        self.conversation_history = [
            {"role": "user", "content": user_message}
        ]

        iteration = 0

        while iteration < self.max_iterations:
            iteration += 1

            if verbose:
                print(f"\n🔄 Iteration {iteration}/{self.max_iterations}")
                print("-" * 70)

            # Call Claude with tools
            response = self.client.messages.create(
                model="anthropic.claude-sonnet-4-5-20250929-v1:0",
                max_tokens=4096,
                tools=TOOLS,
                messages=self.conversation_history
            )

            if verbose:
                print(f"\n💭 Agent thinking...")

            # Check if Claude wants to use a tool
            if response.stop_reason == "tool_use":
                # Extract tool calls
                tool_uses = [block for block in response.content if block.type == "tool_use"]

                # Display thinking
                text_blocks = [block.text for block in response.content if hasattr(block, "text")]
                if text_blocks and verbose:
                    print(f"\n🧠 Reasoning: {' '.join(text_blocks)}")

                # Add assistant response to history
                self.conversation_history.append({
                    "role": "assistant",
                    "content": response.content
                })

                # Execute each tool
                tool_results = []
                for tool_use in tool_uses:
                    if verbose:
                        print(f"\n🔧 Using tool: {tool_use.name}")
                        print(f"   Input: {json.dumps(tool_use.input, indent=2)}")

                    # Execute tool
                    result = execute_tool(tool_use.name, tool_use.input)

                    if verbose:
                        print(f"   Output: {json.dumps(result, indent=2)}")

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use.id,
                        "content": json.dumps(result)
                    })

                # Add tool results to history
                self.conversation_history.append({
                    "role": "user",
                    "content": tool_results
                })

            else:
                # No more tools needed, return final answer
                final_response = next(
                    (block.text for block in response.content if hasattr(block, "text")),
                    ""
                )

                if verbose:
                    print(f"\n✅ Agent finished!")
                    print("=" * 70)
                    print(f"\n🤖 Agent: {final_response}\n")

                return final_response

        return "Max iterations reached without completion."


def demo_calculator():
    """Demo: Agent using calculator tool"""
    print("\n" + "=" * 70)
    print("DEMO 1: Calculator Agent (AWS Bedrock)")
    print("=" * 70)

    agent = SimpleAgent()
    result = agent.run(
        "What is 1234 multiplied by 5678? Then add 9999 to that result."
    )


def demo_weather():
    """Demo: Agent using weather tool"""
    print("\n" + "=" * 70)
    print("DEMO 2: Weather Agent (AWS Bedrock)")
    print("=" * 70)

    agent = SimpleAgent()
    result = agent.run(
        "What's the weather like in Tokyo? Convert the temperature to Fahrenheit."
    )


def demo_product_search():
    """Demo: Agent using database search tool"""
    print("\n" + "=" * 70)
    print("DEMO 3: Product Search Agent (AWS Bedrock)")
    print("=" * 70)

    agent = SimpleAgent()
    result = agent.run(
        "I'm looking for a laptop. What do you have in stock and how much does it cost?"
    )


def demo_multi_tool():
    """Demo: Agent using multiple tools"""
    print("\n" + "=" * 70)
    print("DEMO 4: Multi-Tool Agent (AWS Bedrock)")
    print("=" * 70)

    agent = SimpleAgent()
    result = agent.run(
        """I want to buy 3 wireless mice. First, search for wireless mouse in the database.
        Then calculate the total cost for 3 of them."""
    )


def demo_complex_task():
    """Demo: Agent solving complex multi-step task"""
    print("\n" + "=" * 70)
    print("DEMO 5: Complex Multi-Step Task (AWS Bedrock)")
    print("=" * 70)

    agent = SimpleAgent()
    result = agent.run(
        """Help me plan a shopping trip. I have a budget of $150.
        I want to buy:
        1. A book about Python
        2. A wireless mouse
        3. As many t-shirts as I can afford with the remaining money

        Search for each item, calculate if I can afford everything, and tell me how many t-shirts I can buy."""
    )


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("MODULE 5: SIMPLE AI AGENT WITH TOOL USE")
    print("AWS Bedrock Version")
    print("=" * 70)

    # Check AWS credentials
    if not os.environ.get("AWS_ACCESS_KEY_ID"):
        print("\n⚠️  Warning: AWS_ACCESS_KEY_ID not found")
        print("Please set AWS credentials in your .env file")
        print("\nRequired environment variables:")
        print("  AWS_ACCESS_KEY_ID=your_key")
        print("  AWS_SECRET_ACCESS_KEY=your_secret")
        print("  AWS_DEFAULT_REGION=us-east-1")
        print("\nSee AWS_BEDROCK_SETUP.md for detailed instructions")
        exit(1)

    try:
        # Run demos
        demo_calculator()
        input("\nPress Enter to continue...")

        demo_weather()
        input("\nPress Enter to continue...")

        demo_product_search()
        input("\nPress Enter to continue...")

        demo_multi_tool()
        input("\nPress Enter to continue...")

        demo_complex_task()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nCommon issues:")
        print("- Invalid AWS credentials")
        print("- Bedrock model access not enabled")
        print("- Insufficient IAM permissions")
        print("- Network connectivity")
        print("\nSee AWS_BEDROCK_SETUP.md for troubleshooting")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 70)
    print("KEY CONCEPTS")
    print("=" * 70)
    print("""
1. AI Agents = LLM + Tools + Loop
2. AWS Bedrock provides enterprise-grade Claude access
3. Tools extend agent capabilities beyond text
4. ReAct pattern: Reasoning → Action → Observation
5. Agents can chain multiple tools together
6. Works the same as Anthropic API with different client
    """)

    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("""
1. Try modifying the tools
2. Add your own custom tools
3. Build a real-world agent
4. Explore multi-agent systems
5. Deploy on AWS Lambda with Bedrock
    """)

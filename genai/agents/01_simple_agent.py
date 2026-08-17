"""
Module 5: Simple AI Agent with Tool Use
Build your first AI agent that can use tools to accomplish tasks
"""

import os
import json
from dotenv import load_dotenv
from anthropic import Anthropic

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
    """

    def __init__(self, max_iterations=5):
        """
        Initialize the agent.

        Args:
            max_iterations: Maximum number of reasoning loops
        """
        self.client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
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
            print("🤖 AGENT STARTED")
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
                model="claude-sonnet-4-5",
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
    print("DEMO 1: Calculator Agent")
    print("=" * 70)

    agent = SimpleAgent()
    result = agent.run(
        "What is 1234 multiplied by 5678? Then add 9999 to that result."
    )


def demo_weather():
    """Demo: Agent using weather tool"""
    print("\n" + "=" * 70)
    print("DEMO 2: Weather Agent")
    print("=" * 70)

    agent = SimpleAgent()
    result = agent.run(
        "What's the weather like in Tokyo? Convert the temperature to Fahrenheit."
    )


def demo_product_search():
    """Demo: Agent using database search tool"""
    print("\n" + "=" * 70)
    print("DEMO 3: Product Search Agent")
    print("=" * 70)

    agent = SimpleAgent()
    result = agent.run(
        "I'm looking for a laptop. What do you have in stock and how much does it cost?"
    )


def demo_multi_tool():
    """Demo: Agent using multiple tools"""
    print("\n" + "=" * 70)
    print("DEMO 4: Multi-Tool Agent")
    print("=" * 70)

    agent = SimpleAgent()
    result = agent.run(
        """I want to buy 3 wireless mice. First, search for wireless mouse in the database.
        Then calculate the total cost for 3 of them."""
    )


def demo_complex_task():
    """Demo: Agent solving complex multi-step task"""
    print("\n" + "=" * 70)
    print("DEMO 5: Complex Multi-Step Task")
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


def exercise_build_your_tool():
    """Exercise: Add your own tool"""
    print("\n" + "=" * 70)
    print("EXERCISE: Build Your Own Tool")
    print("=" * 70)

    print("""
Task: Add a new tool to the agent!

Ideas:
1. get_stock_price: Get stock price for a company (simulated data)
2. convert_currency: Convert between currencies
3. get_random_fact: Return a random fact about a topic
4. word_count: Count words in a text
5. translate_text: Simple translation (simulated)

Steps:
1. Add tool definition to TOOLS list
2. Implement the tool function
3. Add to execute_tool dispatcher
4. Test with the agent

Example tool definition:
{
    "name": "your_tool_name",
    "description": "What your tool does",
    "input_schema": {
        "type": "object",
        "properties": {
            "param1": {
                "type": "string",
                "description": "Description of param1"
            }
        },
        "required": ["param1"]
    }
}

Example implementation:
def your_tool_name(param1):
    # Your implementation
    return {"result": "your result"}
    """)


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("MODULE 5: SIMPLE AI AGENT WITH TOOL USE")
    print("Learn to build agents that can use tools")
    print("=" * 70)

    # Check API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("\n⚠️  Please set ANTHROPIC_API_KEY in your .env file")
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

        # Exercise
        exercise_build_your_tool()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 70)
    print("KEY CONCEPTS")
    print("=" * 70)
    print("""
1. AI Agents = LLM + Tools + Loop
2. Tools extend agent capabilities beyond text
3. Tool definitions use JSON Schema
4. ReAct pattern: Reasoning → Action → Observation
5. Agents can chain multiple tools together
6. max_iterations prevents infinite loops
7. Tool results feed back into the agent's reasoning
    """)

    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("""
1. Complete the exercise above
2. Add error handling to tools
3. Implement tool validation
4. Add agent memory (conversation history)
5. Build a real-world agent (e.g., customer support)
6. Move on to: 02_agent_with_memory.py
7. Explore: Multi-agent systems
    """)

    print("\n" + "=" * 70)
    print("REAL-WORLD APPLICATIONS")
    print("=" * 70)
    print("""
- Customer support bots with access to databases
- Personal assistants that can schedule, email, search
- Code assistants that can run tests, search docs
- Research assistants that can search papers, summarize
- Data analysis agents that can query databases, visualize
    """)

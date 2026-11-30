
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


# 1. Define the state schema
class EmployeeState(TypedDict):
    name: str
    department: str
    experience: int
    message: str


# 2. Create the first node
def employee_details(state: EmployeeState):

    print("Executing employee_details node")

    name = state["name"]
    department = state["department"]

    return {
        "message": f"Employee {name} belongs to {department} department."
    }


# 3. Create the second node
def generate_message(state: EmployeeState):

    print("Executing generate_message node")

    name = state["name"]
    experience = state["experience"]

    message = (
        f"Welcome {name}! "
        f"You have {experience} years of experience."
    )

    return {
        "message": message
    }


# 4. Initialize graph
builder = StateGraph(EmployeeState)


# 5. Register nodes
builder.add_node("employee_details", employee_details)
builder.add_node("generate_message", generate_message)


# 6. Define edges
builder.add_edge(START, "employee_details")
builder.add_edge("employee_details", "generate_message")
builder.add_edge("generate_message", END)


# 7. Compile graph
graph = builder.compile()


# 8. Execute graph
initial_state = {
    "name": "Tausif",
    "department": "AI/ML",
    "experience": 4.5,
    "message": ""
}

result = graph.invoke(initial_state)

print("\nFinal Result:")
print(result)

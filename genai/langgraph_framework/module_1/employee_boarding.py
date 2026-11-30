from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict


class EmployeeState(TypedDict):
    name : str
    department : str
    salary :  int
    validation_status : str
    message :  str


def validate_employee(state:EmployeeState):
    salary = state["salary"]
    name = state["name"]

    if salary <= 0:
        return {
            "validation_status": "invalid"
        }

    return {
        "validation_status": "valid"
    }


def generate_employee_message(state: EmployeeState):

    name = state["name"]
    department = state["department"]
    status = state["validation_status"]

    if status == "valid":
        message = (
            f"Welcome {name}! "
            f"You are onboarded in {department} department."
        )
    else:
        message = (
            f"Employee {name} onboarding failed. "
            f"Invalid salary."
        )

    return {
        "message": message
    }

builder = StateGraph(EmployeeState)

builder.add_node("validate_employee",validate_employee)
builder.add_node("generate_employee_message",generate_employee_message)

builder.add_edge(START,"validate_employee")
builder.add_edge("validate_employee","generate_employee_message")
builder.add_edge("generate_employee_message",END)


graph = builder.compile()

initial_state = {
    "name": "Tausif",
    "department": "AI/ML",
    "salary": 0,
    "message": "Employee Onboarding"
}

result = graph.invoke(initial_state)


print("\nFinal Result:")
print(result)


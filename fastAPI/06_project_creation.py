
from pathlib import Path

# Define project structure
project_structure = {
    "employee_management": {
        "main.py": "",
        "database": {
            "__init__.py": "",
            "connection.py": ""
        },
        "models": {
            "__init__.py": "",
            "employee.py": ""
        },
        "schemas": {
            "__init__.py": "",
            "employee.py": ""
        },
        "routers": {
            "__init__.py": "",
            "employees.py": ""
        }
    }
}


def create_structure(base_path, structure):
    for name, content in structure.items():

        path = base_path / name

        if isinstance(content, dict):
            # Create directory
            path.mkdir(parents=True, exist_ok=True)

            # Recursively create nested directories/files
            create_structure(path, content)

        else:
            # Create file if it doesn't exist
            path.touch(exist_ok=True)


# Execute
create_structure(Path("."), project_structure)

print("Employee Management project structure created successfully!")

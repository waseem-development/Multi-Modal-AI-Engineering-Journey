from langchain.tools import tool

@tool # Decorator 
def get_greeting(name: str) -> str:
    """
        Generate a greeting message for a user
    """
    return f"Hello {name}, Welcome to the AI World"

result = get_greeting.invoke({
    "name": "Waseem"
})

print(get_greeting.name)
print(get_greeting.description)
print(get_greeting.args)

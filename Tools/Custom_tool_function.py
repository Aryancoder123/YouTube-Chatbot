from langchain_core.tools import tool

@tool
def multiply(a:int,b:int)->int:
    """Multiply Two Integers"""
    return a*b

print(multiply.invoke({"a":5, "b":5}))
print(multiply.name)
print(multiply.description)
print(multiply.args)
print(multiply.args_schema.model_json_schema())
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field

class MultiplyInput(BaseModel):
    a: int = Field(required=True, description="First input to multiply")
    b: int = Field(required=True,description="Second input to multiply")

def multiply(a:int,b:int)->int:
    return a*b

multiply_tool = StructuredTool.from_function(
    func=multiply,
    name="Multiply",
    description="Multiply two numbers",
    args_schema=MultiplyInput
)

print(multiply_tool.invoke({"a":5,"b":3}))
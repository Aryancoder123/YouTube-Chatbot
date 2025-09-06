from langchain_core.tools import tool

@tool
def multiply(a:int,b:int)->int:
    """Multiply Two Integers"""
    return a*b

@tool 
def add(a:int,b:int) -> int:
    """Add Two Integers"""
    return a + b

class MathToolkit:
    def get_tools(self):
        return [multiply,add]
    
toolkit = MathToolkit()
tools = toolkit.get_tools()

for tool in tools:
    print(tool.name,"=>", tool.description)
    

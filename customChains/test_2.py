import random
from abc import ABC, abstractmethod

class Runnable(ABC):
    @abstractmethod
    def invoke(input_data):
        pass


class CustomLLm(Runnable):
    def __init__(self):
        print("LLM Created!")
    
    def invoke(self,prompt):
        responses = [
            "Indians are the best",
            "India is a great country",
            "Indian culture is rich and diverse",
        ]

        return {"response": random.choice(responses)}

    def predict(self,prompt):
        responses = [
            "Indians are the best",
            "India is a great country",
            "Indian culture is rich and diverse",
        ]

        return {"response": random.choice(responses)}
    
class customPrompttemplate(Runnable):
    def __init__(self,template, input_variables):
        self.template = template
        self.input_variables = input_variables

    def invoke(self,input_data):
        return self.template.format(**input_data)

    def format(self,input_dict):
        return self.template.format(**input_dict)
    
class customStrOutputParser(Runnable):
    def __init__(self):
        pass
    def invoke(self,output):
        return output["response"]
    
class RunnableConnector(Runnable):
    def __init__(self, runnables):
        self.runnables_list = runnables

    def invoke(self,input_data):
        for runnable in self.runnables_list:
            input_data = runnable.invoke(input_data)

        return input_data

llm = CustomLLm()

template = customPrompttemplate(
    template="What do you think about {input}?",
    input_variables=["input"]
)

parser = customStrOutputParser()

chain = RunnableConnector([template,llm,parser])
print(chain.invoke({"input":"India"}))




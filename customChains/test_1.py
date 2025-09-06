import random

class CustomLLm:
    def __init__(self):
        print("LLM Created!")

    def predict(self,prompt):
        responses = [
            "Indians are the best",
            "India is a great country",
            "Indian culture is rich and diverse",
        ]

        return {"response": random.choice(responses)}
    
class customPrompttemplate:
    def __init__(self,template, input_variables):
        self.template = template
        self.input_variables = input_variables

    def format(self,input_dict):
        return self.template.format(**input_dict)
    
class customLLMCHain:
    def __init__(self,llm,prompt):
        self.llm = llm
        self.prompt = prompt

    def run(self,input_dict):
        prompt = self.prompt.format(input_dict)
        result = self.llm.predict(prompt)
        return result["response"]
    
    
llm = CustomLLm()

template = customPrompttemplate(
    template="what do you think about {topic} in {length}?",
    input_variables=["topic", "length"]
)

# prompt = template.format({"topic":"india", "length":"short"})

chain = customLLMCHain(llm, template)

result = chain.run({"topic":"india", "length":"short"})

print(result)

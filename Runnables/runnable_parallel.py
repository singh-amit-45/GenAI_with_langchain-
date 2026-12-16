
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv

load_dotenv()

# Create Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

parser = StrOutputParser()

# Prompt 1
prompt1 = PromptTemplate(
    template="Explain {topic} in simple language.",
    input_variables=["topic"]
)

# Prompt 2
prompt2 = PromptTemplate(
    template="Give 5 advantages of {topic}.",
    input_variables=["topic"]
)

# Prompt 3
prompt3 = PromptTemplate(
    template="Give 5 disadvantages of {topic}.",
    input_variables=["topic"]
)

# Create individual chains
chain1 = prompt1 | model | parser
chain2 = prompt2 | model | parser
chain3 = prompt3 | model | parser

# RunnableParallel
parallel_chain = RunnableParallel(
    {
        "Explanation": chain1,
        "Advantages": chain2,
        "Disadvantages": chain3
    }
)

# Execute all chains
result = parallel_chain.invoke(
    {"topic": "Artificial Intelligence"}
)

print(result)

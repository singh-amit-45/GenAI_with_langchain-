
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

# Create Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

parser = StrOutputParser()

# Create prompt
prompt = PromptTemplate(
    template="Explain {topic} in simple language.",
    input_variables=["topic"]
)

# Create chain
chain = (
    RunnablePassthrough()
    | prompt
    | model
    | parser
)

# Execute chain
result = chain.invoke(
    {"topic": "Generative AI"}
)

print(result)


from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# 1. Create model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# 2. Create prompt
prompt = PromptTemplate(
    template="Explain {topic} in simple language.",
    input_variables=["topic"]
)

# 3. Create output parser
parser = StrOutputParser()

# 4. Create LCEL chain
chain = prompt | model | parser

# 5. Execute chain
result = chain.invoke({
    "topic": "Generative AI"
})

print(result)

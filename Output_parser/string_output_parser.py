
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# Initialize Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# Initialize output parser
parser = StrOutputParser()

# Create chain
chain = model | parser

# Invoke chain
result = chain.invoke(
    "What is Generative AI? Write in 5 lines"
)

print(result)
print(type(result))


# Import ChatGoogleGenerativeAI to connect Google Gemini models with LangChain
from langchain_google_genai import ChatGoogleGenerativeAI

# Import load_dotenv to load environment variables from the .env file
from dotenv import load_dotenv

# Load environment variables from the .env file
# This loads your Google Gemini API key
load_dotenv()

# Create a Gemini chat model using LangChain
model = ChatGoogleGenerativeAI(
    # Specify the Gemini model you want to use
    model="gemini-1.5-pro"
)

# Send a question to the Gemini model using invoke()
# The model processes the question and generates an answer
result = model.invoke("What is the capital of India?")

# Print the text content of the model's response
print(result.content)

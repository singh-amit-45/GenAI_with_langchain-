# Import ChatOpenAI to connect LangChain with OpenAI models
from langchain_openai import ChatOpenAI

# Import load_dotenv to load environment variables from the .env file
from dotenv import load_dotenv

# Load environment variables, including OPENAI_API_KEY
load_dotenv()

# Create an OpenAI chat model
model = ChatOpenAI(
    model='gpt-4',                 # Specify which OpenAI model to use
    temperature=1.5,              # Controls randomness in the generated response
    max_completion_tokens=10      # Limits the maximum number of output tokens
)

# Send a prompt to the model and get its response
result = model.invoke("Write a 5 line poem on cricket")

# Print the generated text from the response
print(result.content)
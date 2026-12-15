# Import ChatAnthropic to connect LangChain with Claude models
from langchain_anthropic import ChatAnthropic

# Import load_dotenv to load environment variables from the .env file
from dotenv import load_dotenv

# Load API key and other environment variables from .env
load_dotenv()

# Create a Claude chat model
model = ChatAnthropic(
    model='claude-3-5-sonnet-20241022'
)

# Send a question to Claude and get its response
result = model.invoke('What is the capital of India')

# Print only the text of the response
print(result.content)
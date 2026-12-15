
# Import ChatHuggingFace to use Hugging Face models in chat format
# Import HuggingFaceEndpoint to connect to a model hosted on Hugging Face
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# Import load_dotenv to load environment variables from the .env file
from dotenv import load_dotenv

# Load environment variables from the .env file
# This can load your Hugging Face API token
load_dotenv()

# Create a connection to a Hugging Face hosted model
llm = HuggingFaceEndpoint(
    # Specify the model repository available on Hugging Face
    repo_id="Qwen/Qwen2.5-7B-Instruct",

    # Specify the task the model is designed to perform
    task="text-generation"
)

# Convert the Hugging Face LLM endpoint into a chat model
# This allows us to interact with the model using chat messages
model = ChatHuggingFace(llm=llm)

# Send a question to the model using invoke()
# The model processes the question and generates a response
result = model.invoke("What is the capital of India?")

# Print only the text content of the generated response
print(result.content)


from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# Define JSON schema
json_schema = {
    "title": "Student",
    "description": "Information about a student",
    "type": "object",
    "properties": {
        "name": {
            "type": "string"
        },
        "age": {
            "type": "integer"
        },
        "city": {
            "type": "string"
        }
    },
    "required": ["name", "age", "city"]
}

# Structured output
structured_model = model.with_structured_output(json_schema)

result = structured_model.invoke(
    "Generate details of a student named Amit, age 22, from Pune"
)

print(result)

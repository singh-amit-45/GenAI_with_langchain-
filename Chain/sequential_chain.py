from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

parser = StrOutputParser()

prompt1 = ChatPromptTemplate.from_template(
    "Explain {topic} in simple language"
)

prompt2 = ChatPromptTemplate.from_template(
    "Create a LinkedIn post using this information: {content}"
)

chain1 = prompt1 | model | parser

chain2 = prompt2 | model | parser

main_chain = (
    {"content": chain1}
    | prompt2
    | model
    | parser
)

result = main_chain.invoke({
    "topic": "Artificial Intelligence"
})

print(result)

main_chain.get_graph().print_ascii()
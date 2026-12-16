from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()



model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)


prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple language"
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({
    "topic": "Machine Learning"
})

print(result)

chain.get_graph().print_ascii()
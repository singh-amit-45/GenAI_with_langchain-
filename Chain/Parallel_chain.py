from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

parser = StrOutputParser()

prompt1 = ChatPromptTemplate.from_template(
    "Summarize a  Cricket World Cup match: {match}"
)


prompt2 = ChatPromptTemplate.from_template(
    "Analyze the sentiment of this Cricket World Cup match: {match}"
)

prompt3 = ChatPromptTemplate.from_template(
    "Identify the main characters in this Cricket World Cup match: {match}"
)

parallel_chain = RunnableParallel(
    summary=prompt1 | model | parser,
    sentiment=prompt2 | model | parser,
    characters=prompt3 | model | parser
)

result = parallel_chain.invoke({
    "match": "India vs Australia"
})

print(result)
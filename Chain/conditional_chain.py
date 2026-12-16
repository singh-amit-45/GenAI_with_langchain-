from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda, chain
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

parser = StrOutputParser()

python_prompt = ChatPromptTemplate.from_template(
    "Explain this Python question: {question}"
)

sql_prompt = ChatPromptTemplate.from_template(
    "Explain this SQL question: {question}"
)

python_chain = python_prompt | model | parser
sql_chain = sql_prompt | model | parser

branch = RunnableBranch(
    (
        lambda x: "python" in x["question"].lower(),
        python_chain
    ),
    (
        lambda x: "sql" in x["question"].lower(),
        sql_chain
    ),
    RunnableLambda(
        lambda x: "Please ask a Python or SQL question."
    )
)

result = branch.invoke({
    "question": "What is a Python list?"
})

print(result)

branch.get_graph().print_ascii()
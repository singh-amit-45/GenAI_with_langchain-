
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

from langchain_core.runnables import (
    RunnableSequence,
    RunnableParallel,
    RunnablePassthrough,
    RunnableBranch,
    RunnableLambda
)

load_dotenv()

# 1. Create prompts
prompt1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Summarize the following text:\n{text}',
    input_variables=['text']
)

# 2. Create Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# 3. Create output parser
parser = StrOutputParser()

# 4. Report generation chain
report_gen_chain = prompt1 | model | parser

# 5. Create RunnableBranch
branch_chain = RunnableBranch(
    (
        lambda x: len(x.split()) > 300,
        RunnableLambda(lambda x: {"text": x})
        | prompt2 | model | parser
    ),
    RunnablePassthrough()
)

# 6. Create RunnableSequence
final_chain = RunnableSequence(
    report_gen_chain,
    branch_chain
)

# 7. Execute chain
result = final_chain.invoke(
    {"topic": "Russia vs Ukraine"}
)

print(result)

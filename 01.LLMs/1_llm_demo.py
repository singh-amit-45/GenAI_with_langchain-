from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

result = llm.invoke("What is the capital of India")

print(result.content)
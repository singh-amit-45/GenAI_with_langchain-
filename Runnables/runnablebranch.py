
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch
from dotenv import load_dotenv

load_dotenv()

# Create Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

parser = StrOutputParser()

# Create prompts
positive_prompt = PromptTemplate(
    template="Write a friendly response to this positive review: {review}",
    input_variables=["review"]
)

negative_prompt = PromptTemplate(
    template="Write a polite response to this negative review: {review}",
    input_variables=["review"]
)

neutral_prompt = PromptTemplate(
    template="Write a professional response to this review: {review}",
    input_variables=["review"]
)

# Create individual chains
positive_chain = positive_prompt | model | parser
negative_chain = negative_prompt | model | parser
neutral_chain = neutral_prompt | model | parser

# Create RunnableBranch
branch_chain = RunnableBranch(
    (
        lambda x: "good" in x["review"].lower(),
        positive_chain
    ),
    (
        lambda x: "bad" in x["review"].lower(),
        negative_chain
    ),
    neutral_chain
)

# Execute chain
result = branch_chain.invoke({
    "review": "This product is very good and useful."
})

print(result)


from dotenv import load_dotenv
from typing import Optional, Literal
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Initialize Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# Schema
class Review(BaseModel):

    key_themes: list[str] = Field(
        description="Write down all key themes discussed in the review"
    )

    summary: str = Field(
        description="A brief summary of the review"
    )

    sentiment: Literal["pos", "neg", "neutral"] = Field(
        description="Return sentiment as positive, negative or neutral"
    )

    pros: Optional[list[str]] = Field(
        default=None,
        description="Write down all the pros inside a list"
    )

    cons: Optional[list[str]] = Field(
        default=None,
        description="Write down all the cons inside a list"
    )

    name: Optional[str] = Field(
        default=None,
        description="Write the name of the reviewer"
    )


# Structured output
structured_model = model.with_structured_output(Review)

# Invoke model
result = structured_model.invoke("""
I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say,
it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes
everything lightning fast.

The 5000mAh battery easily lasts a full day.
The 200MP camera is excellent, especially in low light.

However, the weight and size make it uncomfortable for one-handed use.
The $1,300 price tag is also expensive.

Pros:
Powerful processor, stunning camera, long battery life.

Cons:
Heavy phone and expensive price.

Review by Amit Singh
""")

print(result)

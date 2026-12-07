import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
key = os.getenv('GEMINI_API_KEY')

model = ChatGoogleGenerativeAI(
    model='gemini-3.5-flash-lite',
    google_api_key=key  
)
prompt = ChatPromptTemplate.from_messages([
    ('system', "You're an AI tutor. "
    "Explain concepts clearly, adapt explanations to the student's knowledge level and use examples where helpful"),
    ('human', 'Explain {topic} at a {level} level.')
])


chain = prompt | model | StrOutputParser()
topic = input('What is the topic you want to know about? ')
level = input('What level do you want to learn it at? ')
response = chain.stream({'topic':topic,'level':level})
for chunk in response:
    print(chunk, end='',flush=True)
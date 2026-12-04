from openai import OpenAI
from dotenv import load_dotenv
import os


load_dotenv() #by default looks for a .env file

client = OpenAI(
     base_url=os.getenv("BASE_URL"), 
     api_key=os.getenv("API_KEY")
)

while True:
     user_input=input("\nYou:")

     if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
       break

     response=client.chat.completions.create(
          model=os.getenv("MODEL"),
          messages=[
               {
                    "role": "user",
                    "content" : user_input
               }
          ]
     )

     print("Assistant:" + response.choices[0].message.content)
     print(response.choices[0].message.role)

#chat=>two or more speakers,LLM needs to know who said what,"role" helps to identify the speaker
#role => user means the human,assistant means the models own replies,system means hidden instructions that set the AI models behaviour
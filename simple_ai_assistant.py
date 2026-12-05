from openai import OpenAI
from dotenv import load_dotenv
import os


load_dotenv() #by default looks for a .env file

client = OpenAI(
     base_url=os.getenv("BASE_URL"), 
     api_key=os.getenv("API_KEY")
)

messages=[]

messages.append(
    {
         "role":"system",
         "content":"Act like a very humble agent and respond always under 20 words"
    }
)

while True:
     user_input=input("\nYou:")

     if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
       break
 
     messages.append(
         {
              "role": "user",
              "content": user_input
         }
     )

     response=client.chat.completions.create(
          model=os.getenv("MODEL"),
          messages=messages
     )

     messages.append(
         {
              "role": "assistant",
              "content": response.choices[0].message.content
         }
     )

     print("Assistant:" + response.choices[0].message.content)
     print(response.choices[0].message.role)

#chat=>two or more speakers,LLM needs to know who said what,"role" helps to identify the speaker
#role => user means the human,assistant means the models own replies,system means hidden instructions that set the AI models behaviour

#LLMs are stateless , LLMs have no memory,every API call is brand new for it
#they will forgot before response
#AI models cannot read unlimited text at once.Every model has a maximum size of text it can look at in one call.limit is called as Context Window.measured in tokens
#key techniques to handle this problem 
#1)sliding window,2)summarization,3)compact,4)RAG


#role="system"  => means instruction that tells the LLMs how to behave,what persona to adapt,what rule/boundaries/constraints to follow
#Prompt injection is a technique where someone tries to manipulate an LLM into ignoring its original instructions and following different instructions instead.

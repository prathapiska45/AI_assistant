import os
from openai import OpenAI
from dotenv import load_dotenv


load_dotenv()

client = OpenAI(
     base_url=os.getenv("BASE_URL"),
     api_key=os.getenv("API_KEY")
)

stream=client.chat.completions.create(
     model=os.getenv("MODEL"),
     messages=[
          {
              "role" : "user",
               "content" : "explain what is  the weather in Pune ? "
          }
     ],
     stream=True
)

full_response = ""

for chunk in stream:
     if not chunk.choices:  #some servers send chunks with no choices
         continue
     piece=chunk.choices[0].delta.content
     if piece:
        print(piece, end="", flush=True)
        full_response +=piece


print("\nfull response:")
print(full_response) # i will send this to LLM for history

     


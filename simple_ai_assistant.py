#standard library imports
import os
import json

#third-party imports
from openai import OpenAI
from dotenv import load_dotenv

#local modeules
from tools import TOOLS,run_tool
from utilities.utilities import log 



load_dotenv() #by default looks for a .env file

client = OpenAI(
     base_url=os.getenv("BASE_URL"), 
     api_key=os.getenv("API_KEY")
)

messages=[]

MAX_STEPS= 5

messages.append(
    {
         "role":"system",
         "content" : (
                  "You are a helpful, humble assistant"
                  "Answer general questions {programming,science,advice} from your own knowledge"
                  "Use a tool only when the user asks for the current time,the weather, or their city"
                  "Keep answers under 100 words"
         ),
    }
)

for step in range(MAX_STEPS):
     user_input=input("\nYou:")

     if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
       break
 
     messages.append(
         {
              "role": "user",
              "content": user_input
         }
     )

       #chained tool calling
     while True:

          response=client.chat.completions.create(
                    model=os.getenv("MODEL"),
                    messages=messages,
                    tools=TOOLS
               )
          
          msg=response.choices[0].message

          if not msg.tool_calls:
              break

          log(f"Step {step+1}: model requested {len(msg.tool_calls)} tool_calls")
 
          messages.append(msg)

          for tool_call in msg.tool_calls:
             result = run_tool(tool_call)   
           
             messages.append(
                 {
                     "role" : "tool",
                     "tool_call_id" : tool_call.id,
                     "content" : str(result),
                 }
             )
     else:
         #we ran out of steps : the model never gave the final answer
          fallback="sorry,I could not finish this within the step limit"
          messsages.append(
             {
                  "role" : "assistant",
                  "content" : fallback
             }
         )
          print("Assistant:"+ fallback)

     messages.append(
       {
             "role" : "assistant",
             "content" : msg.content
       }
     )

     print("Assistant:" + msg.content or "")     



#chat=>two or more speakers,LLM needs to know who said what,"role" helps to identify the speaker
#role => user means the human,assistant means the models own replies,system means hidden instructions that set the AI models behaviour

#LLMs are stateless , LLMs have no memory,every API call is brand new for it
#they will forgot before response
#AI models cannot read unlimited text at once.Every model has a maximum size of text it can look at in one call.limit is called as Context Window.measured in tokens
#key techniques to handle this problem 
#1)sliding window,2)summarization,3)compact,4)RAG


#role="system"  => means instruction that tells the LLMs how to behave,what persona to adapt,what rule/boundaries/constraints to follow
#Prompt injection is a technique where someone tries to manipulate an LLM into ignoring its original instructions and following different instructions instead.

#tool calling=>it is a feature of LLM APIs where we describe our functions(tool) to the model and the model instead of answering can reply with a request to call one of those functiosn with specific arguments.
#our code then runs the function and gives the result back to model.LLM does not run a function but it says which to run.
#two  API calls for one user query,1st one is request to tool call and 2nd one is to get final response.
#model itself decides if tool call is needed and which tool is needed.

#if tool call fails? put the tool call inside a try catch block.if error comes send that error to model as the tool result.
#Model can explain the problem politely to user

#whenever i want to debug my code it should be doable with minimal changes
#Add a debug mode to your agent
#when debug=true => print debug logs , debug=false => run normally


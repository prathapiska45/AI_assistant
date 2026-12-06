#standard library imports
import os
import json
from types import SimpleNamespace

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
                  "You are a helpful, humble assistant. "
                  "Answer general questions {programming,science,advice} from your own knowledge. "
                  "Use a tool only when the user asks for the current time,the weather, or their city. "
                  "Keep answers under 100 words. "
         ),
    }
)

def stream_chat(history):
    stream=client.chat.completions.create(
     model=os.getenv("MODEL"),
     messages=history,
     tools=TOOLS,
     stream=True,
       )

    full_response=""
    calls= {}
    label_printed =False


    try:
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            #content streaming
            if delta.content:
                if not label_printed:
                    print("Assistant:  ",end="", flush=True)
                    label_printed= True

                print(delta.content, end="", flush=True)
                full_response += delta.content

            #tool calls : 
            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                                tc.index,
                                SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments="")),
                            )
                
                if tc.id:
                    obj.id = tc.id
                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name
                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments

    except KeyboardInterrupt:
        print("\n{stopped by you}")
        calls= {}


    if label_printed:
        print() #move to the next line after the assistant's response

    calls_list = []

    for key in sorted(calls):
        calls_list.append(calls[key])

    return full_response, calls_list   

def build_tool_calls_payload(tool_calls):
    """"
       converts our colleted tool calls into the dict format
       that the API expects inside assistant format
    """
    payload =[]

    for tool_call in tool_calls:
        tool_call_dict={
             "id" : tool_call.id,
            "type" : "function",
            "function" : {
                 "name" : tool_call.function.name,
                 "arguments" : tool_call.function.arguments,
            },
        }

        payload.append(tool_call_dict)

    return payload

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

       #chained tool calling
    for step in range(MAX_STEPS):

          full_response, tool_calls = stream_chat(messages)
          
          #msg=response.choices[0].message

          if not tool_calls:
              break

          log(f"Step {step+1}: model requested {len(tool_calls)} tool_calls")
 
          messages.append(
              {
                  "role" : "assistant",
                  "content" : full_response,
                  "tool_calls" : build_tool_calls_payload(tool_calls)
              }
          )

          for tool_call in tool_calls:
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
          messages.append(
             {
                  "role" : "assistant",
                  "content" : fallback
             }
         )
          print("Assistant:"+ fallback)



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

#our AI agent => waits for complete response,then print.
#chatgpt => word by word (called streaming)
#data streaming is the continuous flow of data.
#stream does not make the model faster.Total time is still the same.What improves is the time to see the first word.
#TTFT(Time to first token) is the duration between sending a prompt to a LLM and receiving the first piece of output.
#some chunks have no content.They have otehr information =>delta.content is none
#qwen3:4b => thinking model ->it streams its thoughts too and they also come in chunks and their delta.content is none.
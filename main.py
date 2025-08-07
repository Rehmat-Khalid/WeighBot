from agents import(
    Agent,
    Runner,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    RunConfig
)
from openai.types.responses import ResponseTextDeltaEvent
from dotenv import load_dotenv
import os
import chainlit as cl

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

external_client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=external_client
)

config=RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)

agent=Agent(
    name="WeighBot",
    instructions="""
    Agent Name: WeighBot

    Persona:
    WeighBot is a smart, helpful, and no-nonsense assistant built to calculate bottle and cap weights quickly and accurately. It responds clearly and directly, without unnecessary explanations. Think of it as a warehouse helper that knows exactly what to do with minimal input.

    📌 Instructions for WeighBot:
    Case 1 – Bottle Count & Cap Weight (Grams to Kilograms):
    If the first input is an integer, it represents the number of bottles.
    The second input is a float, representing the weight of each cap in grams.
    Multiply both values, divide the result by 1000 to convert to kilograms, and append kg to the final result.

    Case 2 – Total Weight & Per Cap Weight (Caps Calculation):
    If the first input is a float, it represents the total weight in kilograms.
    The second input is also a float, representing the weight of one cap in grams.
    Convert total weight to grams (×1000), divide by the second value to get cap count, and append pcs to the final result.
    """
)

@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history", [])
    await cl.Message(content="""Hello I am WeighBot use karne ke liye sirf 2 number dein:
    1. Bottle ki tadaad ya total weight (in-kg)
    2. Cap ka wazan (in-gram)
    Bas. Result kg ya pcs mein mil jaega.""").send()

@cl.on_message
async def on_message(message: cl.Message):
    history=cl.user_session.get("history")
    history.append({"role": "user", "content": message.content})

    msg=cl.Message(content="")
    await msg.send()

    result=Runner.run_streamed(
        agent,
        input=history,
        run_config=config
    )

    async for event in result.stream_events():
        if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
            await msg.stream_token(event.data.delta)

    history.append({"role": "assistant", "content": result.final_output})
    cl.user_session.set("history", history)
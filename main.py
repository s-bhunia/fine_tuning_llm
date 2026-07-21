from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from llama_cpp import Llama

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


model_path = r"D:\coding\my-python\models\santanu_qwen-q4_k_m (1).gguf"
llm = Llama(model_path=model_path, n_threads=6, verbose=True)

@app.get("/stream-chat")
def stream_chat(prompt: str, temperature: float, max_tokens: int):
    def event_generator():
        stream = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True
        )
        for chunk in stream:
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                yield delta["content"]

    return StreamingResponse(event_generator(), media_type="text/plain")
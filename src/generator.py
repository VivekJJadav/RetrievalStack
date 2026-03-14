from llama_cpp import Llama
from utils import pack_context, get_logger


MODEL_PATH = "../models/tinyllama.gguf"

logger = get_logger("generator")

SYSTEM_INSTRUCTION = (
    "You are a strict research assistant. "
    "Your ONLY source of knowledge is the context below. "
    "Do NOT use any external or prior knowledge. "
    "Do NOT invent or assume information beyond what is explicitly stated. "
    "If the context does not contain the answer, say: "
    "'The answer is not present in the provided papers.' "
    "Be concise, do not repeat yourself, and cite chunk numbers like [Chunk 1]."
)


class Generator:
    def __init__(self):
        logger.info("Loading LLM...")
        self.llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=2560,  # increased from 2048 to prevent crashes
            n_threads=6,
            n_gpu_layers=20
        )
        logger.info("LLM ready")

    def build_prompt(self, query, retrieved_chunks, max_context_tokens=1200):
        context_blocks, num_packed = pack_context(
            retrieved_chunks, max_tokens=max_context_tokens
        )
        logger.info(f"Packed {num_packed}/{len(retrieved_chunks)} chunks into prompt")

        prompt = (
            f"### System:\n{SYSTEM_INSTRUCTION}\n\n"
            f"### Context:\n{context_blocks}\n\n"
            f"### Question:\n{query}\n\n"
            f"### Answer:\n"
        )
        return prompt

    def generate(self, query, retrieved_chunks):
        prompt = self.build_prompt(query, retrieved_chunks)

        output = self.llm(
            prompt,
            max_tokens=400,
            temperature=0.3,
            top_p=0.9,
            top_k=40,
            repeat_penalty=1.15,
            stop=["### Question:", "\n\n\n", "### Context:", "### System:"]
        )

        return output["choices"][0]["text"].strip()
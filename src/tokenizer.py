from src.model import get_model_path

def get_tokenizer(model: str, size: str):
    if model == "gpt2":
        return get_gpt2_tokenizer()
    elif model in ["opt", "opt_our_quant"]:
        return get_opt_tokenizer(size)
    elif model in ["llama", "llama2"]:
        return get_llama_tokenizer(size)
    elif model == "mistral":
        return get_mistral_tokenizer(size)
    elif model == "mixtral":
        return get_mixtral_tokenizer(size)
    elif model == "ministral":
        return get_ministral_tokenizer(size)
    elif model == "qwen2.5":
        return get_qwen_tokenizer(size)  
    elif model == "gemma":
        return get_gemma_tokenizer(size) 
    elif model == "deepseek":
        return get_deepseek_tokenizer(size)
    else:
        raise ValueError(f"Model {model} not supported.")

def get_gpt2_tokenizer():
    from transformers import GPT2Tokenizer
    return GPT2Tokenizer.from_pretrained("gpt2")

def get_opt_tokenizer(size: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(get_model_path("opt", size), use_fast=False)

def get_llama_tokenizer(size: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(get_model_path("llama2", size), use_fast=False)

def get_mistral_tokenizer(size: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(get_model_path("mistral", size), use_fast=False)

def get_mixtral_tokenizer(size: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(get_model_path("mixtral", size), use_fast=False)

def get_ministral_tokenizer(size: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        get_model_path("ministral", size),
        fix_mistral_regex=True,
    )

def get_qwen_tokenizer(size: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        get_model_path("qwen2.5", size),
        use_fast=False
    )    
def get_gemma_tokenizer(size: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        get_model_path("gemma", size),
        use_fast=False
    )

def get_deepseek_tokenizer(size: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        get_model_path("deepseek", size),
        use_fast=False
    )
    
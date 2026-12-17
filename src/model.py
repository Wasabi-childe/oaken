import torch
from src.util import get_model_device_map
from transformers import AutoConfig

MODEL_STORAGE_PREFIX = "/data/models"
MODEL_STORATE_POSTFIX = ""

def get_model_path(model: str, size: str):
    match model:
        case "llama" | "llama2":
            return f"{MODEL_STORAGE_PREFIX}/llama2-{size}/{MODEL_STORATE_POSTFIX}"
        case "gpt2":
            return f"{MODEL_STORAGE_PREFIX}/gpt2-{size}/"
        case "opt":
            return f"{MODEL_STORAGE_PREFIX}/opt-{size}/{MODEL_STORATE_POSTFIX}"
        case "mistral":
            return f"{MODEL_STORAGE_PREFIX}/mistral-{size}/{MODEL_STORATE_POSTFIX}"
        case "mixtral":
            return f"{MODEL_STORAGE_PREFIX}/mixtral-{size}/{MODEL_STORATE_POSTFIX}"
        case "ministral":
            return f"{MODEL_STORAGE_PREFIX}/ministral-{size}/{MODEL_STORATE_POSTFIX}"
        case "qwen2.5":
            return f"{MODEL_STORAGE_PREFIX}/qwen2.5-{size}/{MODEL_STORATE_POSTFIX}"
        case "gemma":
            return f"{MODEL_STORAGE_PREFIX}/gemma-{size}/{MODEL_STORATE_POSTFIX}"

        case "deepseek":
            return f"{MODEL_STORAGE_PREFIX}/deepseek-{size}/{MODEL_STORATE_POSTFIX}"
        
        case _:
            raise ValueError(f"Model {model} not supported.")

def get_model(device, tokenizer, model: str, size: str, gpu_count=1, gpu_start_idx=0):
    config = AutoConfig.from_pretrained(get_model_path(model, size))

    if config.model_type == "mistral3":
        num_hidden_layers = config.text_config.num_hidden_layers
    else:
        num_hidden_layers = config.num_hidden_layers

    device_map = get_model_device_map(
        model, gpu_count, num_hidden_layers, gpu_start_idx
    )

    match model:
        case "gpt2":
            from transformers.models.gpt2.modeling_gpt2 import GPT2LMHeadModel
            return GPT2LMHeadModel.from_pretrained("gpt2",
                                                torch_dtype=torch.float16,
                                                pad_token_id=tokenizer.eos_token_id,
                                                use_cache=True,
                                                device_map = device_map,
                                            )
        case "llama" | "llama2":
            from transformers.models.llama.modeling_llama import LlamaForCausalLM
            return LlamaForCausalLM.from_pretrained(get_model_path(model, size),
                                                torch_dtype=torch.float16,
                                                use_cache=True,
                                                pad_token_id=tokenizer.eos_token_id,
                                                device_map=device_map,
                                            )
        case "opt":
            from transformers.models.opt.modeling_opt import OPTForCausalLM

            model_instance = OPTForCausalLM.from_pretrained(
                get_model_path(model, size),
                torch_dtype=torch.float16,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                device_map=device_map,
            )

            # Fix OPT projection layers being placed on CPU
            decoder = model_instance.model.decoder
            device = decoder.embed_tokens.weight.device

            if decoder.project_in is not None:
                decoder.project_in.to(device)

            if decoder.project_out is not None:
                decoder.project_out.to(device)

            return model_instance
        
        case "mistral":
            from transformers.models.mistral.modeling_mistral import MistralForCausalLM
            return MistralForCausalLM.from_pretrained(get_model_path(model, size),
                                                torch_dtype=torch.float16,
                                                use_cache=True,
                                                pad_token_id=tokenizer.eos_token_id,
                                                device_map=device_map,
                                            )
        case "mixtral":
            from transformers.models.mixtral.modeling_mixtral import MixtralForCausalLM
            return MixtralForCausalLM.from_pretrained(get_model_path(model, size),
                                                torch_dtype=torch.float16,
                                                use_cache=True,
                                                pad_token_id=tokenizer.eos_token_id,
                                                device_map=device_map,
                                            )
        case "ministral":
            from transformers.models.mistral3.modeling_mistral3 import (
                Mistral3ForConditionalGeneration
            )

            return Mistral3ForConditionalGeneration.from_pretrained(
                get_model_path(model, size),
                torch_dtype=torch.float16,
                device_map=device_map,
            )

        case "qwen2.5":
            from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

            return Qwen2ForCausalLM.from_pretrained(
                get_model_path(model, size),
                torch_dtype=torch.float16,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                device_map=device_map,
            ) 

        case "gemma":
            from transformers.models.gemma.modeling_gemma import GemmaForCausalLM

            model_instance = GemmaForCausalLM.from_pretrained(
                get_model_path(model, size),
                torch_dtype=torch.float16,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                device_map=device_map,
            )

        case "deepseek":
            from transformers import LlamaForCausalLM

            return LlamaForCausalLM.from_pretrained(
                get_model_path(model, size),
                torch_dtype=torch.float16,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                device_map=device_map,
            )    

            # Diagnostic: check actual module placement
            print("Embedding device:",
                model_instance.model.embed_tokens.weight.device)
            print("First layer device:",
                next(model_instance.model.layers[0].parameters()).device)
            print("Last layer device:",
                next(model_instance.model.layers[-1].parameters()).device)
            print("Norm device:",
                model_instance.model.norm.weight.device)
            print("LM head device:",
                model_instance.lm_head.weight.device)
            print("Device map:", model_instance.hf_device_map)

            return model_instance
        
        case _:
            raise ValueError(f"Model {model} not supported.")

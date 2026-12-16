#Importing libraries
import torch        #To load the model and process tensor values
import argparse         #To accept model, task, fraction, and other settings
from functools import partial       #To pass the decoder layer index into a hook
import json         #To save the calculated thresholds
import time         #To calculate profiling execution time

from src.model import get_model         #To load the selected LLM
from src.tokenizer import get_tokenizer         #To convert text into model input tokens
from eval_perplexity import eval_perplexity         #To run the WikiText evaluation workload
from eval_workload import run_model         #To run other evaluation tasks

#This function handles the common initialization required before profiling.
def common_main(args):

    print("= Run Configuration ===================")
    print("Model name:", args.model)
    print("Model size:", args.model_size)
    print("Outlier fraction:", args.list_fracs[0])
    print("Task:", args.task)
    print("Batch size:", args.batch_size)
    print("Output:", args.output_file)
    print("=======================================")

    #Specifies that the model should run on the GPU rather than the CPU.
    torch_device = "cuda"

    #Loading the tokeniser for the specified model and size. The tokenizer converts text into a format that the model can understand.
    tokenizer = get_tokenizer(
        args.model,
        args.model_size
    )

    #Loading the specified model and size onto the GPU. The model is loaded with the tokenizer and device information.
    model = get_model(
        torch_device,
        tokenizer,
        args.model,
        args.model_size,
        args.gpu_count,
        args.gpu_start_idx
    )

    #Returning the device, tokenizer, and model for further use in the profiling process.
    return torch_device, tokenizer, model


def multi_key_value_tokenwise_main(args, runner):

    #This algorithm uses exactly one outlier fraction
    if len(args.list_fracs) != 1:
        raise ValueError(
            "Provide exactly one outlier fraction using -f. "
            "Example: -f 0.02"
        )

    #The outlier fraction is extracted from the command line arguments. 
    # This fraction determines the proportion of extreme values in the key projection activations that will be considered as outliers during profiling.
    outlier_frac = args.list_fracs[0]

    if not 0.0 < outlier_frac < 1.0:
        raise ValueError(
            "Outlier fraction must be between 0 and 1."
        )

    # The common initialization function is called to set up the device, tokenizer, and model based on the provided command line arguments.
    torch_device, tokenizer, model = common_main(args)

    # The number of layers in the model's decoder is determined. This information is crucial for profiling each layer's key projection activations separately.
    n_layer = len(model.get_decoder().layers)

    # The profiling process is timed to measure how long it takes to collect the key projection activation statistics across all layers of the model. This timing information can be useful for performance analysis and optimization.
    start_time = time.monotonic()

    # Only K thresholds are needed.
    # V uses direct FP4 quantization.
    stat = {
        "key": [
            {
                "upper_threshold": 0.0,
                "lower_threshold": 0.0,
                "counter": 0
            }
            for _ in range(n_layer)
        ]
    }

    #The sample rate controls how many tokens are used during threshold profiling.
    sample_rate = args.sample_rate

    if not 0.0 < sample_rate <= 1.0:
        raise ValueError(
            "Sample rate must be greater than 0 and at most 1."
        )

    # ---------------------------------------------
    # K projection threshold profiling
    # ---------------------------------------------

    #Defining a forward hook function that will be attached to each decoder layer's key projection module. 
    # This function calculates the upper and lower thresholds for the key projection activations based on the specified outlier fraction and sample rate.
    def get_key_activation_stat_hook(
        i, module, input, output
    ):

    #Takes all samples
        if sample_rate != 1.0:

            #Samples tokens randomly based on the specified sample rate. This reduces the number of tokens processed during profiling, which can speed up the process while still providing a representative sample of the activations.
            sampled_indices = torch.randperm(
                output.size(1),
                device=output.device
            )[:int(sample_rate * output.size(1))]

            output_float32 = output[:, sampled_indices, :].float()

        else:
            output_float32 = output.float()

        # Calculate upper and lower thresholds
        upper = torch.quantile(
            output_float32,
            1.0 - outlier_frac / 2.0,
            dim=None,
            interpolation="higher"
        )

        lower = torch.quantile(
            output_float32,
            outlier_frac / 2.0,
            dim=None,
            interpolation="lower"
        )

        stat["key"][i]["upper_threshold"] += (
            upper.half().cpu().item()
        )

        stat["key"][i]["lower_threshold"] += (
            lower.half().cpu().item()
        )

        stat["key"][i]["counter"] += 1

        return output

    # ---------------------------------------------
    # Register K projection hooks
    # ---------------------------------------------
    #Attaches the profiling function to every decoder layer's K projection.
    for i, decoder in enumerate(model.get_decoder().layers):

        #Accesses the key projection module of the self-attention mechanism in the decoder layer and registers the profiling hook function to it. 
        # This ensures that every time a forward pass is made through the model, the hook function will be called for each decoder layer's key projection, allowing for the collection of activation statistics.
        decoder.self_attn.k_proj.register_forward_hook(
            partial(get_key_activation_stat_hook, i)
        )

    # ---------------------------------------------
    # Run inference for profiling
    # ---------------------------------------------

    runner(
        args,
        model,
        tokenizer,
        torch_device
    )

    # ---------------------------------------------
    # Average K thresholds
    # ---------------------------------------------

    quantizer_stat = {
        "n_quant_group": 1,

        "key": {
            "upper_threshold": [],
            "lower_threshold": []
        }
    }

    for i in range(n_layer):

        key_counter = stat["key"][i]["counter"]

        if key_counter == 0:
            raise RuntimeError(
                "No K activation statistics collected for layer "
                + str(i)
            )

        key_upper = (
            stat["key"][i]["upper_threshold"] / key_counter
        )

        key_lower = (
            stat["key"][i]["lower_threshold"] / key_counter
        )

        quantizer_stat["key"]["upper_threshold"].append(
            [key_upper]
        )

        quantizer_stat["key"]["lower_threshold"].append(
            [key_lower]
        )

        print(
            "Decoder", i,
            "K thresholds:", key_lower, key_upper
        )

    end_time = time.monotonic()

    print(
        "Elapsed time:",
        end_time - start_time,
        "seconds"
    )

    # ---------------------------------------------
    # Save K threshold statistics
    # ---------------------------------------------

    with open(args.output_file, mode="w") as f:

        json.dump(
            quantizer_stat,
            f,
            indent=2
        )

    print(
        "K threshold statistics saved to:",
        args.output_file
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run K activation threshold profiling"
    )

    parser.add_argument(
        "-t", "--task",
        type=str,
        required=True,
        dest="task"
    )

    parser.add_argument(
        "-m", "--model",
        type=str,
        required=True,
        dest="model"
    )

    parser.add_argument(
        "-s", "--size",
        type=str,
        required=True,
        dest="model_size"
    )

    parser.add_argument(
        "-o", "--output",
        type=str,
        required=True,
        dest="output_file"
    )

    parser.add_argument(
        "-f", "--list_fracs",
        nargs="+",
        type=float,
        required=True,
        dest="list_fracs",
        help="One total K outlier fraction, e.g. 0.02"
    )

    parser.add_argument(
        "-b", "--batch-size",
        default=1,
        type=int,
        dest="batch_size"
    )

    parser.add_argument(
        "--sample-rate",
        default=1.0,
        type=float,
        dest="sample_rate"
    )

    parser.add_argument(
        "--gpu-start-idx",
        default=0,
        type=int,
        dest="gpu_start_idx"
    )

    parser.add_argument(
        "--gpu-count",
        default=1,
        type=int,
        dest="gpu_count"
    )

    args = parser.parse_args()

    if args.task == "wikitext":

        multi_key_value_tokenwise_main(
            args,
            eval_perplexity
        )

    else:

        multi_key_value_tokenwise_main(
            args,
            run_model
        )

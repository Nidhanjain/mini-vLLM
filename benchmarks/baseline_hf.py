"""Milestone M0: HuggingFace `generate` baseline with static, padded batches.

TODO(M0):
  - load gpt2; tokenizer.pad_token = tokenizer.eos_token; tokenizer.padding_side = "left"
  - build prompts of the lengths in make_workload(...), group into batches of 1, 8, 16
  - greedy generate with attention_mask, max_new_tokens = each batch's longest output_len
  - time with torch.cuda.synchronize() around the call (after a warm-up run)
  - print output tokens/sec per batch size, counting only tokens before EOS
"""

""" code workflow : first we import libraries , then we declare model name , batch sizes(which we will use for benchmarking) ,
then we load the tokenizer and model from pretrained gpt2 model.
Then we define a function to make workload which returns a list of prompt(which are strings) and output length pairs.
Then we define a function to run batch which generates for one chunk of prompt and output length pairs as a single padded batch(padded means adding padding tokens to make all prompts in the batch the same length).

Then we define a function to synchronize the device if it's a CUDA device(cuda device means a GPU). Finally, we define the main function which runs the benchmark for different batch sizes(like 1, 8, 16) and
prints the output tokens/sec per batch size, counting only tokens before EOS (EOS is the end-of-sequence token).

with this code we aim to benchmark the performance of the HuggingFace `generate` function for the GPT-2 model with static, padded batches.
The goal is to measure how many useful tokens can be generated per second for different batch sizes, which can help in understanding the efficiency of the model's generation capabilities under various conditions."""

import time

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

MODEL_NAME = "gpt2"
BATCH_SIZES = [1, 8, 16]


def make_workload() -> list:
    """Return a list of (prompt, output_len) pairs for the benchmark."""
    return [
        # batches of 1 , 8 , 16
        ("Hello, my name is", 20),
        ("The quick brown fox jumps over the lazy dog.", 30),
        ("In a galaxy far, far away...", 25),
        ("Once upon a time, in a land of magic and wonder,", 40),
        ("To be or not to be, that is the question:", 35),
        ("It was the best of times, it was the worst of times,", 50),
        ("All work and no play makes Jack a dull boy.", 45),
        ("I think, therefore I am.", 15),
        ("The rain in Spain stays mainly in the plain.", 30),
        ("A journey of a thousand miles begins with a single step.", 40),
        ("Jack and Jill went up the hill to fetch a pail of water.", 35),
        ("The one and only true love is worth fighting for.", 25),
        ("In the beginning, God created the heavens and the earth.", 30),
        ("The only way to do great work is to love what you do.", 40),
        ("We are all in the gutter, but some of us are looking at the stars.", 50),
        ("The direction is more important than the speed.", 20),
    ]


def run_batch(model, tokenizer, device, chunk) -> None:
    """Generate for one chunk of (prompt, output_len) pairs as a single padded batch."""
    prompts = [p for p, _ in chunk]

    # one max tokens for the whole batch as HuggingFace generate() does not support per-example max_new_tokens
    max_new_tokens = max(n for _, n in chunk)

    """padding = true because we want to pad the prompts to the same length for batching and encodings is a dictionary containing the input_ids and attention_mask tensors for the batch of prompts
  # return tensors = "pt" because we want the output to be a PyTorch tensor and truncation = true because we want to truncate the prompts to the maximum length of the model's input size"""

    encodings = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True
    ).to(device)
    with torch.no_grad():

        """here we generate the output tokens for the batch of prompts using the model's generate() method. We pass in the input_ids and attention_mask tensors from the encodings dictionary,
        along with the max_new_tokens parameter to specify the maximum number of new tokens to generate for each prompt in the batch.
        We also set min_new_tokens to be equal to max_new_tokens to ensure that we generate exactly that many tokens for each prompt.
        We set do_sample to False to use greedy decoding, and we set pad_token_id to the tokenizer's pad token ID to ensure that any padding tokens are ignored during generation.
        """

        model.generate(
            input_ids=encodings["input_ids"],
            attention_mask=encodings["attention_mask"],
            max_new_tokens=max_new_tokens,
            min_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )


def sync(device) -> None:
    """Synchronize the device if it's a CUDA device."""
    if device == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(
        f"device: {device}"
        + (f"({torch.cuda.get_device_name(device)})" if device == "cuda" else "")
    )

    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token  # GPT-2 has no pad token
    tokenizer.padding_side = "left"  # required for decoder-only batched generation

    """padding is left because GPT 2 is decoder only model and decoder only models generate the next token at last position of the input sequence, 
    so we need to pad on the left side to ensure that the input sequence is aligned correctly for generation.
    Padding on the left side ensures that the model sees the most recent tokens first, which is important for generating coherent and contextually relevant output. If we were to pad on the right side,
    the last position would be a pad token so the model would continue from padding. Left padding keeps the real last prompt token at the end, where generation happens."""

    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(device).eval()

    workload = make_workload()
    # Useful tokens = what each request actually asked for. Padding and the extra tokens a
    # short request generates while waiting for the longest one are wasted work, not counted.
    useful_tokens = sum(n for _, n in workload)

    """with this loop we run the benchmark for different batch sizes (1, 8, 16) and print the output tokens/sec per batch size, 
    counting only tokens before EOS (EOS is the end-of-sequence token). We first split the workload into chunks of the specified batch size, 
    then we run a warm-up batch to ensure that any initial overhead is not counted in the timing. 
    We then measure the time taken to process all chunks and calculate the useful tokens per second based on the total number of useful tokens and the elapsed time."""

    for batch_size in BATCH_SIZES:

        """this line splits the workload into chunks of the specified batch size. 
        It creates a list of sublists, where each sublist contains a number of (prompt, output_len) pairs equal to the batch size. 
        This allows us to process the workload in manageable batches for benchmarking."""

        chunks = [
            workload[i : i + batch_size] for i in range(0, len(workload), batch_size)
        ]

        run_batch(model, tokenizer, device, chunks[0])  # warm-up, result discarded
        sync(device)

        """the time here is being calculated using time.perf_counter() which returns the value of a performance counter, a clock with the highest available resolution to measure a short duration.
        We start the timer before running the batches and stop it after all batches have been processed.
        The elapsed time is then calculated by subtracting the start time from the current time after processing all batches."""

        start = time.perf_counter()
        for chunk in chunks:
            run_batch(model, tokenizer, device, chunk)
        sync(device)
        elapsed = time.perf_counter() - start

        """ we are printing the batch size, elapsed time, and useful tokens per second for each batch size. 
        The useful tokens per second is calculated by dividing the total number of useful tokens by the elapsed time.
        This gives us an idea of how efficiently the model can generate tokens for different batch sizes."""

        print(
            f"batch_size={batch_size:2d}  time={elapsed:6.2f}s  "
            f"useful tokens/sec={useful_tokens / elapsed:7.1f}"
        )


if __name__ == "__main__":
    main()

# ink-metal

A C++ and Metal engine that runs one model, [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(26.4B parameters, 3.4B active), as fast as possible on Apple silicon.

Tokens per second on a Mac mini with an M5 Pro (20 GPU cores, 64 GB), all through an HTTP client with the same prompts
and greedy sampling, each engine with the fastest settings found for it:

| | 11 short prompts | answer after 7,553 tokens | reading 2,261 tokens | reading 7,557 tokens |
|---|---|---|---|---|
| **ink-metal** | **126.0** | **110.1** | **3,419** | **3,530** |
| Splash 1.9.1 | 96.6 | 73.7 | 2,303 | 2,424 |
| TensorFold 1.4.8 (about 2.7 bits a weight, less exact) | 101.7 | 58.9 | 1,490 | 1,698 |
| mlx-serve 26.12.6 | 79.6 | 57.7 | 1,773 | 1,917 |
| oMLX 0.8.8, oQ4e weights | 64.7 | 50.9 | 1,726 | 1,867 |
| llama.cpp 1.1.1, IQ4_NL, DSpark drafts | 41.8 | 35.1 | 396 | 355 |
| ink-metal over Splash | 1.30x | 1.49x | 1.48x | 1.46x |

- These are measurements of one Mac in December 2026, made by the author of this engine. Other engines for this model
  exist that were not measured. The llama.cpp row leaves out the parts in which the Mac paused to cool.
- Speed depends on the text: from 85 tok/s for free-form chat to 192 for predictable maths. Without drafting it is
  64 tok/s.
- The answer after 7,553 tokens is a single text, and how well its drafts happen to fit moves it by 10% or more: an earlier
  build with nearly the same speed per pass got 93.
- Quality: on 36 texts the engine is as close to the original weights as oMLX's oQ4e build, or slightly closer (mean KL
  0.0029 against 0.0032 nats per token; same top token 98.26% against 97.91%).
- Energy above idle, measured with an earlier build: 0.60 J per token on the short prompts, against 1.28 J for oMLX.

## Use

Needs a Mac whose GPU has the matrix unit of the M5 family, about 21 GB of free memory, and 20 GB on disk. It was only
tested on an M5 Pro with macOS 27.2; on a GPU that lays out matrix registers differently it stops with an error.

```sh
python3 tools/fetch.py                       # downloads the model and the drafter to ~/.cache/ink-metal
make build/ink CXX=/usr/bin/clang++
./build/ink                                  # chat
./build/ink run "Why is the sky blue?"
./build/ink serve                            # OpenAI-compatible, http://127.0.0.1:8080/v1
```

`./build/ink --help` lists the options. The shaders are built into the program, so it runs from any folder.

`--draft` chooses how it guesses ahead. `tree` is the fastest. `chain` is about 4% slower and gives exactly the text of
plain decoding, bit for bit; requests with a seed always use it. `none` turns guessing off.

## How it gets its speed

One token reads about 3 GB of weights, so memory bandwidth limits decoding. Most of the work goes into reading less, and
into getting more tokens out of what is read.

- **Drafting.** A small model (DFlash2, in a [version](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-Global-L13)
  of which two of the five layers see the whole text) proposes seven tokens at once. The engine turns its scores into
  calibrated odds and checks the likeliest branches in one pass, as many as pay for their time. If the text repeats
  something from the context, the draft goes on with a copy of it.
- **Weights.** Experts stay in 4 bits with 4-bit scales, and those of the last four layers in 5. The other matrices
  have 8 bits, and most of the drafter has 4.
- **Experts.** In answers, the second matrix of an expert starts while the last tiles of the first still run. If one is
  not ready within a short wait, the last tile of the first matrix does its work.
- **Matrix unit.** All products keep both operands in registers. Prompts multiply int8 by int8, which is about twice as
  fast as half precision; answers use half precision inputs.
- **Prompts.** Passes take up to 4,096 tokens, so that many share each expert. Pairs of SIMD groups split the work of
  decoding an expert's weights and share the result through threadgroup memory.
- **No unread work.** What the last layer computes for a prompt token is only read by the drafter. For all but the last
  2,048 tokens, that layer's experts are left out, and for whole passes all but its keys and values; the drafter gets
  the state before them, which drafts as well. The answers stay the same; 7,557 tokens take 1.5% less time.
- **Repeated text.** In texts over 2,048 tokens, what followed the last time the text was like this corrects the odds of
  the drafts.
- **Output layer.** The signs of the output state and 128 axes pick 128 candidates out of 200,000 tokens; only those get
  exact scores.
- **No waiting.** The GPU starts on a pass while the CPU still encodes the rest of it, the next draft starts before the
  last tokens are handed out, and the weights stay mapped between requests.

Pruning did not help. Over 505,000 tokens all 3,072 experts are used. The least used ones are language specialists: without
the last 1% of them the mean error triples, and Arabic, Spanish and German break first, while 4% fewer experts make a
pass only 0.4% faster. Leaving out the routes with a share under 3% would fit the quality limit but gains only 0.8%; a
cut-off of 4% already breaks the limit. No neurons or loop passes can go either.

Nor did more drafting. Fine-tuning the drafter on 325,000 tokens of the model's own answers raised the accepted tokens per
step by 0.6%, within the error, and a second drafted block after a confident first one gained nothing. Dropping
drafted tokens part of the way through a pass, once the model's own state speaks against them, gains nothing either: late
in a pass a row is so cheap that it is only worth dropping when it is almost surely wrong.

The Neural Engine could take some of the matrix products of prompts over 4,096 tokens while the GPU works on another part.
It is not used: measured rates and a simulated schedule give 6 to 7% more speed for 3 to 9% more energy per token.

## The limit

The aim was five times the fastest other engine. That is out of reach for this model on this GPU, and this engine is
1.43 times as fast as Splash (geometric mean of the four numbers above).

- **Prompts.** A token takes 4.6 to 4.8 billion multiplications, and the matrix unit does at most 32.6 trillion a second.
  So prompts end at 7,070 and 6,820 tok/s, 3.1 and 2.8 times Splash, even if nothing else took any time.
- **Answers.** For 5x, a pass of 16 rows would have to get 20 tokens right, more than it has. It gets about 4 today. A
  drafter that is never wrong would reach about 245 tok/s with blocks of eight, 2.5 times Splash.

`tools/research/limit.py` does the arithmetic. The last ideas for prompts brought nothing that could be measured:
attention in int8, sums in half precision, mixing in chunks that fit the cache, one SIMD group per row for small steps.

## Heat and disk

While macOS reports a serious thermal state, the engine works only half of the time. It writes nothing to disk.
`tools/guard.py` runs the heavy tests one at a time, pauses them at 95 C, and stops them if swap or disk writes grow.

## Tests

```sh
make lint                      # C++, Metal, Python and Nix
make test-front                # tokenizer, chat format, command line and server, without the GPU
make build/passes && python3 tools/guard.py -- ./build/passes CHECKPOINT REFERENCE   # passes agree bit for bit
make accept                    # quality on the 36 texts
make test-real                 # the real server
python3 tools/guard.py -- ./build/engine ~/.cache/ink-metal/target spec --rest 3      # speed; build/engine first
```

`make test-front` compares with the reference tokenizer, so it needs a Python with `transformers` (`HF_PYTHON`).
`bench/server.py` times any OpenAI-compatible server on the same prompts, which is how the table above was made, and
`bench/omlx.py` does it for oMLX. `tools/research` holds the pruning and drafting studies. They were made with the
drafter used before (`tools/fetch.py draft-stock`).

## Credits

- [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines, and the DFlash2 drafters
  by [Inco](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) and
  [cambash23](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-Global-L13), all Apache 2.0. The weights are
  downloaded, not part of this repository; `src/head.basis` is computed from the model's output matrix.
- The idea of handing over between an expert's two matrices with a bounded wait comes from
  [Splash](https://github.com/incoai/splash), Apache 2.0.
- [metal-cpp](https://developer.apple.com/metal/cpp/) by Apple, Apache 2.0, in `third_party`.

The code is under the [MIT licence](LICENSE).

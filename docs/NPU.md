# Our own NPU reader

Plan of 22 December 2026; all five steps are built, and our own graph is the default since then. `TRIDRAKE_NPU=llama` switches back to `llama.dll`, for comparison. This page says why llama.cpp goes, what replaces it and in which order. [M] = measured here, [E] = estimate.

## What llama.cpp costs us

| Problem | Cause | With our own graph |
|---|---|---|
| 128K in batches of 2,048 crashed the NPU; 1,024 works, with 2,402 MiB of buffers [M] | Three tables of (cached tokens or blocks) x (batch): mask 537 MB, scores 268 MB, block mask 134 MB at 128K [E] | No table that wide. Working memory of about 0.5 GB at any length [E] |
| Every batch gets slower: at 128K, 1.25 s per 1,024 tokens at the start and 3.6 s at the end. That growth is 150 of the 347 s [M] | Attention goes over the whole cache and masks most of it | Attention over the picked blocks only: 1.15 s per 2,048 tokens for all sparse layers at 120K, scoring included [M, separate test with a 16-bit cache, without merging the picks] |
| No text beyond roughly 200K tokens [E] | The cache must lie in the NPU's 3.2 GB window | Cache in buffers mapped like weights, outside the window. 502,892 tokens read [M] |
| The NPU reads the CPU's answers again; a saved conversation cannot go back to it | The state is llama.cpp's private format | We own the state, both directions |
| A patched `llama.dll` tied to one commit | We need tensors it does not hand out | No patch. `llama.dll` stays only for the tokenizer |

## What stays

- **GenieX's signed library on the NPU,** with its operators and their limits. Ordinary Windows runs no other NPU code.
- **ggml's Hexagon backend on our side of it.** Its 10,000 lines turn operators into jobs for exactly this library. Replacing them would be much work for little gain, so our graph is a ggml graph.
- **What we learned the hard way:** one thread at a time, the heartbeat, at most 64 mappings, never leave during mapping, `fits` before any work. These remain rules of `Session` and `NpuReader`.
- **GenieX's license.** The project is under BSD 3-Clause, and its README adds Qualcomm's website terms without saying which goes first. The owner decided on 23 December to ship the NPU files with ready-made packages, with a [note to Qualcomm](../README.md#a-note-to-qualcomm): if they object, TriDrake points to their download instead. Whether the website terms restrict this is not settled.

## Design

| Part | Holds |
|---|---|
| `DeviceWeights` | One buffer per layer, filled straight from the file: experts as tiles, which the CPU engine reads too |
| `DeviceState` | Cache, index, recurrent state. The CPU engine works in the same cache |
| `LayerGraph` | The layers as ggml operators, built anew for every batch (3 to 9 ms). The GPU uses the same ones ([GPU.md](GPU.md)) |
| `NpuGraph` | What the NPU needs besides: one graph per sparse layer on long texts, picks merged on the CPU. The largest working memory is measured and taken before the NPU gets any work |
| `Reader` | As before: read, hand over. `GraphReader` (NPU, GPU or [both](GPU.md#together-with-the-npu)) and `LlamaReader` are its versions, and the rest of TriDrake does not notice which one runs |

A sparse-attention layer runs in three parts: the NPU scores the blocks for groups of 64 queries, the CPU merges each group's picks (60 to 160 ms per 2,048 tokens on one core for all 10 layers [M]), the NPU gathers these blocks and attends to them. That is one round trip per sparse layer, 10 per batch.

## The mark to beat [M]

`needle128k`, 130,106 tokens in batches of 1,024: 346.5 s, 375 tokens/s, all three codes right. 35 s of it were three batches in a row around token 82,000 that took 12 to 18 s instead of 3; cause unknown. Chip 9.5 W, laptop 27.6 W. Free memory went from 35.6 to 2.9 GiB.

## Order of work

| | Step | Done when |
|---|---|---|
| 1, done | One layer of each kind (DeltaNet, sparse attention, experts, n-gram) from our own graph | Output as close to llama.cpp's CPU result as llama.cpp's own NPU graph gets |
| 2, done except for the speed | The whole model, attention still with a mask, up to 8K | `state` and `nll` as today, at least 900 tokens/s at 1,537 tokens |
| 3, done | Picked blocks only | 128K read in under 5 minutes, codes found, `long` no worse than today |
| 4, done | Cache outside the window | A 512K text read end to end |
| 5, done | State back to the NPU | The second turn of a long conversation reads only what is new |

## Results of steps 1 and 2 [M]

| | llama.cpp's reader | Our graph |
|---|---:|---:|
| Perplexity against a CPU read, 3,072 tokens at 4K to 32.5K | +0.02 ± 0.58% | +0.19 ± 0.57% |
| 1,537 tokens, runs of 22 December | 681 to 875 tokens/s, once 931 | 775 to 860 |
| 32,500 tokens, two texts | 52.0 s, 50.1 s | 54.6 s, 49.4 s |
| Added files to maintain | A patched `llama.dll` | None |

- **The 900 tokens/s of step 2 are not reached.** Two thirds of a layer's time go into the experts, where both graphs use the same operators.
- **Batches hold at most 1,568 tokens.** The library checks whether an operator fits into the NPU's 8 MB of fast memory before it joins operators, and aborts the program if not. For the short convolution that ends at about 1,580 tokens.
- **Shape matters for speed.** The library joins the convolution with its history only if the input is a whole tensor. Splitting one weight in two took this step from about 5 ms to 0.8 ms per layer.
- **Single tokens go wrong in both.** The typical key is off by 4% (layer 3) to 14% (layer 39), but about 1 token in 100 ends up entirely elsewhere, probably where the choice of experts is close. Perplexity does not suffer.

## Results of step 3 [M]

| `needle128k`, 130,106 tokens | llama.cpp's reader | Our graph |
|---|---:|---:|
| Reading | 347 s, 375 tokens/s | 211 s, 617 tokens/s |
| Hidden codes found | 3 of 3 | 3 of 3 |
| Lowest free RAM | 2.9 GiB | about 5 GiB |

llama.cpp's run includes about 35 s of stalls, see below. Batches of 1,568 took 2.0 to 2.8 s from the first to the last; those of llama.cpp, 1,024 tokens each, grew from 1.3 to 3.6 s.

- **How it works.** 64 neighbouring queries share one fetch. The NPU scores all blocks and picks 512 per query, the CPU merges the picks and writes the mask (`src/npu/picks.cpp`, 60 to 160 ms per batch), the NPU fetches those blocks and attends to them. So a batch is one graph per sparse layer.
- **From 28,672 tokens on** (`NpuGraph::gather_from`). Before that a mask over the whole cache is as quick: per batch 1.6 against 2.2 s at 6,000 tokens, equal near 28,000.
- **Accuracy is that of the mask.** One text at four lengths, 1,536 tokens: +0.72 ± 0.98% perplexity against a CPU read with picks everywhere, +0.71 ± 0.98% with masks. For longer texts see [below](#accuracy-at-64k-m).
- **Working memory is taken once, with a sixteenth to spare.** When a batch needs more than there is, ggml replaces the buffer while reading, which cost 1 to 2 s each time.
- **Sizes of plain tensors mislead.** The library counts a plain tensor of several rows as if it were stored in tiles, 32 rows high. Streams of [2048, 4, n] then count eight times their rows. What passes from one graph to the next is therefore one flat tensor with views.

## Results of step 4 [M]

| Our graph | `needle128k`, cache in the window | `needle512k`, cache outside |
|---|---:|---:|
| Tokens | 130,106 | 502,892 |
| Reading | 304 s, of which about 82 s are face checks, see below. Without them about 222 s; 211 s in step 3 | 1,118 s, 450 tokens/s |
| Median NPU time per batch of 1,568, start and end | 2.2 s and 2.9 s | 2.3 s and 3.7 s |
| Hidden codes found (at 10, 50 and 90% depth) | 3 of 3 | 3 of 3 |
| Writing the answer with drafts | 44.6 tokens/s | 32.4 tokens/s |
| Lowest free RAM | 9.0 GiB, 5 before step 4 | 4.0 GiB |

- **How it works.** Above 131,072 tokens of context, keys and values lie in buffers that the library treats like weights: outside the address window, read-only for the NPU. The NPU leaves the new rows of a batch in a small ordinary buffer, and the CPU copies them to their place after each sparse layer (`DeviceState::store`), 17 MB per batch. The index of blocks stays in the window, because the NPU writes it and scores it in the same graph.
- **Every batch fetches picked blocks there,** also at the start of a text. A query with fewer than 512 finished blocks gets some it must not see; the CPU strikes them out (`src/npu/picks.cpp`).
- **One cache from the start.** Otherwise the CPU engine has a cache of its own until the NPU hands over the first text. At 512K that would be another 5.3 GiB, so there the engine works in the reader's cache right away.
- **The n-gram table no longer fills the RAM.** Every token reads 16 rows scattered over an 11.5 GB file, and each left its page of 4 KB in our working set. Free memory fell by about 25 KB per token, 3 GiB over 128K [M]. `ngram_rows` now hands the pages back. Since then free memory no longer falls while reading: 9.5 to 10.1 GiB over 128K, 4.6 to 5.5 over 512K.
- **Accuracy in the 512K layout,** one text at 4K to 32.5K: -0.76 ± 0.96% perplexity against a CPU read, 1,536 tokens. Single layers give the same errors as with the cache in the window, digit by digit. Beyond 32,500 tokens only the hidden codes were checked in this layout.
- **`TRIDRAKE_OUTSIDE=1`** uses this layout for short contexts too, for tests. Short texts read more slowly with it: 2.2 instead of 1.6 s per batch.

## Accuracy at 64K [M]

One text (`docs65k`, documentation), 23 December, context 65,536, cache in the window. At eight lengths from 36,864 to 65,000 tokens, the next 384 tokens were scored after an NPU read and after a CPU read, 3,072 tokens in all.

| Change of perplexity against the CPU read | |
|---|---:|
| NPU reads, CPU scores | -1.21 ± 0.75% |
| NPU reads and scores | -0.77 ± 0.85% |

- **No loss found.** Lower is better, and both changes are within two error bars of zero. The single lengths lie between -5.17 ± 3.24% and +1.32 ± 1.52%, without a trend.
- **Limits:** one text, one kind of text, not in the 512K layout. The CPU read is the yardstick here, not llama.cpp.
- **Speed:** the NPU read 777 tokens/s up to 36,864 tokens, then 550 to 644 in pieces of 3,712, and 62,312 tokens in 89.1 s. The CPU read 112 tokens/s at first and 83 near the end. Writing near 65,000 tokens: 29 to 31 tokens/s one by one, 41 to 56 with drafts, text the same.
- **Follow-up messages after 64,000 tokens:** 40, 150 and 400 tokens took the CPU 332, 1,088 and 2,966 ms, the NPU 431, 754 and 1,089. The engine chose the quicker one each time, and the next token was the same.

## Accuracy at 128K [M]

The same test on one text of 131,072 tokens (`docs131k`, documentation), 23 December. Eight lengths from 73,728 to 130,500 tokens, 3,072 scored tokens.

| Change of perplexity against the CPU read | |
|---|---:|
| NPU reads, CPU scores | -0.40 ± 0.52% |
| NPU reads and scores | +0.04 ± 0.63% |

- **No loss found.** The single lengths lie between -2.90 ± 3.20% and +1.07 ± 1.07% after an NPU read.
- **Limits:** as at 64K, one text and one kind of text, with the CPU engine as the yardstick. The CPU read the second half at its low clock (48 to 52 tokens/s, 8 to 13 W, 87 °C at the hottest), so its speed here says nothing about the CPU at full speed.
- **Speed:** the NPU read 718 tokens/s up to 73,728 tokens, then 599 to 706 in pieces of about 7,800, and 127,812 tokens in 188.3 s. Writing: 26 to 30 tokens/s one by one, 43 to 62 with drafts, text the same.
- **Follow-up messages after 129,000 tokens:** 40, 150 and 400 tokens took the CPU 362, 1,302 and 3,567 ms, the NPU 372, 773 and 1,102. The engine chose the quicker one each time, and the next token was the same.
- **Memory:** at least 6.0 GiB of RAM and 7.0 GiB of commit stayed free.


## Accuracy up to 261,000 tokens [M]

25 December, UD-Q4_K_XL, a text of 262,144 tokens: the documentation above and, behind it, other documentation and source code that repeats less than 2% of it. The CPU went on from its saved state and needed 28 minutes for the second half. Eight lengths, 384 scored tokens after each, 3,072 in all; change of perplexity against the CPU:

| Read up to | CPU | After NPU and GPU | After the NPU alone |
|---|---:|---:|---:|
| 147,456 | 1.4595 | -2.30 ± 1.04% | -1.94 ± 0.83% |
| 163,840 | 1.2519 | -0.35 ± 0.29% | -0.07 ± 0.62% |
| 180,224 | 2.6564 | +0.60 ± 0.96% | -0.66 ± 0.92% |
| 196,608 | 3.6621 | +0.21 ± 1.46% | +0.96 ± 1.63% |
| 212,992 | 3.7980 | -0.54 ± 1.16% | -0.33 ± 1.38% |
| 229,376 | 1.2365 | +0.95 ± 2.24% | -0.53 ± 1.35% |
| 245,760 | 1.1589 | +1.04 ± 0.45% | +0.45 ± 0.29% |
| 261,000 | 9.4860 | +0.04 ± 0.36% | +0.15 ± 0.20% |
| **All** | | **-0.05 ± 0.41%** | **-0.25 ± 0.36%** |

- **If the reader also scores the next tokens,** the change is -0.23 ± 0.49% and -0.38 ± 0.50%.
- **Speed:** 285 s for all of it with NPU and GPU, 1,062 tokens/s in the first 147,456 and 709 at the end; 368 s with the NPU alone, 754 and 601.
- **Writing** from there: 38 to 68 tokens/s with drafts, 29 to 32 one by one.

## Results of step 5 [M]

The NPU goes on from the CPU's state (`GraphReader::take`): recurrent matrices, histories of the convolutions, index keys. Keys and values are in the shared cache already. So it no longer matters who has read or written the text so far.

| Next message after | Tokens | CPU | NPU |
|---|---:|---:|---:|
| 16,000 to 16,500 tokens | 40 | 0.32 s | 0.37 s |
| | 100 | 0.70 s | 0.53 s |
| | 200 | 1.48 s | 0.73 s |
| | 400 | 2.83 s | 1.11 s |
| 120,000 to 120,300 tokens, 512K layout | 40 | 0.30 s | 0.48 s |
| | 100 | 0.79 s | 0.74 s |
| | 400 | 3.09 s | 1.23 s |

`PromptReader` chose the quicker one in all seven cases, and the next token was the same.

- **Taking over costs 2 ms.** Only index keys of blocks that the NPU does not have yet are copied.
- **Nothing is lost on the way.** A conversation was saved to disk, the NPU read another text, the conversation was loaded and read on: the logits are bit-identical to those without the detour (`talk`). So saved conversations go back to the NPU too.
- **Accuracy,** first part read by the CPU, the rest by the NPU: -0.40 ± 0.77% perplexity against the CPU alone, in the 512K layout, four texts of 1,600 to 2,400 tokens, 1,536 tokens compared.
- **Three things follow from it.** The NPU reads only the new message, not the answer before it. If it becomes ready while the CPU is reading a long text, it reads the rest instead of starting over. And if a read fails after the NPU has taken over, the CPU goes on from where it was; before, it had to read everything again.

## How fast the NPU reads weights, and why it does not write [M]

`scripts\lab.ps1 npuread`: 0.5 GB of matrices with 2,048 inputs and 8,192 rows, each multiplied with a few tokens by the signed library, best of five.

| Tokens at once | Q4_0 tiles | Q4_K tiles | Q8_0 | F16 |
|---:|---:|---:|---:|---:|
| 1 | 126 GB/s | 118 | 135 | 122 |
| 2 | 74 | 48 | 115 | 60 |
| 4 | 45 | 29 | 79 | 68 |
| 8 | 34 | 29 | 36 | 56 |

- **One token at a time it reads as fast as the GPU,** 126 GB/s. An earlier measurement through Qualcomm's QNN gave 87, whatever the number of tokens.
- **A second token costs nearly as much as the first:** 0.13 ms for a matrix instead of 0.07. The library computes small batches row by row. So checking guesses, which makes the GPU and the CPU fast, does not pay on the NPU with this library. That fits an older test: with the model's own MTP head it wrote 21.3 tokens/s, without 21.7.
- **There and back takes 0.19 ms** for a tiny addition. A layer shared between NPU and GPU would need that 40 to 80 times in a pass of 33 ms, so it cannot pay either.
- On Linux, where programs for the NPU need no signature from Microsoft, others report about 160 GB/s and writing on the NPU with one guess per pass [P]. Here only the library's own operators can run.

## The newer library of GenieX v0.14.0 [M]

Tested on 24 December with the unchanged program: v0.14.0 is built from llama.cpp `223a76a1f`, whose data structures, operator numbers and messages to the NPU are those of our version, with two number formats added. All its files were used together, ggml's DLLs included.

| Tokens/s | v0.13.0 | v0.14.0 |
|---|---:|---:|
| NPU alone, 32,900 tokens, two runs by turns | 903, 904 | 892, 868 |
| NPU and GPU, 32,900 tokens, one run | 1,164 | 1,194 |
| NPU and GPU, 63,068 tokens, one run | 1,083 | 1,096 |

- **No faster for our graph.** The differences are as large as those between runs. GenieX itself became much faster with v0.14.0, so that probably comes from how its host side builds the graph [E].
- **As accurate:** the median error of the keys over all tokens of two texts is 0.068 and 0.105, against 0.067 and 0.104. The hidden code in the 63,068 tokens was found.
- **More forgiving.** The program on the NPU used to end for good at any unexpected error of its message queue. Now it tries again if the error is temporary ([#34637](https://github.com/ggml-org/llama.cpp/pull/34637)). Whether that would have prevented any of our crashes is unknown.

**In use since 25 December,** after all tests, texts of [261,000 tokens](#accuracy-up-to-261000-tokens-m) and `needle512k`: 502,892 tokens in 865 s, 581 tokens/s, all three codes right, writing 28.5 tokens/s, at least 6 GiB of RAM free. On 22 December, with v0.13.0 and an older version of our graph, it had taken 1,118 s. The library is built from a newer llama.cpp than our own programs, but both agree on the data structures they share. The double counting of memory that NPU and GPU share ([GPU.md](GPU.md#memory-shared-with-the-npu)) comes from the drivers or Windows, not from this library, and is the same.

## The experts on the CPU, for computers with 32 GB [M]

Windows lets NPU and GPU use 15.8 GiB of 32, too little for the whole model. But 92% of it are the routed experts, and a CPU can compute those if many tokens share a batch. So with `--npu-cpu` they lie in ordinary memory and the CPU computes them, and the NPU does everything else in all 40 layers. Only the scores at the end of a text come from the CPU again, so the output matrix is there once. The NPU needs 1.2 GiB of weights for that. TriDrake chooses this by itself if the model does not fit. The CPU writes then, as with `--npu`. The idea comes from [ToRc](https://github.com/Rendeverance/ToRc).

- **Two pieces by turns.** A batch of up to 1,024 tokens goes through the layers in two halves: while the CPU computes the experts of one, the NPU is at work on the other. The second always follows the first, whose keys, values and state it needs (`src/npu/split_part.h`).
- **512 tokens at once** cost the CPU a third less per token than a pass of 32, because more tokens share an expert's weights in the cache (`src/cpu/expert_batch.h`).
- **RAM:** with the draft model and Tiiny's version TriDrake takes 21.2 GiB in this mode with a context of 16,384 tokens, 22.6 GiB with 131,072. 16.9 GiB of it are the experts.
- **Memory between the layers:** streams, inputs and sums of the experts lie where both see them, so nothing is copied from one to the other.

Measured on an X2E-94-100 with 48 GB and Tiiny's version, plugged in, with the memory limit of a computer with 32 GB (`TRIDRAKE_TEST_LIMIT=15.8`):

| | NPU and CPU | CPU alone |
|---|---:|---:|
| 4,096 tokens (`--check`) | 857 tokens/s | 133 |
| 8,645 tokens, twelve times in a row | 792 | |
| 33,489 tokens | 755 | |
| 63,068 tokens | 686 | |
| Perplexity against a CPU read, 15,600 tokens after 12 texts of 1,024 | -0.10 ± 0.88% | |
| The same after 32,000 tokens, 899 tokens | -0.44 ± 0.85% | |

- **The CPU sets the pace.** The NPU waits about half of the time. The first batches reach 1,100 tokens/s, then the fast cores get warm and slow down from about 4 to 3 GHz.
- **It is not quiet:** the chip takes 35 to 43 W while it reads long texts, against 8 to 11 W when the NPU reads alone.
- **The same bits every time,** in twelve reads of the same text.

**With a raised limit** ([GPU.md](GPU.md#memory-shared-with-the-npu)) 25.3 of 31.6 GiB are open to NPU and GPU, and the whole model fits on the NPU. Measured on the laptop with 48 GB with that limit imitated, 9,613 tokens once in each mode, with the draft model:

| Reads | Writes | Reading | RAM, context 16K | 128K |
|---|---|---:|---:|---:|
| NPU and CPU, usual limit | CPU | 794 tokens/s | 21.4 GiB | 22.6 |
| **NPU** | CPU | 1,034 | 22.2 | 23.5 |
| NPU and GPU | CPU | 1,131 | 22.8 | |
| NPU and GPU | GPU | 628 | 21.7 | 23.6 |

If the GPU writes it needs all layers itself, and only 8 or 9 are left for the NPU. So on such a computer TriDrake lets the NPU read alone, as long as 2.3 GiB of RAM stay free beside it; otherwise NPU and CPU read as before (`choice_for_small` in `src/accel/room.h`). The raised limit works on a real computer with 32 GB too, but the speed of this mode has not been measured there yet.

## What it costs to give the NPU memory [M]

Measured on 24 December by replacing the driver calls of GenieX's library inside our process with measured ones.

- **The first time costs about 10 microseconds for every 4 KB,** 2.5 s per GiB, in the kernel, on one thread. It gets cheaper the more the NPU already has: 1.1 s per GiB in the middle of the model, 0.12 at its end. The whole model takes 26 s, which is more than half of our start.
- **What does not change it:** the flags of the driver for its cache maintenance, memory from the driver or ordinary memory lent to it, pages of 64 KB, four threads (the driver takes one after the other), a core kept awake, the order of the layers, waiting before it. A fast core is a third faster than an efficiency core.
- **After a BIOS update** the same step took 26 to 28 instead of 45 to 49 s. So a good part of it is probably the firmware's work [E].
- **Letting go is free, and so is taking hold again** (0.4 ms), but Windows goes on counting the memory as used until it is given back altogether. So NPU and GPU cannot take turns with the model to stay below [the limit that they share](GPU.md#memory-shared-with-the-npu): each turn would cost those 26 s.

## Batches that stall

Sometimes a batch takes 10 to 35 s instead of 2 to 4. **The cause of most of them is Windows Hello looking for a face.** When the screen of the locked laptop comes on, the face check uses the NPU too, and our reading nearly stops for as long as it looks, up to 40 s if nobody is there.

| Run of 22 December | Stalls | Face checks in the event log |
|---|---|---|
| `needle128k`, ours, 23:02 | 33, 35 and 22 s, ending 23:07:01, 23:07:39 and 23:08:11 | 23:06:28 to 23:07:00, 23:07:06 to 23:07:39, 23:07:49 to 23:08:09 [M] |
| `needle512k`, ours, 22:29 | 12.7 and 9.6 s, ending 22:47:53 and 22:48:47 | 22:47:40 to 22:47:50, 22:48:41 to 22:48:47 [M] |
| `code33k`, ours, 21:43 | 22, 16 and 29 s | 21:44:40 to 21:45:10, 21:45:25 to 21:46:06. The lengths fit; that trace had no time of day |
| `needle128k`, llama.cpp's reader, 20:40 | Three in a row, 12 to 18 s | None. Unexplained |

- **How to see it:** start of `FsIso.exe` in the System log (source IsolatedUserMode) and event 1019 in `Microsoft-Windows-Biometrics/Operational`. `scripts\npuwatch.ps1` does not show it reliably: at 23:06 it listed nobody but us, only our own computing time fell to a sixth.
- **No stall has crashed the NPU so far,** nor changed a result. The library's NPU side can abort if it waits more than 10 s for its fast memory (`vtcm_acquire` in `htp/main.c`), so that is not excluded.
- Windows' AI hosts (`WorkloadsSessionHost`) were on the NPU for 1 ms twice during the 512K read. Those batches took 4.1 and 4.4 s instead of 3.
- Standby itself does no harm: most of the 512K text was read in Modern Standby.

## What could go wrong

- **Rounding.** The same operators in another order can give slightly different numbers. The measure is perplexity, not equal bits.
- **Round trips.** Ten per batch are cheap if the NPU stays awake in between. To be measured in step 3 before more is built on it.
- **A long read and a face check at the same time.** It costs time, see the stalls above. An abort of the NPU, and then a restart of Windows, has not happened but is possible.

## The sparse layers' attention on the GPU (--gpu-attn)

With `--gpu-attn` (it implies `--npu-cpu`) the attention of the ten sparse layers runs on the GPU, and their cache
(q8_0 keys and values, f16 index) lives in the GPU's memory, which the CPU sees too. The NPU keeps the dense weights and
the DeltaNet layers, the CPU the routed experts; the NPU's own state holds no cache.

`GpuAttn` (src/gpu/attn.cpp) loads the sparse layers' `attn_*` and `indexer.*` weights and runs one layer's
attention as a graph (`LayerGraph::attention_only`); `NpuGraph::elsewhere` cuts the NPU graph at the layer and
hands the mixed stream over in the carried memory. The reader's `DeviceState` points at the GPU cache, so
`hand_over()` and the writer find keys, values and index where they expect them.

Measured on the 35B, `--check` (4096 tokens read):

| | --npu-cpu | --npu-cpu --gpu-attn |
|---|---:|---:|
| read, ctx 4608 | 856 t/s | 757 t/s |
| read, ctx 131072 | | 673 t/s |
| read, ctx 262144 | | 560 t/s |
| perplexity against the CPU | −1.8 ± 1.9 % | −1.4 ± 1.8 % |

At 70,000 tokens the read is 423 t/s against the NPU's own attention's 555 t/s: below the point where the NPU's
window or RAM runs out, the NPU is faster and `--gpu-attn` only adds the per-layer hand-over. Lab `nll` at 8192
tokens: +0.84 % (error bar 0.83 %) with `--gpu-attn`, +1.01 % (0.86 %) without.

A Q4_0 cache (`--gpu-attn-q4`, or taken by itself when Q8_0 would leave less than 3 GiB free): keys and values are
5,760 bytes a token instead of 10,880, the GPU flash-attn kernel reads them with `KV4`
(third_party/patches/llama-gpu-kv4.patch, checked against the CPU: max |diff| 0.05, the stock q4_0 kernel the
same). `DeviceState::cache_type` carries the type.

The writer reads that cache in place: `KvCache` carries a `q4` flag and its own Q4_0 arithmetic (`math/attend4.h`:
`dot_row4`, `add_row4`, `row4_to_float`, `q40`), and `SplitPart::cache_lendable()` lets `GraphReader::lends_cache()`
hand the GPU's memory to the engine, so there is one cache and no copy at hand-over. `widen_cache` and
`narrow_cache` remain for a Q4_0 cache that cannot be lent.

Measured with `--gpu-attn-q4` at 70,000 tokens: 564 t/s read against 423 t/s with Q8_0 (half the bytes for K and
V), writing 35.7 t/s with drafts, hand-over 8 ms; lab `nll` at 8192 tokens +1.01 % (error bar 0.86 %) against
+0.84 % (0.83 %) with Q8_0; `--check` at 393,216 tokens: −1.0 ± 1.7 % against the CPU's own read of the same
Q4_0 cache (its perplexity 4.193 against 4.244 in Q8_0: the Q4_0 cache costs about 1 %). At short contexts the
Q4_0 read is slower (369 t/s against 759 t/s at 4,608 tokens).

What fits on this 32 GB machine, measured with `--check --npu-cpu --gpu-attn-q4`: 507,904 tokens (496K) pass,
with 2.1 GiB free after opening the reader and 4.5 GiB of graphics memory in use; 524,288 (512K) fail, 1.9 GiB
free, "memory is running low" during the read. At 1M the reader leaves 0.2 GiB free and 7.7 GiB in use. The
ceiling is the machine's RAM: the model takes 20.1 GB, the Q4_0 cache 6.4 KB a token, and TriDrake wants 1.5
GiB free while it reads.

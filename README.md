# posit-float-network-comparisons

Trains the same neural networks in posits and in floats and compares the results and the times. It uses
[fastposit](https://github.com/j0nny16/fastposit) (the posit library),
[posit-neuralnet](https://github.com/j0nny16/posit-neuralnet) (PositNN) and
[posit-gpu](https://github.com/j0nny16/posit-gpu) (matrix products on graphics cards), and adapts itself to the computer it is built on.

Most of the code was written by Claude (Anthropic), supervised by j0nny16.

## The GAN with one command

```bash
git clone https://github.com/j0nny16/posit-float-network-comparisons.git
```

```bash
cd posit-float-network-comparisons && bash gan.sh
```

This fetches the libraries and MNIST, builds everything, and trains the GAN in `float32`, `bfloat16`, `float16`, `posit<16,2>` and
`posit<8,2>`, 100 epochs each. The floats run on a card of NVIDIA or AMD, or in `float32` only on the processor. The posits first run for
20 epochs, then up to 100, so that a first result is there early. That takes hours; Ctrl+C stops it at any time, and the same command
goes on after the last complete epoch.

| Option | Effect |
|---|---|
| `--cores 6` | at most 6 threads of the processor, to go on using the computer. Always runs with the lowest priority |
| `--no-card` | leaves the graphics card alone; much slower |
| `--trial` | a tiny network, a few minutes after the build, to see whether everything works |
| `--epochs 50` | another number of epochs |

The folder `gan-results` then holds `report.html` (times, curves and images of all types on one page), `gan.csv`, the images of every epoch,
a log and a description of the computer. `gan-results.tar.gz` is the same in one file. The states for going on are in `gan-states`.

You need git, a C++ compiler, make, curl and unzip, and 9 GB of free space with a card of NVIDIA, 25 GB with one of AMD. Nothing is installed and sudo is not needed:
missing parts (LibTorch, CMake, on Arch Linux also NVIDIA's OpenCL driver) go to this folder.

## Build it for other experiments

```bash
bash build.sh --libtorch
```

This ends with `posit-tune`. Without `--libtorch` there are only the networks in posits. `tools/find-card.sh` finds the card (NVIDIA or AMD, not the
graphics in the processor) and the LibTorch for it, and says what is in the way, if anything. `--libtorch cpu`, `cuda` or `rocm` chooses by hand.

Posits use a graphics card as soon as there is an OpenCL driver: `opencl-nvidia` (Arch), and for AMD `rocm-opencl-icd` (newer Ubuntu; on 24.04 ROCm from AMD),
`rocm-opencl-runtime` (Arch) or `rocm-opencl` (Fedora). With AMD the user has to be in the groups `render` and `video`. `clinfo -l`
must show the card.

LibTorch for AMD brings a ROCm (6.4) of its own, which hides the card from OpenCL. So on these computers there are also `build/compare-posits` and
`build/gan-posits`, the same programs without LibTorch, and `compare` and `gan` hand over to them when all types are posits. This was tried on a
Radeon RX 7900 XTX. What is lost is the judge for the images of the GAN in posits. `tools/try-card.sh` tries other ways, some of which keep it, and
shows a table; `tools/on-card.sh found gan ...` then starts a program in the best one.

## How the fastest settings are found

1. **`posit-tune`** measures once, for 10 to 40 seconds: how many threads are worth it, whether there is a useful card, and which settings
   make it fastest. The result is in `build/posit-tune.txt`. If the processor, the card or the driver changes, the programs measure
   again on their own. By hand: `bash build.sh --tune`. The computer should have nothing else to do meanwhile, otherwise
   `posit-tune` prints a warning.
2. **Every layer** tries both ways during the training and takes the faster one. So a large convolution may run on the card and a small
   layer next to it on the processor.

The results do not depend on this: card and processor compute the same bits. This is compared whenever a layer tries both, and a card
that differs is not used any more. No approximations are switched on.

| Variable | Effect |
|---|---|
| `POSIT_USE=cpu` or `gpu` | only the processor, or everything on the card |
| `POSIT_SEPARATE=0` | cards of AMD: `compare` and `gan` do not hand over to the programs without LibTorch |
| `POSIT_OPENCL=own` | OpenCL gets a copy of its libraries for itself, see `tools/on-card.sh` |
| `POSIT_THREADS=8` | a fixed number of threads |
| `POSIT_REPORT=1` | shows both times of every layer at the end |
| `FLOAT_USE=cpu` or `gpu` | the same choice for the GAN in floats |

## Compare networks

```bash
build/compare classify float32 posit16_2 posit8_2 --epochs 10
```

Networks: `classify` (a small CNN), `fc` and `conv` (denoising autoencoders). Types: `float32`, `bfloat16`, `float16`, `posit16_1`, `posit16_2`,
`posit8_1`, `posit8_2`, and the 8 bit types with `_ls`, which adds loss scaling. `--fashion` takes FashionMNIST. All types begin with the same
weights and see the same images in the same order. With 8 bits the optimizer and the loss use 16 bits. `bfloat16` and `float16` are very
slow on most processors for PCs, because LibTorch has no fast code for them there; those times say nothing about the format.
Results: `results/results.csv` and `results/images/`.

A format for every role: with `cmake -B build -DFORMATS="16,1;8,1,10,1,12,1"` there is also `posit8_1-posit10_1-posit12_1`, for forward, backward
and gradient. The optimizer and the loss take the widest of the three, and at least 16 bits, or a fourth format: `8,1,8,1,8,1,32,2`.

`_t` at the end of a posit type, as in `posit8_1_t`, gives every tensor of weights, activations and gradients one scale, a power of two
(`scale_tensors()` of PositNN). `_dls` instead multiplies the loss by a power of two that follows the gradients during training
(`CenteredLossScaler`), and prints it after every epoch. Both need no build of their own.

`resnet` is ResNet-20 on CIFAR-10, with Adam and a rate that falls like half a cosine (`--constant` keeps it). Posits of up to 16 bits have
the few numbers of every channel of the batch normalizations in the type of the optimizer, as narrow floats usually do.

```bash
bash tools/fetch.sh cifar                                          # 170 MB, once
build/compare resnet float32 posit16_1 posit8_2_t --epochs 30
```

## A small language model

`build/story` runs stories15M of [llama2.c](https://github.com/karpathy/llama2.c) with rounded numbers, without training. It prints the loss on
stories the model has not seen, how often the most likely next token is that of `float32`, and a story.

```bash
bash tools/fetch.sh stories                                        # 83 MB, once
cmake --build build --target story -j 8
build/story float32 posit12_1 mxfp8 posit8_0m                      # rounds the inputs of the linear layers and their weights
build/story --everywhere float32 bfloat16 posit12_1                # rounds every number, only for formats without scales
# a model of real text, SmolLM2-135M; the files come from Hugging Face, the head of tools/smollm.py tells which
python3 tools/smollm.py <folder> <text> smol 40 256
build/story float32 posit12_1 --model smol.bin --ids smol.ids --theta 100000
```

## Many runs, also on computers that may be taken away

`tools/queue.sh` runs a list of commands, each on cores of its own, and copies the results away. After an interruption the same call goes on,
also on another computer. On spot instances of EC2 it notices that they are about to end.

```bash
cat > jobs.txt <<'END'
build/coordinates image posit12_1 --output "$RESULTS/siren"
@8 tools/once.sh "$RESULTS/fc_posit8_1_11.txt" build/compare fc posit8_1 --seed 11
END
RESULTS=$PWD/results/first tools/queue.sh jobs.txt
python3 tools/compare_table.py results/first/fc_*.txt
```

`@8` gives a command 8 cores instead of 4. `build/coordinates` saves its state by itself; `tools/once.sh` makes any other program fit for the
queue: it runs again from its beginning if it was stopped, and never again once it was successful.

## MX, NVFP4 and narrow posits

`compare` also takes types that begin with `emu_`. They compute in
`float32` and round the operands of all matrix products and convolutions, forward and backward, to another format. Sums, biases, activation
functions, the loss, the optimizer and the weights it keeps stay in `float32`, as in the papers on MX and NVFP4. All formats go through the same
code, so the results can be compared. The times say nothing about the formats.

```bash
build/compare classify emu_float32 emu_mxfp4 emu_nvfp4+random emu_posit8_1t emu_posit4_0n-posit8_1t-posit8_1t --epochs 3
```

| Type | Meaning |
|---|---|
| `emu_mxfp8`, `mxfp6`, `mxfp4`, `nvfp4` | elements E4M3, E3M2, E2M1, E2M1 with their block scales. `mxfp8e5` and `mxfp6e2` take E5M2 and E2M3 |
| `emu_posit8_1` | posit<8,1> without scales; `t` adds a scale for the tensor, `m` scales as MX has them, `n` as NVFP4; a `z` at the end lets tiny numbers become 0 |
| `emu_a-b-c` | different formats for weights, activations and gradients |
| `+forward` | only the forward pass is rounded |
| `+random` | gradients are rounded up or down at random |
| `+ends` | the first and the last layer stay in `float32` |

`POSIT_REPORT=1` prints how many bits a number took on average, scales included. Blocks run in the direction of the sums. A block of a layer
with one input channel holds a single number, so `conv` needs more bits than the format has.

## The GAN in detail

```bash
build/gan float32 posit16_2 --epochs 20
```

The network of [GAN_using_MNIST_dataset.ipynb](https://github.com/ashinbabu/GAN_MNIST): a generator with 256 and 128 channels, a
discriminator with 128 and 256, batches of 64, Adam with a learning rate of 0.0002. `--channels 32` makes it smaller, and `--resume` goes on after the
last complete epoch. After every epoch the program writes 64 images, always from the same noise, and a line in `results/gan.csv`.

Differences from the notebook:

- `beta1` of Adam is 0.5 instead of 0.9. With 0.9 the discriminator won at once in `float32` on the processor, with all four seeds that were
  tried. `--beta1 0.9` takes the value of the notebook.
- Sigmoid and cross entropy are one step. Mathematically that is the same, but with 8 bits the sigmoid alone rounds to
  exactly 0 or 1 and the gradient is lost.
- `tanh` at the output gives the nearest posit, as the layer of PositNN does since December 2026. Before, it gave 0 for small values.

How the types are used:

| Type | Weights, forward, backward | Adam | Loss and its gradient |
|---|---|---|---|
| `float32` | float32 | float32 | float32 |
| `bfloat16` | bfloat16 | bfloat16 | float32 |
| `float16` | float16, scaled gradients | float32, with weights of its own | float32 |
| `posit16_2` | posit<16,2> | posit<16,2> | posit<16,2> |
| `posit8_2` | posit<8,2> | posit<16,2>, with weights of its own | posit<8,2> |

`float16` cannot do it alone, because the numbers of Adam are too small for it. This is the usual mixed precision.

The losses of a GAN say little about its images. So a classifier in `float32` judges them as well: `distance` is the Fréchet distance to
the test images (like FID, but with a network of its own, so do not compare it with values of FID; smaller is better), `sure` is how certain
the classifier is on average, and `kinds` tells how many digits occur (10: all equally often).

Times on a laptop (i7-13700H, Iris Xe) in full size, measured over 30 to 40 batches; an epoch has 938:

| Type | per batch | 100 epochs, extrapolated |
|---|---|---|
| `float32` (LibTorch, processor) | 140 ms | 3.7 h |
| `posit8_2` | 192 ms | 5.0 h |
| `posit16_2` | 264 ms | 6.9 h |

One page with all types of a run (`--name` tells the runs apart):

```bash
python3 tools/gan_report.py run
```

## Networks of coordinates: SIREN and PINN

`build/coordinates` trains networks that take a place and return a value, with one code for all formats:

```bash
cmake --build build --target coordinates -j 8
build/coordinates image float32 posit16_1 posit8_1                 # a picture, learned by sine activations (SIREN)
build/coordinates heat float32 posit32_2 float64                   # the heat equation (PINN). Also: plate, convection, burgers, helmholtz, reaction
build/coordinates image posit8_1-posit10_1-posit12_1-posit16_1     # a format for every role
python3 tools/coordinates_table.py results/coordinates/*.csv       # means over all seeds
```

- **A format for every role**: forward, backward, gradient and optimizer, chosen when the program starts. One name stands for all of them,
  with an optimizer in 16 bits for narrower posits and in `float32` for narrower floats. `build/coordinates` alone lists the formats.
- `float32e` is `float32` with exact sums of products that are rounded once, as posits have them. It tells what the format does from what the
  exact sums do.
- Equations need the derivatives of the network by its inputs. They go through the network next to the values, exactly and not by differences
  ([network.hpp](src/coordinates/network.hpp)). L-BFGS follows the one of PyTorch, but ends only when it finds no lower loss.
- The layers, the loss and the optimizers compute in the formats of their roles. Only the few numbers that steer the line search of L-BFGS
  are doubles, as in PyTorch.
- `--wide-ends` keeps the first and the last layer in the format of the optimizer. Without it, formats of few bits also round the coordinates.
- `--scale 32` moves this factor from the `omega` of the sine to the weights of the hidden layers. With floats that changes no bit, but it
  brings weights and sums close to 1, where posits are most precise.
- A run can be stopped or killed at any time. The same command goes on, with the same bits.
- All options are at the top of [coordinates.cpp](src/coordinates/coordinates.cpp), the problems in [problems.hpp](src/coordinates/problems.hpp).

## Add a network

1. Write `nets/<name>.hpp` with `forward` and `backward`, as in `nets/conv.hpp`. The class has the name of the file with a capital letter.
2. Add the name to `NETS` in `CMakeLists.txt`.
3. To compare it with floats, add the same network to `src/run_float.cpp`.

Processor and graphics card need no attention. More posit types: `cmake -B build -DFORMATS="8,2;16,2;32,2"`.

## Test

```bash
cmake --build build --target test-layers && build/test-layers 200 1
cmake --build build --target test-coordinates && build/test-coordinates
cmake --build build --target test-resnet && build/test-resnet      # against LibTorch in double, needs CIFAR-10
```

The first compares random layers on the card and on the processor bit by bit. The second compares the networks of coordinates with single
posits and a quire, and their gradients, L-BFGS and Adam with LibTorch if it is there.

## License

MIT, see [LICENSE](LICENSE). The libraries in `libs/` have licenses of their own.

# Defense sheet

Questions about the design and results, with short answers. Numbers come from the files in `results/`.

## The idea

**What is a neural cellular automaton?**
A grid where every cell updates from its 3x3 neighbourhood using the same small neural network. Nothing controls the whole picture.

**What did you reproduce, and what is yours?**
The method is from Mordvintsev et al., *Growing Neural Cellular Automata* (2020), ported to PyTorch. The target image is different (a flower drawn in code). The experiment is to run the same damage tests on a model trained with damage and one trained without.

## The model (`src/model.py`)

**What is in a cell?**
16 numbers: red, green, blue, alpha, and 12 hidden channels the model can use as it likes.

**What does a cell see?**
For each channel: its own value and the horizontal and vertical slope (fixed Sobel filters). That is 48 numbers.

**How big is the network?**
48 to 128 (ReLU) to 16, which is 8,336 learned parameters.

**Why is the last layer started at zero?**
So the untrained rule changes nothing, instead of adding noise that piles up over many steps.

**Why does each cell update only half the time, at random?**
So the rule cannot rely on all cells moving together.

**What keeps empty space empty?**
A cell is kept only if it or a neighbour has alpha above 0.1, both before and after the update. Otherwise all its channels are set to zero.

## Training (`src/train.py`)

**What is the loss?**
Mean squared error between the grid's RGBA channels and the target, after 64 to 95 updates.

**Why a sample pool?**
Finished grids are saved and reused as starting points, so the rule also learns to keep the pattern stable. The worst grid in each batch is replaced by the seed so that growth is not forgotten.

**Why normalise gradients?**
Backpropagating through many steps can give very large or small gradients. Each weight tensor's gradient is scaled to length 1, as in the original code.

**How is damage trained?**
A random circle is erased from the three lowest-loss grids of each batch of 8.

**Optimiser and length?**
Adam, learning rate 2e-3, divided by 10 at step 2000, 8000 steps, on a free Colab T4.

## Results

**Does it grow and stay stable?**
The growth model's mean error over 5 update orders is 2.54e-6 at 200 steps and 2.24e-6 at 2000.

**Does it heal?**
Partly. With damage training, the median error 400 steps after a head hole is 1.78e-5 (1.88e-5 before damage). After losing the left half it is 1.30e-3, so it does not fully recover.

**Did damage training help?**
It lowered the mean and worst error for the head hole, random circle and bottom half. It raised them for the left half. For the head hole and random circle, the model without damage training had the lower median. It also reached a lower error before any damage.

**Why report median, mean and worst?**
They disagree. A few failed trials raise the mean while the typical trial is fine.

**Why is the left half worse with damage training?**
I do not know. I have not tested any explanation.

**Why is mean squared error not the whole story?**
It does not say what is wrong. The left-half case can look close by eye while the error is still well above the level before damage.

## Honesty and limits

**How sure are you of the comparison?**
Not very. It is one training run per setting. Another seed could change it.

**Were the damage tests chosen to look good?**
They were written in `src/evaluate_damage.py` before the damage-trained model existed.

**What would you do next?**
Train several seeds per setting and report the spread. Then test more damage shapes, and longer runs after damage.

## The demo (`demo/`)

**How does it run without Python?**
The update rule is rewritten in JavaScript and the weights are embedded in a script file.

**What is the cost of that?**
The rule now exists twice. A change in `model.py` has to be copied to `nca.js`.
